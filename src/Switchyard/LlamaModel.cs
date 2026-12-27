using System.Numerics;

namespace Switchyard;

internal sealed partial class LlamaModel
{
    private sealed record Layer(
        float[] AttentionNorm, float[] Query, float[] Key, float[] Value, float[] AttentionOutput,
        float[] FeedForwardNorm, float[] Gate, float[] Up, float[] Down);

    private readonly int width;
    private readonly int hiddenWidth;
    private readonly int heads;
    private readonly int kvHeads;
    private readonly int headWidth;
    private readonly int kvWidth;
    private readonly float epsilon;
    private readonly float[] ropeFrequencies;
    private readonly float[] embeddings;
    private readonly float[] outputNorm;
    private readonly float[] output;
    private readonly Layer[] layers;
    private readonly LayerPlan.Loop? loop;

    public static LayerPlan Plan(Gguf file, string? skip = null, string? loop = null, int? iterations = null)
    {
        if (file.Get<string>("general.architecture") != "llama" || file.Get("llama.expert_count", 0u) != 0)
            throw new NotSupportedException("This runner supports dense Llama models.");
        if (file.TensorTypes.Any(t => t is not (0 or 8)))
            throw new NotSupportedException("This runner supports F32 and Q8_0 tensors.");
        var depth = Dimension(file, "llama.block_count");
        if (depth > file.TensorCount)
            throw new InvalidDataException("Layer count exceeds the GGUF tensor count.");
        return LayerPlan.Create(depth, skip, loop, iterations);
    }

    public LlamaModel(Gguf file, LayerPlan? plan = null)
    {
        plan ??= Plan(file);
        loop = plan.Repeat;
        Tokenizer = new LlamaTokenizer(file);
        ContextLength = Dimension(file, "llama.context_length");
        width = Dimension(file, "llama.embedding_length");
        hiddenWidth = Dimension(file, "llama.feed_forward_length");
        heads = Dimension(file, "llama.attention.head_count");
        kvHeads = checked((int)file.Get("llama.attention.head_count_kv", (uint)heads));
        headWidth = width / heads;
        kvWidth = checked(kvHeads * headWidth);
        epsilon = file.Get<float>("llama.attention.layer_norm_rms_epsilon");
        var ropeBase = file.Get("llama.rope.freq_base", 10000f);
        if (width % heads != 0 || kvHeads == 0 || heads % kvHeads != 0 ||
            headWidth % 2 != 0 || file.Get("llama.rope.dimension_count", (uint)headWidth) != headWidth ||
            file.Get("llama.rope.scaling.type", "none") != "none" ||
            !float.IsFinite(epsilon) || epsilon <= 0 || !float.IsFinite(ropeBase) || ropeBase <= 0)
            throw new NotSupportedException("Unsupported Llama attention or RoPE configuration.");

        ropeFrequencies = new float[headWidth / 2];
        for (var pair = 0; pair < ropeFrequencies.Length; pair++)
            ropeFrequencies[pair] = MathF.Pow(ropeBase, -2f * pair / headWidth);

        embeddings = file.ReadTensor("token_embd.weight", width, Tokenizer.Count);
        outputNorm = file.ReadTensor("output_norm.weight", width);
        output = file.HasTensor("output.weight")
            ? file.ReadTensor("output.weight", width, Tokenizer.Count)
            : embeddings;

        layers = new Layer[plan.Layers.Length];
        for (var i = 0; i < layers.Length; i++)
        {
            var prefix = $"blk.{plan.Layers[i]}.";
            layers[i] = new Layer(
                file.ReadTensor(prefix + "attn_norm.weight", width),
                file.ReadTensor(prefix + "attn_q.weight", width, width),
                file.ReadTensor(prefix + "attn_k.weight", width, kvWidth),
                file.ReadTensor(prefix + "attn_v.weight", width, kvWidth),
                file.ReadTensor(prefix + "attn_output.weight", width, width),
                file.ReadTensor(prefix + "ffn_norm.weight", width),
                file.ReadTensor(prefix + "ffn_gate.weight", width, hiddenWidth),
                file.ReadTensor(prefix + "ffn_up.weight", width, hiddenWidth),
                file.ReadTensor(prefix + "ffn_down.weight", hiddenWidth, width));
        }
    }

    public LlamaTokenizer Tokenizer { get; }
    public int ContextLength { get; }

    private void Forward(State state, int token, int position, CancellationToken cancellation)
    {
        embeddings.AsSpan(token * width, width).CopyTo(state.X);
        if (loop == null)
            RunLayers(state, position, 0, layers.Length, cancellation);
        else
        {
            RunLayers(state, position, 0, loop.First, cancellation);
            for (var pass = 0; pass < loop.Passes; pass++)
            {
                state.X.AsSpan().CopyTo(state.LoopInput);
                RunLayers(state, position, loop.First, loop.Last + 1, cancellation, replay: pass > 0);
                for (var j = 0; j < width; j++)
                    state.X[j] = state.LoopInput[j] + (state.X[j] - state.LoopInput[j]) / loop.Passes;
            }
            RunLayers(state, position, loop.Last + 1, layers.Length, cancellation);
        }
        Normalize(state.X, outputNorm, state.X);
    }

    private void RunLayers(State state, int position, int start, int end, CancellationToken cancellation, bool replay = false)
    {
        for (var i = start; i < end; i++)
        {
            cancellation.ThrowIfCancellationRequested();
            var layer = layers[i];
            Normalize(state.X, layer.AttentionNorm, state.Normalized);
            // Only the first pass writes history. Replays use a single scratch pair.
            var key = replay ? state.ReplayKV.AsSpan(0, kvWidth) : state.Keys[i].AsSpan(position * kvWidth, kvWidth);
            var value = replay ? state.ReplayKV.AsSpan(kvWidth) : state.Values[i].AsSpan(position * kvWidth, kvWidth);
            Multiply(state.Normalized, layer.Query, state.Query);
            Multiply(state.Normalized, layer.Key, key);
            Multiply(state.Normalized, layer.Value, value);
            Rotate(state.Query, position);
            Rotate(key, position);
            Attend(state, i, position, key, value);
            Multiply(state.Attention, layer.AttentionOutput, state.Projected);
            AddResidual(state.X, state.Projected);

            Normalize(state.X, layer.FeedForwardNorm, state.Normalized);
            Multiply(state.Normalized, layer.Gate, state.Gate);
            Multiply(state.Normalized, layer.Up, state.Up);
            for (var j = 0; j < hiddenWidth; j++)
            {
                var gate = state.Gate[j];
                state.Gate[j] = gate / (1 + MathF.Exp(-gate)) * state.Up[j];
            }
            Multiply(state.Gate, layer.Down, state.Projected);
            AddResidual(state.X, state.Projected);
        }
    }

    private void Attend(State state, int layer, int position, ReadOnlySpan<float> currentKey, ReadOnlySpan<float> currentValue)
    {
        ReadOnlySpan<float> keys = state.Keys[layer].AsSpan(0, position * kvWidth);
        ReadOnlySpan<float> values = state.Values[layer].AsSpan(0, position * kvWidth);
        var scores = state.Scores.AsSpan(0, position + 1);
        var scale = 1 / MathF.Sqrt(headWidth);
        for (var head = 0; head < heads; head++)
        {
            var offset = head * headWidth;
            var kvOffset = head / (heads / kvHeads) * headWidth;
            var query = state.Query.AsSpan(offset, headWidth);
            var result = state.Attention.AsSpan(offset, headWidth);
            scores[position] = Dot(query, currentKey.Slice(kvOffset, headWidth)) * scale;
            var max = scores[position];

            for (var t = 0; t < position; t++)
            {
                var key = keys.Slice(t * kvWidth + kvOffset, headWidth);
                scores[t] = Dot(query, key) * scale;
                max = MathF.Max(max, scores[t]);
            }

            var total = 0f;
            for (var t = 0; t <= position; t++)
            {
                scores[t] = MathF.Exp(scores[t] - max);
                total += scores[t];
            }

            result.Clear();
            for (var t = 0; t <= position; t++)
            {
                var value = t == position ? currentValue.Slice(kvOffset, headWidth)
                    : values.Slice(t * kvWidth + kvOffset, headWidth);
                var probability = scores[t] / total;
                for (var j = 0; j < headWidth; j++)
                    result[j] += probability * value[j];
            }
        }
    }

    private void Rotate(Span<float> vector, int position)
    {
        for (var pair = 0; pair < ropeFrequencies.Length; pair++)
        {
            var (sin, cos) = MathF.SinCos(position * ropeFrequencies[pair]);
            for (var offset = 2 * pair; offset < vector.Length; offset += headWidth)
            {
                var first = vector[offset];
                var second = vector[offset + 1];
                vector[offset] = first * cos - second * sin;
                vector[offset + 1] = first * sin + second * cos;
            }
        }
    }

    private void Normalize(ReadOnlySpan<float> input, ReadOnlySpan<float> weights, Span<float> result)
    {
        var scale = 1 / MathF.Sqrt(Dot(input, input) / input.Length + epsilon);
        for (var i = 0; i < input.Length; i++)
            result[i] = input[i] * scale * weights[i];
    }

    private static void Multiply(ReadOnlySpan<float> input, ReadOnlySpan<float> weights, Span<float> result)
    {
        for (var row = 0; row < result.Length; row++)
            result[row] = Dot(input, weights.Slice(row * input.Length, input.Length));
    }

    private static float Dot(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        var product = Vector<float>.Zero;
        var i = 0;
        for (; i <= left.Length - Vector<float>.Count; i += Vector<float>.Count)
            product += new Vector<float>(left[i..]) * new Vector<float>(right[i..]);

        var sum = Vector.Sum(product);
        for (; i < left.Length; i++)
            sum += left[i] * right[i];
        return sum;
    }

    private static void AddResidual(Span<float> target, ReadOnlySpan<float> residual)
    {
        for (var i = 0; i < target.Length; i++)
            target[i] += residual[i];
    }

    private static int Dimension(Gguf file, string key)
    {
        var value = checked((int)file.Get<uint>(key));
        return value > 0 ? value : throw new InvalidDataException($"Invalid model dimension: {key}.");
    }

    private sealed class State(LlamaModel model, int positions)
    {
        public float[] X { get; } = new float[model.width];
        public float[] Normalized { get; } = new float[model.width];
        public float[] Query { get; } = new float[model.width];
        public float[] Attention { get; } = new float[model.width];
        public float[] Projected { get; } = new float[model.width];
        public float[] Gate { get; } = new float[model.hiddenWidth];
        public float[] Up { get; } = new float[model.hiddenWidth];
        public float[] Scores { get; } = new float[positions];
        public float[] Logits { get; } = new float[model.Tokenizer.Count];
        public float[] LoopInput { get; } = model.loop == null ? [] : new float[model.width];
        public float[] ReplayKV { get; } = model.loop == null ? [] : new float[checked(2 * model.kvWidth)];
        public float[][] Keys { get; } = CreateCache(model, positions);
        public float[][] Values { get; } = CreateCache(model, positions);

        private static float[][] CreateCache(LlamaModel model, int positions)
        {
            var cache = new float[model.layers.Length][];
            for (var i = 0; i < cache.Length; i++)
                cache[i] = new float[checked(positions * model.kvWidth)];
            return cache;
        }
    }
}
