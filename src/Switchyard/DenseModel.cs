using System.Numerics;

namespace Switchyard;

internal sealed partial class DenseModel : IDisposable
{
    private sealed record Layer(
        float[] AttentionNorm, WeightMatrix Query, WeightMatrix Key, WeightMatrix Value, WeightMatrix AttentionOutput,
        float[] FeedForwardNorm, WeightMatrix Gate, WeightMatrix Up, WeightMatrix Down,
        float[]? QueryNorm, float[]? KeyNorm);

    private readonly int width;
    private readonly int hiddenWidth;
    private readonly int heads;
    private readonly int kvHeads;
    private readonly int headWidth;
    private readonly int kvWidth;
    private readonly int queryWidth;
    private readonly bool splitHalf;
    private readonly float epsilon;
    private readonly float[] ropeFrequencies;
    private readonly WeightMatrix embeddings;
    private readonly float[] outputNorm;
    private readonly WeightMatrix output;
    private readonly Layer[] layers;
    private readonly LayerPlan.Loop? loop;

    public DenseModel(Gguf file, LayerPlan? plan = null, CpuOptions? cpu = null, bool metalOutput = false)
    {
        Cpu = cpu ?? new CpuOptions();
        workers = new CpuWorkers(Cpu.Threads);
        var config = new DenseConfig(file);
        plan ??= LayerPlan.Create(config.Depth);
        config.WeightBytes(file, plan, Cpu);
        loop = plan.Repeat;
        Tokenizer = config.IsQwen3 ? new QwenTokenizer(file) : new LlamaTokenizer(file);
        ContextLength = config.Context;
        width = config.Width;
        hiddenWidth = config.Hidden;
        heads = config.Heads;
        kvHeads = config.KvHeads;
        headWidth = config.HeadWidth;
        kvWidth = config.KvWidth;
        queryWidth = config.QueryWidth;
        splitHalf = config.IsQwen3;
        epsilon = config.Epsilon;

        ropeFrequencies = new float[headWidth / 2];
        for (var pair = 0; pair < ropeFrequencies.Length; pair++)
            ropeFrequencies[pair] = MathF.Pow(config.RopeBase, -2f * pair / headWidth);

        WeightMatrix Matrix(string name, int columns, int rows) =>
            file.ReadMatrix(name, columns, rows, Cpu.Packed, Cpu.InterleaveRows);

        embeddings = Matrix("token_embd.weight", width, Tokenizer.Count);
        outputNorm = file.ReadTensor("output_norm.weight", width);
        output = file.HasTensor("output.weight")
            ? Matrix("output.weight", width, Tokenizer.Count)
            : embeddings;

        layers = new Layer[plan.Layers.Length];
        for (var i = 0; i < layers.Length; i++)
        {
            var prefix = $"blk.{plan.Layers[i]}.";
            layers[i] = new Layer(
                file.ReadTensor(prefix + "attn_norm.weight", width),
                Matrix(prefix + "attn_q.weight", width, queryWidth),
                Matrix(prefix + "attn_k.weight", width, kvWidth),
                Matrix(prefix + "attn_v.weight", width, kvWidth),
                Matrix(prefix + "attn_output.weight", queryWidth, width),
                file.ReadTensor(prefix + "ffn_norm.weight", width),
                Matrix(prefix + "ffn_gate.weight", width, hiddenWidth),
                Matrix(prefix + "ffn_up.weight", width, hiddenWidth),
                Matrix(prefix + "ffn_down.weight", hiddenWidth, width),
                config.IsQwen3 ? file.ReadTensor(prefix + "attn_q_norm.weight", headWidth) : null,
                config.IsQwen3 ? file.ReadTensor(prefix + "attn_k_norm.weight", headWidth) : null);
        }
        if (metalOutput)
            Metal = output.CreateMetalOutput(Cpu.Quantize);
    }

    private readonly CpuWorkers workers;
    public MetalOutput? Metal { get; }

    public void Dispose()
    {
        Metal?.Dispose();
        workers.Dispose();
    }

    public CpuOptions Cpu { get; }
    public ITokenizer Tokenizer { get; }
    public int ContextLength { get; }

    private void Forward(State state, int token, int position, CancellationToken cancellation)
    {
        embeddings.ReadRow(token, state.X);
        // All query and key heads, including replay passes, use the same angles.
        for (var i = 0; i < ropeFrequencies.Length; i++)
            state.Rotation[i] = MathF.SinCos(position * ropeFrequencies[i]);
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
            state.Profile?.Start();
            var layer = layers[i];
            Normalize(state.X, layer.AttentionNorm, state.Normalized);
            var cache = state.Cache[i];
            var (key, value) = cache.Destinations(position, replay, state.CurrentKV);
            state.MatVec.Project(state.Normalized, new(layer.Query, state.Query),
                new(layer.Key, key), new(layer.Value, value));
            if (layer.QueryNorm != null && layer.KeyNorm != null)
            {
                NormalizeHeads(state.Query, layer.QueryNorm);
                NormalizeHeads(key.Span, layer.KeyNorm);
            }
            Rotate(state.Query, state.Rotation);
            Rotate(key.Span, state.Rotation);
            state.Profile?.Projections();
            if (!replay)
                cache.Commit(position, key.Span, value.Span);
            state.Attend(cache, position, key, value);
            state.Profile?.Attention();
            state.MatVec.Multiply(state.Attention, layer.AttentionOutput, state.Projected);
            AddResidual(state.X, state.Projected);
            state.Profile?.Projections();

            Normalize(state.X, layer.FeedForwardNorm, state.Normalized);
            state.MatVec.Project(state.Normalized, new(layer.Gate, state.Gate), new(layer.Up, state.Up));
            for (var j = 0; j < hiddenWidth; j++)
            {
                var gate = state.Gate[j];
                state.Gate[j] = gate / (1 + MathF.Exp(-gate)) * state.Up[j];
            }
            state.MatVec.Multiply(state.Gate, layer.Down, state.Projected);
            AddResidual(state.X, state.Projected);
            state.Profile?.FeedForward();
        }
    }

    private void AttendHeads(State state, KvCache cache, int position, ReadOnlySpan<float> currentKey,
        ReadOnlySpan<float> currentValue, int firstHead, int endHead, Span<float> scores, Span<float> historyHead)
    {
        var scale = 1 / MathF.Sqrt(headWidth);
        for (var head = firstHead; head < endHead; head++)
        {
            var offset = head * headWidth;
            var kvOffset = head / (heads / kvHeads) * headWidth;
            var query = state.Query.AsSpan(offset, headWidth);
            var result = state.Attention.AsSpan(offset, headWidth);
            scores[position] = Dot(query, currentKey.Slice(kvOffset, headWidth)) * scale;
            var max = scores[position];

            for (var t = 0; t < position; t++)
            {
                var key = cache.ReadKey(t * kvWidth + kvOffset, historyHead);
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
                    : cache.ReadValue(t * kvWidth + kvOffset, historyHead);
                Accumulate(result, value, scores[t] / total);
            }
        }
    }

    // Vectorize across head components, preserving the order of history entries.
    private static void Accumulate(Span<float> result, ReadOnlySpan<float> value, float probability)
    {
        var i = 0;
        for (; i <= result.Length - Vector<float>.Count; i += Vector<float>.Count)
        {
            var sum = new Vector<float>(result[i..]) + new Vector<float>(value[i..]) * probability;
            sum.CopyTo(result[i..]);
        }
        for (; i < result.Length; i++)
            result[i] += probability * value[i];
    }

    private void NormalizeHeads(Span<float> vector, ReadOnlySpan<float> weights)
    {
        for (var offset = 0; offset < vector.Length; offset += headWidth)
        {
            var head = vector.Slice(offset, headWidth);
            Normalize(head, weights, head);
        }
    }

    private void Rotate(Span<float> vector, ReadOnlySpan<(float Sin, float Cos)> rotation)
    {
        for (var pair = 0; pair < rotation.Length; pair++)
        {
            var (sin, cos) = rotation[pair];
            // Qwen3 pairs corresponding entries of each half. Llama GGUF pairs neighbors.
            var start = splitHalf ? pair : 2 * pair;
            var stride = splitHalf ? headWidth / 2 : 1;
            for (var offset = start; offset < vector.Length; offset += headWidth)
            {
                var first = vector[offset];
                var second = vector[offset + stride];
                vector[offset] = first * cos - second * sin;
                vector[offset + stride] = first * sin + second * cos;
            }
        }
    }

    private void Normalize(ReadOnlySpan<float> input, ReadOnlySpan<float> weights, Span<float> result)
    {
        var scale = 1 / MathF.Sqrt(Dot(input, input) / input.Length + epsilon);
        for (var i = 0; i < input.Length; i++)
            result[i] = input[i] * scale * weights[i];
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

    private sealed class State(DenseModel model, int positions)
    {
        public DecodeProfile? Profile { get; set; }
        public CpuMatVec MatVec { get; } = new(model.Cpu,
            Math.Max(model.hiddenWidth, Math.Max(model.width, model.queryWidth)), model.workers);
        public (float Sin, float Cos)[] Rotation { get; } = new (float, float)[model.ropeFrequencies.Length];
        public float[] X { get; } = new float[model.width];
        public float[] Normalized { get; } = new float[model.width];
        public float[] Query { get; } = new float[model.queryWidth];
        public float[] Attention { get; } = new float[model.queryWidth];
        public float[] Projected { get; } = new float[model.width];
        public float[] Gate { get; } = new float[model.hiddenWidth];
        public float[] Up { get; } = new float[model.hiddenWidth];
        public float[] Logits { get; } = new float[model.Tokenizer.Count];
        public float[] LoopInput { get; } = model.loop == null ? [] : new float[model.width];
        public float[] CurrentKV { get; } = model.loop == null && !model.Cpu.HalfCache ? [] : new float[checked(2 * model.kvWidth)];
        public KvCache[] Cache { get; } = model.layers
            .Select(_ => new KvCache(positions, model.kvWidth, model.Cpu.HalfCache)).ToArray();

        // Heads are independent. Reuse the matrix workers for long histories
        // without changing the reduction order inside a head.
        private readonly float[] scores = new float[checked(positions * Math.Min(model.heads, model.workers.Count))];
        private readonly float[] history = new float[checked(model.headWidth * Math.Min(model.heads, model.workers.Count))];
        private Action<int>? processHeads;
        private KvCache currentCache = null!;
        private ReadOnlyMemory<float> currentKey, currentValue;
        private int position, chunks;

        public void Attend(KvCache cache, int tokenPosition, ReadOnlyMemory<float> key, ReadOnlyMemory<float> value)
        {
            currentCache = cache;
            currentKey = key;
            currentValue = value;
            position = tokenPosition;
            var workers = model.workers;
            chunks = (long)model.queryWidth * position >= 8192L * workers.Count
                ? Math.Min(model.heads, workers.Count) : 1;
            if (chunks == 1)
                ProcessHeads(0);
            else
                workers.Run(processHeads ??= ProcessHeads);
        }

        private void ProcessHeads(int index)
        {
            if (index >= chunks)
                return;
            var first = (int)((long)model.heads * index / chunks);
            var end = (int)((long)model.heads * (index + 1) / chunks);
            model.AttendHeads(this, currentCache, position, currentKey.Span, currentValue.Span, first, end,
                scores.AsSpan(index * positions, position + 1), history.AsSpan(index * model.headWidth, model.headWidth));
        }
    }
}
