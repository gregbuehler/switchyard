using System.Numerics;
using System.Runtime.InteropServices;

namespace Switchyard;

internal sealed partial class TransformerModel : IDisposable
{
    private sealed record Expert(WeightMatrix Gate, WeightMatrix Up, WeightMatrix Down)
    {
        public bool Resident => Gate.Device != null && Up.Device != null && Down.Device != null;
    }
    private sealed record Layer(
        int Id, float[] AttentionNorm, WeightMatrix Query, WeightMatrix Key, WeightMatrix Value, WeightMatrix AttentionOutput,
        float[] FeedForwardNorm, WeightMatrix? Router, Expert[] Experts,
        float[]? QueryNorm, float[]? KeyNorm);

    private readonly int width;
    private readonly int hiddenWidth;
    private readonly int expertCount;
    private readonly int expertsUsed;
    private readonly int heads;
    private readonly int kvHeads;
    private readonly int headWidth;
    private readonly int kvWidth;
    private readonly int headsPerJob;
    private readonly int queryWidth;
    private readonly bool splitHalf;
    private readonly TransformerScales scales;
    private readonly float epsilon;
    private readonly float[] ropeFrequencies;
    private readonly WeightMatrix embeddings;
    private readonly float[] outputNorm;
    private readonly WeightMatrix output;
    private readonly Layer[] layers;
    private readonly LayerPlan.Loop? loop;

    public TransformerModel(Gguf file, LayerPlan? plan = null, CpuOptions? cpu = null, bool metalOutput = false, CudaOptions? cuda = null)
        : this(file, plan, cpu, metalOutput, cuda, false) { }

    private TransformerModel(Gguf file, LayerPlan? plan, CpuOptions? cpu, bool metalOutput, CudaOptions? cuda, bool startFromBase)
    {
        if (cuda != null && metalOutput)
            throw new ArgumentException("Select one GPU backend.");
        cuda?.CheckPlatform();
        Cpu = cpu ?? new CpuOptions();
        workers = new CpuWorkers(Cpu.Threads);
        var config = file.Config;
        plan ??= LayerPlan.Create(config.Depth);
        config.WeightBytes(file, plan, Cpu);
        loop = plan.Repeat;
        Tokenizer = file.Text.Tokenizer;
        chatTemplate = file.Text.Chat;
        ContextLength = config.Context;
        width = config.Width;
        hiddenWidth = config.Hidden;
        expertCount = config.ExpertCount;
        expertsUsed = config.ExpertsUsed;
        heads = config.Heads;
        kvHeads = config.KvHeads;
        headWidth = config.HeadWidth;
        kvWidth = config.KvWidth;
        queryWidth = config.QueryWidth;
        // Never pair heads across a KV group boundary.
        headsPerJob = Vector.IsHardwareAccelerated && (heads / kvHeads) % 2 == 0 &&
            headWidth % Vector<float>.Count == 0 ? 2 : 1;
        splitHalf = config.Architecture.Attention.Rotary == RotaryLayout.SplitHalf;
        scales = config.Scales;
        epsilon = config.Epsilon;

        ropeFrequencies = new float[headWidth / 2];
        for (var pair = 0; pair < ropeFrequencies.Length; pair++)
            ropeFrequencies[pair] = MathF.Pow(config.RopeBase, -2f * pair / headWidth);

        var interleave = cuda == null && Cpu.InterleaveRows;
        WeightMatrix Load(MatrixSpec spec) => spec.Load(file, Cpu.Packed, interleave);
        embeddings = Load(config.Embedding);
        outputNorm = config.OutputNorm.Load(file);
        output = config.TiedOutput ? embeddings : Load(config.Output);

        layers = new Layer[plan.Layers.Length];
        for (var i = 0; i < layers.Length; i++)
        {
            var id = plan.Layers[i];
            var tensors = config.Layer(id);
            layers[i] = new Layer(id, tensors.AttentionNorm.Load(file),
                Load(tensors.Query), Load(tensors.Key), Load(tensors.Value), Load(tensors.Output),
                tensors.FeedForwardNorm.Load(file), tensors.Router?.Load(file, false),
                LoadExperts(startFromBase ? file : file.ExpertSource(id), id, interleave),
                tensors.QueryNorm?.Load(file), tensors.KeyNorm?.Load(file));
        }
        if (metalOutput)
            Metal = output.CreateMetalOutput(Cpu.Quantize);
        if (cuda != null)
            Cuda = LoadCuda(cuda, config, plan);
    }

    private Expert[] LoadExperts(Gguf source, int layer, bool interleave, LayerScratch? scratch = null)
    {
        var weights = source.Config.Layer(layer).FeedForward;
        var result = new Expert[Math.Max(1, expertCount)];
        for (var id = 0; id < result.Length; id++)
            result[id] = new Expert(weights.Gate.Load(source, Cpu.Packed, interleave, id, scratch),
                weights.Up.Load(source, Cpu.Packed, interleave, id, scratch),
                weights.Down.Load(source, Cpu.Packed, interleave, id, scratch));
        return result;
    }

    private CpuWorkers workers;
    public MetalOutput? Metal { get; }

    public void Dispose()
    {
        Cuda?.Dispose();
        Metal?.Dispose();
        workers.Dispose();
    }

    public CpuOptions Cpu { get; private set; }
    public ITokenizer Tokenizer { get; }
    private readonly IChatTemplate? chatTemplate;
    public bool SupportsChat => chatTemplate != null;
    public bool SupportsThinking => chatTemplate?.SupportsThinking == true;
    public bool SupportsTools => chatTemplate?.SupportsTools == true;
    public bool CanCacheAnswers => chatTemplate?.CanCacheAnswers == true;
    public int ContextLength { get; }

    private void Embed(Lane state, int token, int position)
    {
        embeddings.ReadRow(token, state.X);
        Scale(state.X, scales.Embedding);
        // All query and key heads, including replay passes, use the same angles.
        for (var i = 0; i < ropeFrequencies.Length; i++)
            (state.Rotation[i], state.Rotation[i + ropeFrequencies.Length]) = MathF.SinCos(position * ropeFrequencies[i]);
    }

    private void Forward(State state, int token, int position, CancellationToken cancellation)
    {
        Embed(state, token, position);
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
            if (UseDeviceAttention(layer, position + 1))
                DeviceAttention(layer, i, cache, [state], position);
            else
            {
                state.MatVec.Project(state.Normalized, new(layer.Query, state.Query),
                    new(layer.Key, state.Key), new(layer.Value, state.Value));
                TransformHeads(state, layer);
                state.Profile?.Projections();
                if (!replay)
                    cache.Commit(position, state.Key, state.Value);
                state.Attend(cache, position);
                state.Profile?.Attention();
                state.MatVec.Multiply(state.Attention, layer.AttentionOutput, state.Projected);
            }
            AddResidual(state.X, state.Projected);
            state.Profile?.Projections();

            Normalize(state.X, layer.FeedForwardNorm, state.Normalized);
            if (layer.Router == null && layer.Experts[0].Resident)
                DenseCuda(layer.Experts[0], [state]);
            else if (layer.Router == null)
            {
                var dense = layer.Experts[0];
                state.MatVec.Project(state.Normalized, new(dense.Gate, state.Gate), new(dense.Up, state.Up));
                Activate(state);
                state.MatVec.Multiply(state.Gate, dense.Down, state.Projected);
            }
            else
            {
                state.MatVec.Multiply(state.Normalized, layer.Router, state.RouterScores);
                state.EvaluateExperts(layer, [state], position, cancellation);
                if (!replay || state.Rolling is RollingRouting)
                    state.Rolling?.Observe(i, state.Choices);
            }
            AddResidual(state.X, state.Projected);
            state.Profile?.FeedForward();
        }
    }

    private void TransformHeads(Lane state, Layer layer)
    {
        if (layer.QueryNorm != null && layer.KeyNorm != null)
        {
            NormalizeHeads(state.Query, layer.QueryNorm);
            NormalizeHeads(state.Key, layer.KeyNorm);
        }
        Rotate(state.Query, state.Rotation);
        Rotate(state.Key, state.Rotation);
    }

    private static void Activate(Lane state) => Activate(state.Gate, state.Up);

    private static void Activate(Span<float> values, ReadOnlySpan<float> up)
    {
        for (var j = 0; j < values.Length; j++)
        {
            var gate = values[j];
            values[j] = gate / (1 + MathF.Exp(-gate)) * up[j];
        }
    }

    private void NormalizeHeads(Span<float> vector, ReadOnlySpan<float> weights)
    {
        for (var offset = 0; offset < vector.Length; offset += headWidth)
        {
            var head = vector.Slice(offset, headWidth);
            Normalize(head, weights, head);
        }
    }

    // Store sine and cosine in separate runs so split halves can rotate
    // consecutive channels together. Both outputs use the original pair.
    private void Rotate(Span<float> vector, ReadOnlySpan<float> rotation)
    {
        var half = headWidth / 2;
        var sin = rotation[..half];
        var cos = rotation[half..];
        var s = MemoryMarshal.Cast<float, Vector<float>>(sin);
        var c = MemoryMarshal.Cast<float, Vector<float>>(cos);
        for (var offset = 0; offset < vector.Length; offset += headWidth)
        {
            var head = vector.Slice(offset, headWidth);
            var pair = 0;
            if (splitHalf)
            {
                var first = MemoryMarshal.Cast<float, Vector<float>>(head[..half]);
                var second = MemoryMarshal.Cast<float, Vector<float>>(head[half..]);
                for (var i = 0; i < s.Length; i++)
                {
                    var x = first[i];
                    var y = second[i];
                    first[i] = x * c[i] - y * s[i];
                    second[i] = x * s[i] + y * c[i];
                }
                pair = s.Length * Vector<float>.Count;
            }
            // Handle adjacent channels and any split-half vector tail.
            for (; pair < half; pair++)
            {
                var a = splitHalf ? pair : 2 * pair;
                var b = a + (splitHalf ? half : 1);
                var x = head[a];
                var y = head[b];
                head[a] = x * cos[pair] - y * sin[pair];
                head[b] = x * sin[pair] + y * cos[pair];
            }
        }
    }

    private void Normalize(ReadOnlySpan<float> input, ReadOnlySpan<float> weights, Span<float> result)
    {
        var scale = 1 / MathF.Sqrt(Dot(input, input) / input.Length + epsilon);
        var x = MemoryMarshal.Cast<float, Vector<float>>(input);
        var w = MemoryMarshal.Cast<float, Vector<float>>(weights);
        var output = MemoryMarshal.Cast<float, Vector<float>>(result);
        for (var i = 0; i < x.Length; i++)
            output[i] = x[i] * scale * w[i];
        for (var i = x.Length * Vector<float>.Count; i < input.Length; i++)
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

    private static void Scale(Span<float> values, float factor)
    {
        if (factor == 1)
            return;
        var vectors = MemoryMarshal.Cast<float, Vector<float>>(values);
        for (var i = 0; i < vectors.Length; i++)
            vectors[i] *= factor;
        for (var i = vectors.Length * Vector<float>.Count; i < values.Length; i++)
            values[i] *= factor;
    }

    private void AddResidual(Span<float> target, ReadOnlySpan<float> residual)
    {
        if (scales.Residual != 1)
        {
            Accumulate(target, residual, scales.Residual);
            return;
        }
        var x = MemoryMarshal.Cast<float, Vector<float>>(target);
        var r = MemoryMarshal.Cast<float, Vector<float>>(residual);
        for (var i = 0; i < x.Length; i++)
            x[i] += r[i];
        for (var i = x.Length * Vector<float>.Count; i < target.Length; i++)
            target[i] += residual[i];
    }

    private class Lane(TransformerModel model)
    {
        public CpuMatVec MatVec { get; } = new(model.Cpu,
            Math.Max(model.hiddenWidth, Math.Max(model.width, model.queryWidth)), model.workers);
        public float[] Rotation { get; } = new float[model.headWidth];
        public float[] X { get; } = new float[model.width];
        public float[] Normalized { get; } = new float[model.width];
        public float[] Query { get; } = new float[model.queryWidth];
        public float[] Attention { get; } = new float[model.queryWidth];
        public float[] Projected { get; } = new float[model.width];
        public float[] Gate { get; } = new float[model.hiddenWidth];
        public float[] Up { get; } = new float[model.hiddenWidth];
        public float[] RouterScores { get; } = new float[model.expertCount];
        public ExpertChoice[] Choices { get; } = new ExpertChoice[model.expertsUsed];
        public float[] ExpertOutputs { get; } = new float[checked(model.expertsUsed * model.width)];
        public float[] Key { get; } = new float[model.kvWidth];
        public float[] Value { get; } = new float[model.kvWidth];
    }

    private KvHistory[] CreateHistory(int positions, KvPrefix? prefix, CancellationToken cancellation)
    {
        int writable = positions - (prefix?.Length ?? 0);
        var histories = new KvHistory[layers.Length];
        for (var i = 0; i < histories.Length; i++)
        {
            cancellation.ThrowIfCancellationRequested();
            var suffix = writable == 0 ? null : new KvCache(writable, kvWidth, Cpu.KvPrecision, kvHeads);
            histories[i] = new KvHistory(suffix, prefix, i);
        }
        return histories;
    }

    private sealed partial class State(TransformerModel model, int positions, KvPrefix? prefix = null,
        CancellationToken cancellation = default) : Lane(model)
    {
        private readonly TransformerModel owner = model;
        public DecodeProfile? Profile { get; set; }
        public float[] Logits { get; } = new float[model.Tokenizer.Count];
        public float[] LoopInput { get; } = model.loop == null ? [] : new float[model.width];
        public KvHistory[] Cache { get; } = model.CreateHistory(positions, prefix, cancellation);

        // Assign complete query pairs to a worker. Each job reads one KV head.
        private readonly int jobs = model.heads / model.headsPerJob;
        private readonly float[] scores = new float[checked(ScoreCapacity(positions, model.Cpu.TiledAttention)
            * Math.Min(model.heads, model.workers.Count * model.headsPerJob))];
        private readonly float[] history = new float[checked(model.headWidth * HistoryTile * Math.Min(model.heads / model.headsPerJob, model.workers.Count))];
        private Action<int>? processHeads;
        private KvHistory currentCache = null!;
        private int position, chunks;

        public void Attend(KvHistory cache, int tokenPosition)
        {
            currentCache = cache;
            position = tokenPosition;
            var workers = owner.workers;
            chunks = (long)owner.queryWidth * position >= 8192L * workers.Count
                ? Math.Min(jobs, workers.Count) : 1;
            if (chunks == 1)
                ProcessHeads(0);
            else
                workers.Run(processHeads ??= ProcessHeads);
        }

        private void ProcessHeads(int index)
        {
            if (index >= chunks)
                return;
            var first = (int)((long)jobs * index / chunks);
            var end = (int)((long)jobs * (index + 1) / chunks);
            AttendHeads(this, currentCache, position, index, first, end);
        }

        private void AttendHeads(Lane lane, KvHistory cache, int tokenPosition, int index, int first, int end)
        {
            var width = owner.headWidth;
            var queries = width * owner.headsPerJob;
            var tiled = owner.Cpu.TiledAttention;
            var stride = ScoreCapacity(positions, tiled) * owner.headsPerJob;
            var scoreSpace = scores.AsSpan(index * stride, stride);
            var tile = history.AsSpan(index * width * HistoryTile, width * HistoryTile);
            for (var job = first; job < end; job++)
            {
                var head = job / (jobs / owner.kvHeads);
                AttendGroup(cache, head, tokenPosition, lane.Query.AsSpan(job * queries, queries),
                    lane.Key.AsSpan(head * width, width), lane.Value.AsSpan(head * width, width),
                    lane.Attention.AsSpan(job * queries, queries), scoreSpace, tile, owner.scales.Attention, tiled);
            }
        }
    }
}
