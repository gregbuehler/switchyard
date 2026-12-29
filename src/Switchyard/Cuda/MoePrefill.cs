using System.Diagnostics;

namespace Switchyard;

// The large-batch path has its own scratch layout. It never enlarges the
// per-token CPU lanes, decode graphs, verification batches or KV reservation.
internal sealed record MoeShape(int Batch, int Width, int Hidden, int Heads, int KvHeads, int Experts, int Ranks, bool HalfProducts)
{
    // Bound temporary activations independently of expert popularity.
    // Final contributions keep their original token and rank slots.
    public int TileRows => Math.Min(Slots, 16384);
    public string Precision => HalfProducts ? "f16" : "q8";
    public int PacketBytes => HalfProducts ? 512 : 320;
    public int Query => Heads * 128;
    public int Kv => KvHeads * 128;
    public int BankExperts => Math.Min(16, Experts);
    public int MatrixBytes => checked(Width * Hidden / 256 * 144);
    public int BankBytes => checked(BankExperts * 3 * MatrixBytes);
    public int Slots => checked(Batch * Ranks + Experts * 32);

    // The vocabulary projection is idle until every prompt layer is complete.
    // If it fits, the two transfer banks can temporarily use the same bytes.
    public long ExtraBytes(long outputBytes, long budget) =>
        outputBytes >= 2L * BankBytes && ((outputBytes + 255) & ~255L) <= budget ? 0 : 2L * BankBytes;

    public static void ValidateWeights(Gguf file, ModelConfig config, LayerPlan plan)
    {
        foreach (int id in plan.Layers)
        {
            var layer = config.Layer(id);
            var ff = layer.FeedForward;
            var source = file.ExpertSource(id);
            if (layer.Router == null || file.TensorType(layer.Router.Value.Name) != 0 ||
                file.TensorType(layer.Query.Name) != 8 || file.TensorType(layer.Key.Name) != 8 ||
                file.TensorType(layer.Value.Name) != 8 || file.TensorType(layer.Output.Name) != 8 ||
                source.TensorType(ff.Gate.Name) != 12 || source.TensorType(ff.Up.Name) != 12 || source.TensorType(ff.Down.Name) != 12)
                throw new ArgumentException("CUDA MoE prefill needs Q4_K experts, Q8_0 attention projections and FP32 routers.");
        }
    }

    public static MoeShape? Create(CudaOptions options, ModelConfig model, CpuOptions cpu)
    {
        if (options.MoeBatch == 0)
            return null;
        if (options.MoeBatch is < 128 or > 8192 || options.MoeBatch % 32 != 0 ||
            options.MoeMinimum is < 0 or (> 0 and < 32) || options.MoeMinimum > options.MoeBatch ||
            !cpu.Packed || !cpu.Quantize || cpu.KvPrecision != KvPrecision.Float16 || options.KvTokens < options.MoeBatch ||
            !options.TensorPrefill || options.KvExperts || options.PrefillBytes != 0 || options.DeviceRouting ||
            model.Hybrid || model.ExpertCount < 1 || model.HeadWidth != 128 || model.RotaryWidth != 128 ||
            model.Width % 256 != 0 || model.Hidden % 256 != 0)
            throw new ArgumentException("CUDA MoE prefill requires full 128-wide rotary heads, 256-aligned widths, Q8 activations, FP16 CUDA KV and no other expert staging or device routing.");
        return new(options.MoeBatch, model.Width, model.Hidden, model.Heads, model.KvHeads, model.ExpertCount, model.ExpertsUsed, options.MoeHalf);
    }
}

internal sealed partial class TransformerModel
{
    // Measure actual kernels, host packing and PCIe traffic together. A
    // private sequence prevents calibration from touching the prompt cache.
    private void CalibrateMoe(CudaBackend.MoePipeline pipeline)
    {
        const int probeLayers = 2;
        int bound = pipeline.Shape.Batch;
        var rng = new Random(314159);
        var ids = Enumerable.Range(0, bound).Select(_ => rng.Next(Tokenizer.Count)).ToArray();
        var state = new State(this, bound, historyLayers: probeLayers);
        int regular = Math.Min(Cpu.BatchSize, bound);
        void Standard() => state.ForwardBlock(ids.AsSpan(0, regular), 0, default, prefill: true);
        void Streamed(int n) => PrefillMoe(state, ids, 0, n, default);
        static double Median(Action run)
        {
            Span<long> ticks = stackalloc long[3];
            for (int i = 0; i < ticks.Length; i++)
            {
                long start = Stopwatch.GetTimestamp();
                run();
                ticks[i] = Stopwatch.GetTimestamp() - start;
            }
            ticks.Sort();
            return ticks[1];
        }

        pipeline.Calibrate(() =>
        {
            Standard();
            Streamed(32);
            double perToken = Median(Standard) / regular;
            for (int n = 32; ; n = Math.Min(2 * n, bound))
            {
                if (Median(() => Streamed(n)) / n <= 0.9 * perToken)
                    return n;
                if (n == bound)
                    return bound + 1; // No measured win. Keep regular batches.
            }
        });
    }

    private int PrefillMoe(State state, IReadOnlyList<int> ids, int start, int end, CancellationToken cancellation)
    {
        var p = Cuda!.Moe!;
        var limit = Math.Min(end, Cuda.KvTokens);
        if (limit - start < p.Minimum)
            return start;
        using var scope = Cuda.Enter();
        try
        {
            while (limit - start >= p.Minimum)
            {
                cancellation.ThrowIfCancellationRequested();
                // Spread a short tail across the last two batches.
                int n = Math.Min(p.Shape.Batch, limit - start);
                if (limit - start > n && limit - start - n < p.Minimum && limit - start >= 2 * p.Minimum)
                    n = (limit - start + 1) / 2;
                for (int t = 0; t < n; ++t)
                {
                    Embed(state, ids[start + t], start + t);
                    p.Input(t, state.X, state.Rotation);
                }
                p.Begin(n);
                for (int i = 0; i < state.Cache.Length; i++)
                {
                    cancellation.ThrowIfCancellationRequested();
                    var layer = layers[i];
                    var cache = state.Cache[i];
                    Cuda.RestoreKv(i, cache, start, kvWidth, n);
                    p.Attention(i, start, n, epsilon, scales.Residual, layer.QueryNorm!, layer.KeyNorm!,
                        layer.AttentionNorm, layer.FeedForwardNorm, layer.Query, layer.Key, layer.Value,
                        layer.AttentionOutput, layer.Router!);
                    p.Route(layer.Id, start, n, workers, OnRoute);
                    p.Experts(n, scales.Residual, workers, cancellation,
                        id => (layer.Experts[id].Gate, layer.Experts[id].Up, layer.Experts[id].Down));
                    // CPU mirror writes overlap the last group of GPU products.
                    p.CommitHistory(start, n, cache);
                    Cuda.CommitKv(i, cache, start + n);
                }
                p.End(n, state.X);
                Normalize(state.X, outputNorm, state.X);
                start += n;
            }
            return start;
        }
        finally { p.Drain(); }
    }
}
