using static Switchyard.CudaDriver;

namespace Switchyard;

internal sealed partial class TransformerModel
{
    private bool CanOffload(Layer layer) =>
        layer.Query.Device != null && layer.Key.Device != null && layer.Value.Device != null &&
        layer.AttentionOutput.Device != null &&
        (!Cpu.Quantize || layer.Query.Packed == layer.Key.Packed && layer.Query.Packed == layer.Value.Packed);

    private bool UseDeviceAttention(Layer layer, int end) =>
        Cuda != null && end <= Cuda.KvTokens && CanOffload(layer);

    // Host KV remains authoritative for prefix reuse, switching sessions and
    // positions beyond the device window. One stream fence returns K, V and O.
    private void DeviceAttention(Layer layer, int index, KvHistory cache, ReadOnlySpan<Lane> tokens, int position)
    {
        var gpu = Cuda!;
        using var scope = gpu.Enter();
        int n = tokens.Length, header = (n + 2) * headWidth;
        gpu.RestoreKv(index, cache, position, kvWidth);
        layer.QueryNorm!.CopyTo(gpu.Host(0, headWidth));
        layer.KeyNorm!.CopyTo(gpu.Host(headWidth, headWidth));
        for (var t = 0; t < n; t++)
        {
            tokens[t].Rotation.CopyTo(gpu.Host((t + 2) * headWidth, headWidth));
            tokens[t].Normalized.CopyTo(gpu.Host(header + t * width, width));
        }
        var q = header + n * width;
        var k = q + n * queryWidth;
        var v = k + n * kvWidth;
        var projected = v + n * kvWidth;
        var attention = projected + n * width;
        var start = gpu.Profiling ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        try
        {
            gpu.UploadInput(0, q, Cpu.Quantize && layer.Query.Packed ? n * width : 0);
            gpu.ProjectQkv(layer.Query, layer.Key, layer.Value, n, header);
            gpu.Attend(index, position, n, heads, kvHeads, headWidth, epsilon, q, attention);
            if (Cpu.Quantize && layer.AttentionOutput.Packed)
                gpu.Round(attention, n * queryWidth);
            gpu.Multiply(layer.AttentionOutput, attention, projected, n);
            gpu.Download(k, n * (2 * kvWidth + width));
        }
        finally
        {
            gpu.FinishProjection(start, false);
        }
        for (var t = 0; t < n; t++)
        {
            cache.Commit(position + t, gpu.Host(k + t * kvWidth, kvWidth), gpu.Host(v + t * kvWidth, kvWidth));
            gpu.Host(projected + t * width, width).CopyTo(tokens[t].Projected);
        }
        gpu.CommitKv(index, cache, position + n);
    }
}

internal sealed unsafe partial class CudaBackend
{
    private ulong kvArena;
    private nint prepareHeads, attendHeads;
    private long attentionTokens;
    private (KvHistory.Origin? Owner, int End)[] mirrors = [];
    public int KvTokens { get; private set; }
    public long KvBytes { get; private set; }

    public static long KvReservation(CudaOptions options, ModelConfig config, LayerPlan plan, CpuOptions cpu)
    {
        if (options.KvTokens == 0)
            return 0;
        if (cpu.TiledAttention)
            throw new ArgumentException("--tiled-attention requires host attention. Remove --cuda-kv.");
        if (options.KvTokens < 0 || options.KvTokens > config.Context || config.Architecture.Attention is not
            { Rotary: RotaryLayout.SplitHalf, NormalizeHeads: true } ||
            config.HeadWidth > 256 || cpu.KvPrecision != KvPrecision.Float32 || plan.Repeat != null)
            throw new ArgumentException("CUDA KV needs split-half RoPE, normalized query/key heads, FP32 KV, head width up to 256, no loops and a window within context.");
        var bytes = checked(KvCache.BytesPerPosition(config.KvWidth, plan.Layers.Length, KvPrecision.Float32, config.KvHeads) * options.KvTokens);
        if (options.WeightLimit is long cap && bytes >= cap)
            throw new ArgumentException("CUDA KV leaves no budget for weights.");
        return bytes;
    }

    internal void ReserveKv(int tokens, int layers, long bytes)
    {
        using var scope = Enter();
        if (bytes >= Budget)
            throw new ArgumentException("CUDA KV exceeds available device memory.");
        Check(cuModuleGetFunction(out prepareHeads, module, "prepare_heads"));
        Check(cuModuleGetFunction(out attendHeads, module, "attend_heads"));
        Check(cuMemAlloc_v2(out kvArena, (nuint)bytes));
        KvTokens = tokens;
        KvBytes = bytes;
        Budget -= bytes;
        mirrors = new (KvHistory.Origin?, int)[layers];
    }

    private ulong History(int index) => kvArena + (ulong)(index * (KvBytes / mirrors.Length));

    internal void RestoreKv(int index, KvHistory cache, int position, int width)
    {
        var (owner, end) = mirrors[index];
        var resident = cache.Identity.Reusable(owner, end, position);
        mirrors[index] = default;
        if (resident == position)
            return;
        // Upload the prefix in bounded pieces through the same pinned
        // buffer. The wait protects it from reuse until each DMA completes.
        var stride = 2 * width;
        for (var t = resident; t < position;)
        {
            var count = Math.Min(capacity / stride, position - t);
            cache.CopyInterleaved(t, count, Host(0, count * stride));
            var bytes = count * stride * sizeof(float);
            var dest = History(index) + (ulong)t * (ulong)stride * sizeof(float);
            Check(cuMemcpyHtoDAsync_v2(dest, host, (nuint)bytes, stream));
            Finish();
            Interlocked.Add(ref uploads, bytes);
            t += count;
        }
    }

    internal void CommitKv(int index, KvHistory cache, int end) => mirrors[index] = (cache.Identity, end);

    internal void Attend(int index, int first, int n, int heads, int kvHeads, int d, float epsilon, int input, int output)
    {
        if (first < 0 || n < 1 || first > KvTokens - n)
            throw new ArgumentOutOfRangeException(nameof(first));
        var query = At(input, checked(n * (heads + 2 * kvHeads) * d));
        var parameters = scratch;
        var history = History(index);
        var result = At(output, checked(n * heads * d));
        void** prepare = stackalloc void*[9] { &query, &parameters, &history, &first, &n, &heads, &kvHeads, &d, &epsilon };
        Check(cuLaunchKernel(prepareHeads, (uint)(heads + kvHeads), (uint)n, 1, 32, 1, 1, 0, stream, prepare, null));
        void** run = stackalloc void*[7] { &query, &history, &result, &first, &heads, &kvHeads, &d };
        Check(cuLaunchKernel(attendHeads, (uint)heads, (uint)n, 1, 256, 1, 1, 0, stream, run, null));
        Interlocked.Add(ref launches, 2);
        Interlocked.Add(ref attentionTokens, n);
    }
}
