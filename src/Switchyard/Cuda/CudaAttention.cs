using System.Runtime.InteropServices;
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
        var start = gpu.Profiling ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        int result;
        try
        {
            result = QueueAttention(layer, index, cache, tokens, position, 0);
            if (tokens.Length == 1 && tokens[0] is State state && (gpu.GraphsEnabled || position >= ExpertReadAhead.LongContext))
                state.WarmHostExperts(layer, position);
        }
        finally
        {
            gpu.FinishProjection(start, false);
        }
        CollectAttention(index, cache, tokens, position, result);
    }

    // A single stream can reuse device scratch immediately after the expert
    // download. Host memory is still live until Finish, so stage both the
    // next input and its result beyond the last live expert output.
    private int QueueAttention(Layer layer, int index, KvHistory cache, ReadOnlySpan<Lane> tokens, int position, int firstFree)
    {
        var gpu = Cuda!;
        var n = tokens.Length;
        var batch = new CudaBackend.AttentionBatch(index, position, n, heads, kvHeads, headWidth, width, epsilon,
            firstFree, n == 1 && firstFree == 0 && gpu.GraphsEnabled);
        if (firstFree != 0 && !gpu.CanStageAttention(firstFree, batch.Q + batch.OutputSize, index, cache, position))
            return -1;

        gpu.RestoreKv(index, cache, position, kvWidth, n);
        layer.QueryNorm!.CopyTo(gpu.Host(firstFree, headWidth));
        layer.KeyNorm!.CopyTo(gpu.Host(firstFree + headWidth, headWidth));
        for (var t = 0; t < n; t++)
        {
            tokens[t].Rotation.CopyTo(gpu.Host(firstFree + (t + 2) * headWidth, headWidth));
            tokens[t].Normalized.CopyTo(gpu.Host(firstFree + batch.Header + t * width, width));
        }
        gpu.ProjectAttention(batch, layer.Query, layer.Key, layer.Value, layer.AttentionOutput, Cpu.Quantize);
        return firstFree + batch.Q;
    }

    private void CollectAttention(int index, KvHistory cache, ReadOnlySpan<Lane> tokens, int position, int k)
    {
        var gpu = Cuda!;
        var v = k + tokens.Length * kvWidth;
        var projected = v + tokens.Length * kvWidth;
        for (var t = 0; t < tokens.Length; t++)
        {
            cache.Commit(position + t, gpu.Host(k + t * kvWidth, kvWidth), gpu.Host(v + t * kvWidth, kvWidth));
            gpu.Host(projected + t * width, width).CopyTo(tokens[t].Projected);
        }
        gpu.CommitKv(index, cache, position + tokens.Length);
    }
}

internal sealed unsafe partial class CudaBackend
{
    internal const int SplitThreshold = 512;
    private readonly bool flashDecode, tensorPrefill;
    private nint tensorSplit, tensorMerge;
    private long tensorPrefillTokens;
    private nint attendPair, attendQuartet, flashSplit, flashMerge;
    private ulong kvArena;
    private bool halfKv;
    private nint prepareHeads, attendHeads, scoreHeads, weightHeads;
    private long attentionTokens, flashTokens, groupedAttentionTokens;
    private (KvHistory.Origin? Owner, int End)[] mirrors = [];
    public int KvTokens { get; private set; }
    public long KvBytes { get; private set; }

    public static long KvReservation(CudaOptions options, ModelConfig config, LayerPlan plan, CpuOptions cpu)
    {
        if (options.TensorPrefill && (options.KvTokens <= 128 || cpu.KvPrecision != KvPrecision.Float16 ||
            config.HeadWidth != 128 || cpu.BatchSize < 16))
            throw new ArgumentException("Tensor prefill needs 128-wide heads, FP16 device history with >128 slots and batch size >=16.");
        if (options.FlashDecode && (options.KvTokens <= SplitThreshold || config.HeadWidth != 128))
            throw new ArgumentException($"Flash-Decoding requires 128-wide heads and --cuda-kv greater than {SplitThreshold}.");
        if (options.KvTokens == 0)
            return 0;
        if (cpu.TiledAttention)
            throw new ArgumentException("--tiled-attention requires host attention. Remove --cuda-kv.");
        if (options.KvTokens < 0 || options.KvTokens > config.Context || config.Architecture.Attention is not
            { Rotary: RotaryLayout.SplitHalf, NormalizeHeads: true } ||
            config.HeadWidth > 256 || cpu.KvPrecision is not (KvPrecision.Float32 or KvPrecision.Float16) || plan.Repeat != null)
            throw new ArgumentException("CUDA KV needs split-half RoPE, normalized query/key heads, FP32 or FP16 KV, head width up to 256, no loops and a window within context.");
        var bytes = checked(KvCache.BytesPerPosition(config.KvWidth, plan.Layers.Length, cpu.KvPrecision, config.KvHeads) * options.KvTokens);
        if (options.WeightLimit is long cap && bytes >= cap)
            throw new ArgumentException("CUDA KV leaves no budget for weights.");
        return bytes;
    }

    internal void ReserveKv(int tokens, int layers, long bytes, KvPrecision precision = KvPrecision.Float32)
    {
        using var scope = Enter();
        if (bytes >= Budget)
            throw new ArgumentException("CUDA KV exceeds available device memory.");
        if (precision is not (KvPrecision.Float32 or KvPrecision.Float16))
            throw new ArgumentException("CUDA KV supports FP32 and FP16.");
        halfKv = precision == KvPrecision.Float16;
        var suffix = halfKv ? "_f16" : "";
        Check(cuModuleGetFunction(out prepareHeads, module, "prepare_heads" + suffix));
        Check(cuModuleGetFunction(out attendHeads, module, "attend_heads" + suffix));
        Check(cuModuleGetFunction(out attendPair, module, "attend_g2" + suffix));
        Check(cuModuleGetFunction(out attendQuartet, module, "attend_g4" + suffix));
        if (tensorPrefill)
        {
            Check(cuModuleGetFunction(out tensorSplit, module, "tensor_prefill_split"));
            Check(cuModuleGetFunction(out tensorMerge, module, "tensor_prefill_merge"));
        }
        if (flashDecode)
        {
            Check(cuModuleGetFunction(out flashSplit, module, "flash_split_heads" + suffix));
            Check(cuModuleGetFunction(out flashMerge, module, "flash_merge_heads"));
        }
        Check(cuModuleGetFunction(out scoreHeads, module, "score_heads" + suffix));
        Check(cuModuleGetFunction(out weightHeads, module, "weight_heads" + suffix));
        Check(cuMemAlloc_v2(out kvArena, (nuint)bytes));
        KvTokens = tokens;
        KvBytes = bytes;
        Budget -= bytes;
        mirrors = new (KvHistory.Origin?, int)[layers];
    }

    private ulong History(int index) => kvArena + (ulong)(index * (KvBytes / mirrors.Length));

    internal bool CanStageAttention(int firstFree, int length, int index, KvHistory cache, int position)
    {
        // Restoring a missing prefix would overwrite pending expert uploads.
        var (owner, end) = mirrors[index];
        return length <= capacity - firstFree && cache.Identity.Reusable(owner, end, position) == position;
    }

    internal void RestoreKv(int index, KvHistory cache, int position, int width, int append = 0)
    {
        ReclaimKv(index, position + append);
        var (owner, end) = mirrors[index];
        var resident = cache.Identity.Reusable(owner, end, position);
        mirrors[index] = default;
        if (resident == position)
            return;
        // Upload the prefix in bounded pieces through the same pinned
        // buffer. The wait protects it from reuse until each DMA completes.
        // Scratch capacity and Host offsets are measured in FP32 slots.
        // A pair of binary16 values occupies exactly one slot.
        var stride = halfKv ? width : checked(2 * width);
        if (stride <= 0 || stride > capacity || position > KvTokens ||
            (long)stride * KvTokens * sizeof(float) != KvBytes / mirrors.Length)
            throw new ArgumentException("Invalid CUDA KV restore dimensions.");
        for (var t = resident; t < position;)
        {
            var count = Math.Min(capacity / stride, position - t);
            var target = Host(0, count * stride);
            if (halfKv)
                cache.CopyInterleaved(t, count, MemoryMarshal.Cast<float, Half>(target));
            else
                cache.CopyInterleaved(t, count, target);
            var bytes = (long)count * stride * sizeof(float);
            var dest = History(index) + (ulong)t * (ulong)stride * sizeof(float);
            Check(cuMemcpyHtoDAsync_v2(dest, host, (nuint)bytes, stream));
            Finish();
            Interlocked.Add(ref uploads, bytes);
            t += count;
        }
    }

    internal void CommitKv(int index, KvHistory cache, int end) => mirrors[index] = (cache.Identity, end);

    // Rejected lookahead rows are outside the causal prefix. Keep the
    // accepted rows resident and overwrite the suffix on the next pass.
    internal void TruncateKv(KvHistory[] histories, int position)
    {
        if (position >= KvTokens)
            return;
        using var scope = Enter();
        for (var i = 0; i < mirrors.Length; i++)
        {
            var (owner, end) = mirrors[i];
            if (end > position && owner == histories[i].Identity)
                mirrors[i] = (owner, position);
        }
    }

    // Group only query heads that share a KV head. Keep enough independent
    // blocks for small batches, where grouping can underutilize the device.
    internal static int AttentionGroup(int n, int heads, int kvHeads, int d)
    {
        if (d != 128 || n == 1)
            return 1;
        var group = heads / kvHeads;
        var queries = (long)heads * n;
        if (queries >= 1280 && group % 4 == 0)
            return 4;
        return queries >= 640 && group % 2 == 0 ? 2 : 1;
    }

    // Keep enough independent warps for small batches. Each split holds
    // a 128-vector plus the peak and mass for each query. Fall back when
    // the already reserved workspace cannot hold a full split.
    internal static int TensorParts(int first, int n, int heads, int kvHeads, int d, int room)
    {
        if (d != 128 || n < 16 || first < 128)
            return 0;
        long rows = (long)n * heads;
        var available = (room - rows * d) / (rows * (d + 2));
        if (available <= 0)
            return 0;
        var warps = ((rows / kvHeads + 15) / 16) * kvHeads;
        return (int)Math.Min(available, Math.Min(8, (1536 + warps - 1) / warps));
    }

    // Device offsets count FP32 elements from the start of scratch. The
    // host offset skips any expert output still pending on the same stream.
    internal readonly record struct AttentionBatch(int Layer, int Position, int Count, int Heads, int KvHeads,
        int HeadWidth, int Width, float Epsilon, int HostOffset, bool Replayable)
    {
        public int Header => (Count + 2) * HeadWidth + (Replayable ? PositionHeader : 0);
        public int Q => Header + Count * Width;
        public int K => Q + Count * Heads * HeadWidth;
        public int Projected => K + Count * 2 * KvHeads * HeadWidth;
        public int Attention => Projected + Count * Width;
        public int OutputSize => Attention - K;
    }

    internal readonly record struct AttentionGrid(int Blocks, bool Flash)
    {
        // Round only the launch grid. Each kernel reads the live position and
        // uses the exact number of tiles to address the scratch space.
        public AttentionGrid ForReplay() => this with
        {
            Blocks = Math.Min(65535, (int)System.Numerics.BitOperations.RoundUpToPowerOf2((uint)Blocks))
        };
    }

    private AttentionGrid PlanAttention(int first, int n, int heads, int d, int output)
    {
        if (first < 0 || n < 1 || first > KvTokens - n)
            throw new ArgumentOutOfRangeException(nameof(first));
        if (n != 1 || d != 128 || first < SplitThreshold)
            return default;
        var room = capacity - output;
        var chunks = first / 64 + 1;
        if (flashDecode && chunks <= 65535 && (long)heads * (d + chunks * (d + 2)) <= room)
            return new(chunks, true);
        var tiles = first / 128 + 1;
        return tiles <= 65535 && (long)(tiles + 1) * heads * d <= room ? new(tiles, false) : default;
    }

    internal void Attend(int index, int first, int n, int heads, int kvHeads, int d, float epsilon, int input, int output) =>
        Attend(index, first, n, heads, kvHeads, d, epsilon, input, output, PlanAttention(first, n, heads, d, output));

    private void Attend(int index, int first, int n, int heads, int kvHeads, int d, float epsilon,
        int input, int output, AttentionGrid grid)
    {
        var query = At(input, checked(n * (heads + 2 * kvHeads) * d));
        var parameters = scratch;
        var history = History(index);
        var result = At(output, checked(n * heads * d));
        void** prepare = stackalloc void*[9] { &query, &parameters, &history, &first, &n, &heads, &kvHeads, &d, &epsilon };
        Check(cuLaunchKernel(prepareHeads, (uint)(heads + kvHeads), (uint)n, 1, 32, 1, 1, 0, stream, prepare, null));
        void** run = stackalloc void*[7] { &query, &history, &result, &first, &heads, &kvHeads, &d };
        // Single-token kernels borrow only the unused projection workspace.
        // Flash stores a 128-vector, peak and mass per 64 keys. Ordered decode
        // stores one score per key padded to 128. Both grids split along Y.
        int parts = tensorPrefill && halfKv ? TensorParts(first, n, heads, kvHeads, d, capacity - output) : 0;
        if (parts > 0)
        {
            int rows = n * heads;
            run[6] = &n;
            Check(cuLaunchKernel(tensorSplit, (uint)((rows / kvHeads + 15) / 16), (uint)kvHeads, (uint)parts,
                32, 1, 1, 0, stream, run, null));
            void** merge = stackalloc void*[2] { &result, &parts };
            Check(cuLaunchKernel(tensorMerge, (uint)rows, 1, 1, 128, 1, 1, 0, stream, merge, null));
            Interlocked.Add(ref tensorPrefillTokens, n);
            Interlocked.Add(ref launches, 3);
        }
        else if (grid.Blocks != 0)
        {
            Check(cuLaunchKernel(grid.Flash ? flashSplit : scoreHeads, (uint)heads, (uint)grid.Blocks, 1,
                grid.Flash ? 128u : 256u, 1, 1, 0, stream, run, null));
            Check(cuLaunchKernel(grid.Flash ? flashMerge : weightHeads, (uint)heads, 1, 1, 128, 1, 1, 0, stream, run, null));
            if (grid.Flash)
                Interlocked.Increment(ref flashTokens);
            Interlocked.Add(ref launches, 3);
        }
        else
        {
            var group = AttentionGroup(n, heads, kvHeads, d);
            var kernel = group switch { 4 => attendQuartet, 2 => attendPair, _ => attendHeads };
            var threads = group == 1 ? 256u : 128u;
            Check(cuLaunchKernel(kernel, (uint)(heads / group), (uint)n, 1, threads, 1, 1, 0, stream, run, null));
            if (group > 1)
                Interlocked.Add(ref groupedAttentionTokens, n);
            Interlocked.Add(ref launches, 2);
        }
        Interlocked.Add(ref attentionTokens, n);
    }
}
