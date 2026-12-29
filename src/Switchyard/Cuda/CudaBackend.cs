using System.Runtime.InteropServices;
using static Switchyard.CudaDriver;

namespace Switchyard;

internal sealed record CudaOptions(int Device = 0, long? WeightLimit = null,
    CudaPlacement Placement = CudaPlacement.RoundRobin, RoutingTrace? Calibration = null, bool Graphs = false,
    double[]? SavingsUs = null, string? MeasuredDevice = null, int KvTokens = 0)
{
    public bool Verification { get; init; }
    public long PrefillBytes { get; init; }
    public bool KvExperts { get; init; }
    public bool AdaptivePrefill { get; init; }
    public bool DeviceRouting { get; init; }
    public bool FlashDecode { get; init; }
    public bool TensorPrefill { get; init; }
    public int MoeBatch { get; init; }
    public int MoeMinimum { get; init; }
    public bool MoeHalf { get; init; }
    public TuningResidency? ExpectedResidency { get; init; }

    public void CheckPlatform()
    {
        if (Device < 0 || WeightLimit is <= 0)
            throw new ArgumentException("Expected a nonnegative device ordinal and a positive weight budget.");
        if ((!OperatingSystem.IsWindows() && !OperatingSystem.IsLinux()) || !Environment.Is64BitProcess)
            throw new NotSupportedException("CUDA requires 64-bit Windows or Linux with an NVIDIA driver.");
    }
}
internal sealed record CudaStats(string Device, long WeightBytes, long WorkspaceBytes, int Projections,
    int Experts, long Launches, long UploadedBytes, long DownloadedBytes, long DeviceAssignments, long HostAssignments,
    long GraphReplays, long ExpertReplacements, string? Placement = null, long? Budget = null,
    long PrefetchBytes = 0, long PrefetchHits = 0, long PrefetchEvaluated = 0, long PrefetchSkipped = 0,
    long KvBytes = 0, long AttentionTokens = 0, bool FlashDecode = false,
    long FlashTokens = 0, long GroupedAttentionTokens = 0, long PrefillBytes = 0,
    long StreamedBytes = 0, long StreamedExperts = 0, long StreamedAssignments = 0,
    long ExpertGraphReplays = 0, long DeviceRoutes = 0,
    bool AdaptivePrefill = false, double PrefillCalibrationMs = 0, long PrefillSkipped = 0,
    long PrefillReused = 0, long PrefillReusedAssignments = 0, long AttentionGraphReplays = 0,
    bool KvExperts = false, long KvExpertBytes = 0, long TensorPrefillTokens = 0,
    long MoePrefillTokens = 0, int MoePrefillBatch = 0, int MoePrefillMinimum = 0, long MoePrefillBytes = 0,
    long MoePrefillGroups = 0, double MoeCalibrationMs = 0, bool MoeSharesOutput = false, long MoeRestoredBytes = 0, string? MoePrecision = null);

internal sealed partial class WeightMatrix
{
    internal CudaBackend? Device { get; set; }
    internal ulong Address { get; set; }
}

// One model owns one nonblocking stream, a packed weight arena and fixed
// scratch space. Context bindings are thread-local, including in Kestrel.
internal sealed unsafe partial class CudaBackend : IDisposable
{
    private int device;
    private nint context, stream, module, project, activate, round;
    private nint host;
    private ulong arena, scratch, mapped;
    private nint stage;
    private readonly int capacity;
    private long uploads, downloads, launches, deviceAssignments, hostAssignments;
    private long expertGraphReplays, deviceRoutes;
    private int projections, experts;
    private readonly List<WeightMatrix> matrices = [];
    internal bool Verification { get; }
    public long WeightBytes { get; private set; }
    public long Budget { get; private set; }
    public long WorkspaceBytes { get; private set; }
    public string Name { get; private set; } = "";
    public TuningResidency Residency => new(Name, WeightBytes, WorkspaceBytes, matrices.Count, experts);
    internal CudaPlacement Placement { get; }
    private readonly string placement;
    public CudaStats Stats => new(Name, WeightBytes, WorkspaceBytes, projections, experts,
        Interlocked.Read(ref launches), Interlocked.Read(ref uploads), Interlocked.Read(ref downloads),
        Interlocked.Read(ref deviceAssignments), Interlocked.Read(ref hostAssignments),
        Interlocked.Read(ref graphReplays), Interlocked.Read(ref replacements), placement, Budget,
        Interlocked.Read(ref prefetchBytes), Interlocked.Read(ref hits), Interlocked.Read(ref predictions),
        Interlocked.Read(ref skipped), KvBytes, Interlocked.Read(ref attentionTokens),
        flashDecode, Interlocked.Read(ref flashTokens), Interlocked.Read(ref groupedAttentionTokens),
        PrefillBytes, StreamedBytes, StreamedExperts, StreamedAssignments,
        Interlocked.Read(ref expertGraphReplays), Interlocked.Read(ref deviceRoutes),
        AdaptivePrefill, PrefillCalibrationMs, Interlocked.Read(ref prefillSkipped),
        Interlocked.Read(ref prefillReused), Interlocked.Read(ref prefillReusedAssignments),
        Interlocked.Read(ref attentionGraphReplays), KvExperts, Interlocked.Read(ref kvExpertBytes),
        Interlocked.Read(ref tensorPrefillTokens), Moe == null ? 0 : Interlocked.Read(ref Moe.Tokens),
        Moe?.Shape.Batch ?? 0, Moe?.Minimum ?? 0, Moe == null ? 0 : Interlocked.Read(ref Moe.Bytes),
        Moe == null ? 0 : Interlocked.Read(ref Moe.Groups), Moe?.CalibrationMs ?? 0, Moe?.SharesOutput == true,
        Moe == null ? 0 : Interlocked.Read(ref Moe.RestoredBytes), Moe?.Shape.Precision);

    public void Routed(int onDevice, int total)
    {
        Interlocked.Add(ref deviceAssignments, onDevice);
        Interlocked.Add(ref hostAssignments, total - onDevice);
    }

    public override string ToString() =>
        $"CUDA          {Name} · {WeightBytes / 1048576.0:F2} MiB resident · {WorkspaceBytes / 1048576.0:F2} MiB scratch · {KvBytes / 1048576.0:F2} MiB device KV · {projections} matrices · {experts} experts" +
        (PrefillBytes == 0 ? "" : $" · {PrefillBytes / 1048576.0:F2} MiB prefill slots") +
        (AdaptivePrefill ? $" · adaptive prefill ({PrefillCalibrationMs:F1} ms calibration)" : "") +
        (KvExperts ? " · KV expert cache" : "") +
        (Moe == null ? "" : Moe.Minimum > Moe.Shape.Batch ? " · MoE prefill inactive after calibration" :
            $" · MoE prefill {Moe.Shape.Precision} {Moe.Minimum}–{Moe.Shape.Batch} tokens with {2.0 * Moe.Shape.BankBytes / 1048576:F1} MiB staging" +
            (Moe.SharesOutput ? " shared with output" : "")) +
        (tensorPrefill ? " · experimental Tensor Core prefill" : "") +
        (flashDecode ? " · experimental Flash-Decoding" : "");

    public CudaBackend(CudaOptions options, int elements)
    {
        options.CheckPlatform();
        Verification = options.Verification;
        AdaptivePrefill = options.AdaptivePrefill;
        flashDecode = options.FlashDecode;
        tensorPrefill = options.TensorPrefill;
        placement = CudaPlacementPlanner.Name(options.Placement);
        Placement = options.Placement;
        capacity = elements;
        WorkspaceBytes = checked(elements * sizeof(float));
        try
        {
            Check(cuInit(0));
            Check(cuDeviceGet(out device, options.Device));
            var name = stackalloc byte[256];
            Check(cuDeviceGetName(name, 256, device));
            Name = Marshal.PtrToStringUTF8((nint)name) ?? $"Device {options.Device}";
            if (options.MeasuredDevice != null && Name != options.MeasuredDevice)
                throw new InvalidDataException("The expert cost profile names a different GPU.");
            Check(cuDevicePrimaryCtxRetain(out context, device));
            using var scope = Enter();
            using var source = typeof(CudaBackend).Assembly.GetManifestResourceStream("Switchyard.Projection.ptx")
                ?? throw new InvalidDataException("Missing CUDA program.");
            var image = new byte[source.Length + 1];
            source.ReadExactly(image.AsSpan(0, image.Length - 1));
            fixed (byte* ptx = image)
                Check(cuModuleLoadData(out module, ptx));
            Check(cuModuleGetFunction(out project, module, "project"));
            Check(cuModuleGetFunction(out activate, module, "activate"));
            Check(cuModuleGetFunction(out round, module, "round_q8"));
            Check(cuStreamCreate(out stream, 1));
            InitializeGrouped(options.Graphs);
            Check(cuMemAlloc_v2(out scratch, (nuint)WorkspaceBytes));
            Check(cuMemAllocHost_v2(out host, (nuint)WorkspaceBytes));
            Check(cuModuleGetFunction(out stage, module, "stage"));
            if (cuMemHostGetDevicePointer_v2(out mapped, host, 0) != 0)
                mapped = 0; // Keep the DMA path when the host allocation cannot be mapped.
            Check(cuMemGetInfo_v2(out var free, out _));
            var available = (long)free - Math.Max(256L << 20, (long)free / 10);
            Budget = Math.Min(options.WeightLimit ?? long.MaxValue, available);
        }
        catch (Exception error)
        {
            Dispose();
            if (error is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
                throw new NotSupportedException("Install a compatible NVIDIA driver to use --cuda.", error);
            throw;
        }
    }

    // Place an entire projection group or expert together. Aligned offsets
    // let thousands of small experts share a single device allocation.
    internal void Reserve(bool expert, params ReadOnlySpan<WeightMatrix> group)
    {
        long size = 0;
        foreach (var matrix in group)
        {
            if (matrix.RowGroup != 1)
                throw new NotSupportedException("CUDA requires non-interleaved weights.");
            size = checked(size + AlignedBytes(matrix));
        }
        if (size > Budget - WeightBytes)
            return;
        foreach (var matrix in group)
            matrices.Add(matrix);
        WeightBytes += size;
        if (expert)
            experts++;
    }

    internal static long AlignedBytes(WeightMatrix matrix) => (matrix.RawBytes.Length + 255L) & ~255L;

    internal void Upload()
    {
        if (WeightBytes == 0)
            throw new NotSupportedException("No complete CUDA projection group fits the available weight budget.");
        using var scope = Enter();
        Check(cuMemAlloc_v2(out arena, (nuint)WeightBytes));
        var address = arena;
        foreach (var matrix in matrices)
        {
            var data = matrix.RawBytes;
            fixed (byte* ptr = data)
                Check(cuMemcpyHtoD_v2(address, ptr, (nuint)data.Length));
            matrix.Device = this;
            matrix.Address = address;
            address += (ulong)AlignedBytes(matrix);
            projections++;
        }
        Check(cuCtxSynchronize());
    }

    internal readonly ref struct Scope
    {
        private readonly Lock gate;

        public Scope(CudaBackend owner)
        {
            gate = owner.gate;
            gate.Enter();
            try
            {
                ObjectDisposedException.ThrowIf(owner.context == 0, owner);
                Check(cuCtxPushCurrent_v2(owner.context));
            }
            catch
            {
                gate.Exit();
                throw;
            }
        }

        public void Dispose()
        {
            try { Check(cuCtxPopCurrent_v2(out _)); }
            finally { gate.Exit(); }
        }
    }

    private readonly Lock gate = new();
    public Scope Enter() => new(this);

    private int Offset(int index, int length)
    {
        if (index < 0 || length < 0 || length > capacity - index)
            throw new ArgumentException("CUDA workspace exceeded.");
        return index * sizeof(float);
    }

    public Span<float> Host(int index, int length) => new((void*)(host + Offset(index, length)), length);
    private ulong At(int index, int length) => scratch + (ulong)Offset(index, length);

    // Small transfers on the inference stream can avoid a copy-engine
    // handoff. The tail contains complete 32-element blocks to round.
    public void UploadInput(int index, int length, int rounded = 0) =>
        UploadInput(index, length, rounded, index);

    public void UploadInput(int index, int length, int rounded, int hostIndex)
    {
        if (rounded < 0 || rounded > length || rounded % 32 != 0)
            throw new ArgumentException("Expected full Q8 activation blocks.");
        var offset = Offset(index, length);
        var address = scratch + (ulong)offset;
        var sourceOffset = Offset(hostIndex, length);
        var bytes = length * sizeof(float);
        if (mapped != 0 && bytes <= 64 * 1024)
        {
            var source = mapped + (ulong)sourceOffset;
            Stage(source, address, length, rounded);
        }
        else
        {
            Check(cuMemcpyHtoDAsync_v2(address, host + sourceOffset, (nuint)bytes, stream));
            if (rounded != 0)
                Round(index + length - rounded, rounded);
        }
        Interlocked.Add(ref uploads, bytes);
    }

    private void Stage(ulong source, ulong address, int length, int rounded)
    {
        void** args = stackalloc void*[4] { &source, &address, &length, &rounded };
        Check(cuLaunchKernel(stage, (uint)(length + 127) / 128, 1, 1, 128, 1, 1, 0, stream, args, null));
        Interlocked.Increment(ref launches);
    }

    public void Download(int index, int length) => Download(index, length, index);

    public void Download(int index, int length, int hostIndex, bool replayable = false)
    {
        var offset = Offset(index, length);
        var bytes = length * sizeof(float);
        var destination = Offset(hostIndex, length);
        var source = scratch + (ulong)offset;
        // A small graph result can use the same bitwise staging kernel in
        // reverse. Finish still fences the pinned host buffer before access.
        if (replayable && mapped != 0 && bytes <= 64 * 1024)
            Stage(source, mapped + (ulong)destination, length, 0);
        else
            Check(cuMemcpyDtoHAsync_v2(host + destination, source, (nuint)bytes, stream));
        Interlocked.Add(ref downloads, bytes);
    }

    public void Multiply(WeightMatrix matrix, int input, int output, int count)
    {
        if (matrix.Device != this)
            throw new InvalidOperationException("CUDA projection is not resident.");
        var address = matrix.Address;
        int width = matrix.Columns, rows = matrix.Rows;
        var x = At(input, checked(count * width));
        var y = At(output, checked(count * rows));
        var stride = matrix.Packed ? matrix.Stride : checked(width * sizeof(float));
        var type = matrix.Type;
        void** args = stackalloc void*[8] { &address, &x, &y, &width, &rows, &stride, &type, &count };
        Check(cuLaunchKernel(project, (uint)(rows + 3) / 4, (uint)(count + 3) / 4, 1, 128, 1, 1, 0, stream, args, null));
        Interlocked.Increment(ref launches);
    }

    public void Activate(int gate, int up, int n, bool quantized)
    {
        var g = At(gate, n);
        var u = At(up, n);
        void** args = stackalloc void*[3] { &g, &u, &n };
        var grid = (uint)(n + 127) / 128;
        Check(cuLaunchKernel(activate, grid, 1, 1, 128, 1, 1, 0, stream, args, null));
        Interlocked.Increment(ref launches);
        if (quantized)
            Round(gate, n);
    }

    public void Round(int input, int n)
    {
        if (n % 32 != 0)
            throw new ArgumentException("Expected full Q8 activation blocks.");
        var x = At(input, n);
        void** args = stackalloc void*[2] { &x, &n };
        Check(cuLaunchKernel(round, (uint)(n + 127) / 128, 1, 1, 128, 1, 1, 0, stream, args, null));
        Interlocked.Increment(ref launches);
    }

    public void Finish() => Check(cuStreamSynchronize(stream));

    public void Dispose()
    {
        using var guard = gate.EnterScope();
        if (context == 0)
            return;
        // The upload thread has its own CUDA context binding. Join it even
        // if this thread can no longer bind the context during teardown.
        transfers?.StopWorker();
        foreach (var matrix in matrices)
            matrix.Device = null;
        if (cuCtxPushCurrent_v2(context) == 0)
        {
            if (stream != 0)
                cuStreamSynchronize(stream);
            Moe?.Release();
            transfers?.Release();
            if (kvArena != 0)
                cuMemFree_v2(kvArena);
            ReleaseGrouped();
            if (arena != 0)
                cuMemFree_v2(arena);
            if (scratch != 0)
                cuMemFree_v2(scratch);
            if (host != 0)
                cuMemFreeHost(host);
            if (stream != 0)
                cuStreamDestroy_v2(stream);
            if (module != 0)
                cuModuleUnload(module);
            cuCtxPopCurrent_v2(out _);
        }
        cuDevicePrimaryCtxRelease_v2(device);
        context = 0;
    }
}
