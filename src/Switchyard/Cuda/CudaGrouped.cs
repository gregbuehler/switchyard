using System.Diagnostics;
using System.Runtime.InteropServices;
using static Switchyard.CudaDriver;

namespace Switchyard;

internal sealed unsafe partial class CudaBackend
{
    // These structs are shared by C# and Projection.cu. Each expert tile
    // contains up to four token indices and their assigned output slots.
    [StructLayout(LayoutKind.Sequential)]
    private readonly struct DeviceMatrix(WeightMatrix matrix)
    {
        private readonly ulong weights = matrix.Address;
        private readonly int stride = matrix.Packed ? matrix.Stride : checked(matrix.Columns * sizeof(float));
        private readonly uint type = matrix.Type;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ExpertTile
    {
        public DeviceMatrix Gate, Up, Down;
        public fixed int Tokens[4];
        public fixed int Slots[4];
    }

    internal const int TileFloats = 20;
    private nint groupedGate, groupedDown, reduceRanks, qkv;
    private nint started, finished, uploaded;
    private long enqueueTicks, cpuTicks, waitTicks, activeLayers, overlappedLayers;
    private long projectionCalls, projectionSubmit, projectionWait, qkvWait;
    private double streamMs, overlapMs;
    public bool Profiling { get; set; }
    internal DecodeProfile.DeviceTotals DecodeCounters() => new(deviceAssignments, hostAssignments,
        launches, uploads, replacements, Ms(enqueueTicks), Ms(waitTicks), projectionCalls,
        Ms(projectionSubmit), Ms(projectionWait), Ms(qkvWait));

    public void FinishProjection(long start, bool isQkv)
    {
        if (!Profiling)
        {
            Finish();
            return;
        }
        var wait = Stopwatch.GetTimestamp();
        Finish();
        var elapsed = Stopwatch.GetTimestamp() - wait;
        projectionCalls++;
        projectionSubmit += wait - start;
        projectionWait += elapsed;
        if (isQkv)
            qkvWait += elapsed;
    }

    public string TimingSummary =>
        $"Expert timing {activeLayers} GPU layers · {overlappedLayers} mixed · {Ms(enqueueTicks):F2} ms enqueue · {Ms(cpuTicks):F2} ms CPU · {Ms(waitTicks):F2} ms wait · {streamMs:F2} ms stream · {overlapMs:F2} ms minimum span overlap (including warm-up)\n" +
        $"CUDA graphs   {graphs.Count} captured · {graphReplays} replays · {replacements} expert replacements";

    private static double Ms(long ticks) => ticks * 1000.0 / Stopwatch.Frequency;

    private void InitializeGrouped(bool useGraphs)
    {
        if (sizeof(ExpertTile) != TileFloats * sizeof(float))
            throw new InvalidOperationException("Unexpected CUDA expert tile layout.");
        graphsEnabled = useGraphs;
        Check(cuModuleGetFunction(out groupedGate, module, "grouped_gate"));
        Check(cuModuleGetFunction(out groupedDown, module, "grouped_down"));
        Check(cuModuleGetFunction(out reduceRanks, module, "reduce_ranks"));
        Check(cuModuleGetFunction(out qkv, module, "qkv"));
        Check(cuEventCreate(out started, 0));
        Check(cuEventCreate(out finished, 0));
        Check(cuEventCreate(out uploaded, 2)); // CU_EVENT_DISABLE_TIMING
    }

    private void ReleaseGrouped()
    {
        if (started != 0) cuEventDestroy_v2(started);
        if (finished != 0) cuEventDestroy_v2(finished);
        if (uploaded != 0) cuEventDestroy_v2(uploaded);
        foreach (var graph in graphs.Values)
            cuGraphExecDestroy(graph.Exec);
    }

    public long BeginExperts()
    {
        if (!Profiling)
            return 0;
        var now = Stopwatch.GetTimestamp();
        Check(cuEventRecord(started, stream));
        return now;
    }

    public long Submitted()
    {
        if (!Profiling)
            return 0;
        Check(cuEventRecord(finished, stream));
        return Stopwatch.GetTimestamp();
    }

    public void RecordTimes(long begin, long submitted, long wait, bool mixed)
    {
        if (!Profiling)
            return;
        var end = Stopwatch.GetTimestamp();
        Check(cuEventElapsedTime(out var ms, started, finished));
        activeLayers++;
        if (mixed) overlappedLayers++;
        enqueueTicks += submitted - begin;
        cpuTicks += wait - submitted;
        waitTicks += end - wait;
        streamMs += ms;
        // Intersection of the two intervals is at least their summed
        // lengths minus the length of the enclosing wall-clock interval.
        if (mixed)
            overlapMs += Math.Max(0, ms - Ms(submitted - begin + end - wait));
    }

    public void SetTile(int index, WeightMatrix gate, WeightMatrix up, WeightMatrix down,
        ReadOnlySpan<int> tokens, ReadOnlySpan<int> slots)
    {
        if (gate.Device != this || up.Device != this || down.Device != this)
            throw new InvalidOperationException("Expert is not resident.");
        transfers?.WaitFor(gate, stream);
        ref var tile = ref MemoryMarshal.Cast<float, ExpertTile>(Host(index * TileFloats, TileFloats))[0];
        tile.Gate = new(gate);
        tile.Up = new(up);
        tile.Down = new(down);
        for (var i = 0; i < 4; i++)
        {
            tile.Tokens[i] = i < tokens.Length ? tokens[i] : -1;
            tile.Slots[i] = i < slots.Length ? slots[i] : -1;
        }
    }

    public void ProjectQkv(WeightMatrix query, WeightMatrix key, WeightMatrix value, int count, int start = 0)
    {
        DeviceMatrix q = new(query), k = new(key), v = new(value);
        var width = query.Columns;
        int qr = query.Rows, kr = key.Rows;
        var rows = checked(qr + 2 * kr);
        var x = At(start, count * width);
        var y = At(start + count * width, count * rows);
        void** args = stackalloc void*[9] { &q, &k, &v, &x, &y, &width, &qr, &kr, &count };
        Check(cuLaunchKernel(qkv, (uint)(rows + 3) / 4, (uint)(count + 3) / 4, 1, 128, 1, 1, 0, stream, args, null));
        Interlocked.Increment(ref launches);
    }

    public int RunTiles(int tiles, int n, int ranks, int selected, int width, int hidden,
        bool roundGate, bool roundUp, bool roundDown)
    {
        var reduce = selected == n * ranks;
        var meta = tiles * TileFloats;
        var src = meta + (reduce ? selected : 0);
        var size = n * width;
        var linear = src + size;
        var act = linear + (roundGate != roundUp ? size : 0);
        var length = selected * hidden;
        var dst = act + length;
        var info = At(0, meta);
        var mid = At(act, length);
        var result = At(dst, selected * width);
        // A mixed F32/packed gate and up pair needs both input versions.
        // Both projections share the same version in the common case.
        if (roundGate != roundUp)
            Host(src, size).CopyTo(Host(linear, size));
        UploadInput(0, act, roundGate && roundUp ? size : 0);
        if (roundGate != roundUp)
            Round(src, size);
        var gx = At(roundGate || !roundUp ? src : linear, size);
        var ux = At(roundUp || !roundGate ? src : linear, size);
        void** gateArgs = stackalloc void*[6] { &info, &gx, &ux, &mid, &width, &hidden };
        Check(cuLaunchKernel(groupedGate, (uint)(hidden + 3) / 4, (uint)tiles, 1, 128, 1, 1, 0, stream, gateArgs, null));
        Interlocked.Increment(ref launches);
        if (roundDown)
            Round(act, length);
        void** downArgs = stackalloc void*[5] { &info, &mid, &result, &hidden, &width };
        Check(cuLaunchKernel(groupedDown, (uint)(width + 3) / 4, (uint)tiles, 1, 128, 1, 1, 0, stream, downArgs, null));
        Interlocked.Increment(ref launches);
        if (reduce)
        {
            var weights = At(meta, selected);
            var reduced = At(src, size);
            void** args = stackalloc void*[5] { &result, &weights, &reduced, &width, &ranks };
            Check(cuLaunchKernel(reduceRanks, (uint)(width + 127) / 128, (uint)n, 1, 128, 1, 1, 0, stream, args, null));
            Interlocked.Increment(ref launches);
        }
        var outputOffset = reduce ? src : dst;
        Download(outputOffset, reduce ? size : selected * width);
        return outputOffset;
    }
}
