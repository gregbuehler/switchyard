using static Switchyard.CudaDriver;

namespace Switchyard;

internal sealed unsafe partial class CudaBackend
{
    internal bool GraphsEnabled { get; private set; }
    private long graphReplays;
    private readonly record struct GraphKey(WeightMatrix First, WeightMatrix? Second, WeightMatrix? Third, bool Quantized);
    private readonly record struct Captured(nint Exec, long Kernels, long Upload, long Download, int Result);
    private readonly Dictionary<GraphKey, Captured> graphs = [];

    // Capture fixed single-token projections. They always use the same
    // device weights, scratch offsets, shape and pinned transfer addresses.
    // The caller holds Enter() until all queued work is complete.
    public void Project(ReadOnlySpan<CpuMatVec.Projection> group, bool quantized, int width, int n)
    {
        foreach (var (matrix, _) in group)
            if (matrix.Device != this || matrix.Columns != width)
                throw new InvalidOperationException("Invalid CUDA projection group.");
        if (!GraphsEnabled || n != 1)
        {
            QueueProjection(group, quantized, width, n);
            return;
        }

        var key = new GraphKey(group[0].Matrix, group.Length >= 2 ? group[1].Matrix : null,
            group.Length == 3 ? group[2].Matrix : null, quantized);
        if (Replay(graphs, key, out _))
            return;
        var before = BeginCapture();
        try
        {
            QueueProjection(group, quantized, width, n);
        }
        catch
        {
            AbortCapture();
            throw;
        }
        EndCapture(graphs, key, before);
    }

    private (long Launches, long Uploads, long Downloads) BeginCapture()
    {
        Check(cuStreamBeginCapture_v2(stream, 1)); // thread-local capture
        return (launches, uploads, downloads);
    }

    private void AbortCapture()
    {
        if (cuStreamEndCapture(stream, out var partial) == 0 && partial != 0)
            cuGraphDestroy(partial);
    }

    private void EndCapture<T>(Dictionary<T, Captured> cache, T key,
        (long Launches, long Uploads, long Downloads) before, int result = 0) where T : struct
    {
        Check(cuStreamEndCapture(stream, out var graph));
        try
        {
            Check(cuGraphInstantiateWithFlags(out var exec, graph, 0));
            cache.Add(key, new Captured(exec, launches - before.Launches,
                uploads - before.Uploads, downloads - before.Downloads, result));
            Check(cuGraphLaunch(exec, stream));
        }
        finally
        {
            cuGraphDestroy(graph);
        }
    }

    private bool Replay<T>(Dictionary<T, Captured> cache, T key, out int result) where T : struct
    {
        result = 0;
        if (!cache.TryGetValue(key, out var capture))
            return false;
        Check(cuGraphLaunch(capture.Exec, stream));
        Interlocked.Increment(ref graphReplays);
        Interlocked.Add(ref launches, capture.Kernels);
        Interlocked.Add(ref uploads, capture.Upload);
        Interlocked.Add(ref downloads, capture.Download);
        result = capture.Result;
        return true;
    }

    internal const int PositionHeader = 8; // keep the input aligned to 32 bytes
    private long attentionGraphReplays;
    private readonly record struct AttentionKey(int Layer, bool Quantized, AttentionGrid Grid);
    private readonly Dictionary<AttentionKey, Captured> attentionGraphs = [];

    // The weights, KV arena and workspace of a layer have stable addresses.
    // RestoreKv and the host mirror commit stay outside the graph. Replay
    // uploads fresh inputs, rotation and position from the pinned buffer.
    internal void ProjectAttention(in AttentionBatch batch, WeightMatrix query, WeightMatrix key,
        WeightMatrix value, WeightMatrix output, bool quantized)
    {
        var position = batch.Position;
        var grid = PlanAttention(position, batch.Count, batch.Heads, batch.HeadWidth, batch.Attention);
        if (!batch.Replayable)
        {
            QueueAttention(batch, query, key, value, output, quantized, position, grid);
            return;
        }

        var slot = Host(batch.Header - PositionHeader, PositionHeader);
        slot.Clear();
        slot[^1] = BitConverter.Int32BitsToSingle(position);
        var cacheKey = new AttentionKey(batch.Layer, quantized, grid.ForReplay());
        if (Replay(attentionGraphs, cacheKey, out _))
        {
            Interlocked.Increment(ref attentionGraphReplays);
            Interlocked.Increment(ref attentionTokens);
            if (grid.Flash)
                Interlocked.Increment(ref flashTokens);
            return;
        }

        var before = BeginCapture();
        try
        {
            // A fixed negative offset from Q points to the position just before X.
            var offset = batch.Header - 1 - batch.Q;
            QueueAttention(batch, query, key, value, output, quantized, offset, cacheKey.Grid);
        }
        catch
        {
            AbortCapture();
            throw;
        }
        EndCapture(attentionGraphs, cacheKey, before);
    }

    private void QueueAttention(in AttentionBatch batch, WeightMatrix query, WeightMatrix key,
        WeightMatrix value, WeightMatrix output, bool quantized, int position, AttentionGrid grid)
    {
        var n = batch.Count;
        UploadInput(0, batch.Q, quantized && query.Packed ? n * batch.Width : 0, batch.HostOffset);
        ProjectQkv(query, key, value, n, batch.Header);
        Attend(batch.Layer, position, n, batch.Heads, batch.KvHeads, batch.HeadWidth, batch.Epsilon,
            batch.Q, batch.Attention, grid);
        if (quantized && output.Packed)
            Round(batch.Attention, n * output.Columns);
        Multiply(output, batch.Attention, batch.Projected, n);
        Download(batch.K, batch.OutputSize, batch.HostOffset + batch.Q, batch.Replayable);
    }

    // Tile addresses and expert IDs live in the pinned descriptor buffer.
    // Replaying the upload reads each token's new selection. A fully device-
    // routed layer instead captures its own immutable router and slot table.
    private readonly record struct ExpertKey(int Tiles, int Ranks, int Selected, int Width, int Hidden,
        bool Gate, bool Up, bool Down, DeviceRouter? Router);
    private readonly Dictionary<ExpertKey, Captured> expertGraphs = [];

    public int RunTiles(int tiles, int n, int ranks, int selected, int width, int hidden,
        bool roundGate, bool roundUp, bool roundDown, DeviceRouter? router = null, RankPrefix prefix = default)
    {
        if (prefix.Tokens != 0 && (n == 1 || prefix.Tokens > n || prefix.Ranks > ranks ||
            prefix.Inputs > selected || selected == n * ranks || router != null))
            throw new ArgumentException("Rank prefixes require a mixed expert batch.");
        if (roundGate != roundUp)
        {
            var src = tiles * TileFloats + (selected == n * ranks ? selected : prefix.Inputs);
            Host(src, n * width).CopyTo(Host(src + n * width, n * width));
        }
        if (!GraphsEnabled || n != 1)
            return QueueTiles(tiles, n, ranks, selected, width, hidden, roundGate, roundUp, roundDown, router, prefix);
        var key = new ExpertKey(tiles, ranks, selected, width, hidden, roundGate, roundUp, roundDown, router);
        if (Replay(expertGraphs, key, out var result))
        {
            Interlocked.Increment(ref expertGraphReplays);
            return result;
        }
        var before = BeginCapture();
        try
        {
            result = QueueTiles(tiles, n, ranks, selected, width, hidden, roundGate, roundUp, roundDown, router, prefix);
        }
        catch
        {
            AbortCapture();
            throw;
        }
        EndCapture(expertGraphs, key, before, result);
        return result;
    }

    private void QueueProjection(ReadOnlySpan<CpuMatVec.Projection> group, bool quantized, int width, int n)
    {
        var elements = checked(n * width);
        var roundOnUpload = quantized;
        foreach (var (matrix, _) in group)
            roundOnUpload &= matrix.Packed;
        UploadInput(0, elements, roundOnUpload ? elements : 0);
        var mixed = quantized && !roundOnUpload;
        var offset = elements;
        if (group.Length == 3 && group[1].Matrix.Rows == group[2].Matrix.Rows && !mixed)
        {
            ProjectQkv(group[0].Matrix, group[1].Matrix, group[2].Matrix, n);
            offset += n * (group[0].Matrix.Rows + 2 * group[1].Matrix.Rows);
        }
        else
        {
            // Float siblings must read the unrounded input first.
            for (var pass = 0; pass < (mixed ? 2 : 1); pass++)
            {
                if (pass == 1)
                    Round(0, elements);
                offset = elements;
                foreach (var (matrix, _) in group)
                {
                    if ((mixed && matrix.Packed) == (pass == 1))
                        Multiply(matrix, 0, offset, n);
                    offset += n * matrix.Rows;
                }
            }
        }
        Download(elements, offset - elements);
    }
}
