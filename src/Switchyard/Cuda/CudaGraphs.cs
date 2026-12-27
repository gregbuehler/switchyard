using static Switchyard.CudaDriver;

namespace Switchyard;

internal sealed unsafe partial class CudaBackend
{
    private bool graphsEnabled;
    private long graphReplays;
    private readonly record struct GraphKey(WeightMatrix First, WeightMatrix? Second, WeightMatrix? Third, bool Quantized);
    private readonly record struct Captured(nint Exec, long Kernels, long Upload, long Download);
    private readonly Dictionary<GraphKey, Captured> graphs = [];

    // Capture only fixed single-token projections. They always use the same
    // device weights, scratch offsets, shape and pinned transfer addresses.
    // The caller holds Enter() until all queued work is complete.
    public void Project(ReadOnlySpan<CpuMatVec.Projection> group, bool quantized, int width, int n)
    {
        foreach (var (matrix, _) in group)
            if (matrix.Device != this || matrix.Columns != width)
                throw new InvalidOperationException("Invalid CUDA projection group.");
        if (!graphsEnabled || n != 1)
        {
            QueueProjection(group, quantized, width, n);
            return;
        }

        var key = new GraphKey(group[0].Matrix, group.Length >= 2 ? group[1].Matrix : null,
            group.Length == 3 ? group[2].Matrix : null, quantized);
        if (!graphs.TryGetValue(key, out var capture))
        {
            var before = (launches, uploads, downloads);
            Check(cuStreamBeginCapture_v2(stream, 1)); // thread-local capture
            try
            {
                QueueProjection(group, quantized, width, n);
            }
            catch
            {
                if (cuStreamEndCapture(stream, out var partial) == 0 && partial != 0)
                    cuGraphDestroy(partial);
                throw;
            }
            Check(cuStreamEndCapture(stream, out var graph));
            try
            {
                Check(cuGraphInstantiateWithFlags(out var exec, graph, 0));
                capture = new Captured(exec, launches - before.launches, uploads - before.uploads, downloads - before.downloads);
                graphs.Add(key, capture);
            }
            finally
            {
                cuGraphDestroy(graph);
            }
        }
        else
        {
            graphReplays++;
            Interlocked.Add(ref launches, capture.Kernels);
            Interlocked.Add(ref uploads, capture.Upload);
            Interlocked.Add(ref downloads, capture.Download);
        }
        Check(cuGraphLaunch(capture.Exec, stream));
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
