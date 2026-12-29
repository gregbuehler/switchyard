using System.Runtime.InteropServices;
using static Switchyard.CudaDriver;

namespace Switchyard;

// The router is a separate device copy. Ordinary batched prefill still uses
// the host router. The table is populated once after assigning GPU addresses.
internal sealed class DeviceRouter(WeightMatrix source)
{
    internal const int TableColumns = 12; // three 16-byte matrix descriptors
    internal WeightMatrix Weights { get; } = new(source.Columns, source.Rows,
        MemoryMarshal.Cast<byte, float>(source.RawBytes).ToArray());
    internal WeightMatrix Table { get; } = new(TableColumns, source.Rows, new float[TableColumns * source.Rows]);

    internal static long Bytes(ModelConfig config)
    {
        static long Aligned(long n) => (n + 255) & ~255L;
        return Aligned((long)config.ExpertCount * config.Width * sizeof(float)) +
            Aligned((long)config.ExpertCount * TableColumns * sizeof(float));
    }

    internal static void Validate(CudaOptions options, ModelConfig config)
    {
        if (options.DeviceRouting && (config.ExpertsUsed is < 1 or > 32 ||
            options.Placement is not (CudaPlacement.RoundRobin or CudaPlacement.Contiguous or
                CudaPlacement.Frequency or CudaPlacement.Balanced)))
            throw new ArgumentException("--cuda-routing requires a static MoE placement with at most 32 selected experts.");
    }

    internal const string NoLayer = "--cuda-routing needs every expert and the router of at least one layer on the GPU. Try contiguous placement or a larger budget.";
}

internal sealed partial class TransformerModel
{
    private DeviceRouter?[]? deviceRouters;

    private void RouteOnDevice(DeviceRouter router, Layer layer, State state, int position)
    {
        var gpu = Cuda!;
        using var scope = gpu.Enter();
        var format = layer.Experts[0];
        var q = Cpu.Quantize;
        state.Normalized.CopyTo(gpu.Host((CudaBackend.TileFloats + 1) * expertsUsed, width));
        var begin = gpu.BeginExperts();
        long submitted;
        int outputOffset;
        try
        {
            outputOffset = gpu.RunTiles(expertsUsed, 1, expertsUsed, expertsUsed, width, hiddenWidth,
                q && format.Gate.Packed, q && format.Up.Packed, q && format.Down.Packed, router);
            submitted = gpu.Submitted();
        }
        finally
        {
            gpu.Finish();
        }
        gpu.RecordTimes(begin, submitted, submitted, false);
        gpu.CollectRoute(outputOffset, state.Projected, state.Choices);
        OnRoute?.Invoke(layer.Id, position, state.Choices);
    }
}

internal sealed unsafe partial class CudaBackend
{
    private nint routeExperts;

    // A table contains addresses of immutable per-layer experts, so rolling
    // or adaptive replacement is prohibited while device routing is enabled.
    internal void UploadTable(DeviceRouter router, Func<int, (WeightMatrix Gate, WeightMatrix Up, WeightMatrix Down)> at)
    {
        using var scope = Enter();
        if (routeExperts == 0)
            Check(cuModuleGetFunction(out routeExperts, module, "route_experts"));
        var entries = new DeviceMatrix[router.Table.Rows * 3];
        for (var i = 0; i < router.Table.Rows; i++)
        {
            var (gate, up, down) = at(i);
            if (gate.Device != this || up.Device != this || down.Device != this)
                throw new InvalidOperationException("Missing resident expert for CUDA router.");
            entries[3 * i] = new(gate);
            entries[3 * i + 1] = new(up);
            entries[3 * i + 2] = new(down);
        }
        if (sizeof(DeviceMatrix) != 16 || sizeof(ExpertChoice) != 8 || router.Table.Device != this)
            throw new InvalidOperationException("Invalid device router layout.");
        fixed (DeviceMatrix* p = entries)
            Check(cuMemcpyHtoD_v2(router.Table.Address, (byte*)p, (nuint)router.Table.RawBytes.Length));
    }

    private void QueueRouter(DeviceRouter router, int ranks, int src, int act, int work)
    {
        var count = router.Weights.Rows;
        var table = router.Table.Address;
        var scores = At(work, count);
        var tiles = At(0, TileFloats * ranks);
        var weights = At(TileFloats * ranks, ranks);
        var choices = At(work + count, 2 * ranks);
        UploadInput(src, act - src);
        Multiply(router.Weights, src, work, 1);
        void** args = stackalloc void*[7] { &scores, &count, &ranks, &table, &tiles, &weights, &choices };
        Check(cuLaunchKernel(routeExperts, 1, 1, 1, 32, 1, 1, 0, stream, args, null));
        Interlocked.Increment(ref launches);
        // The first tile's staging area is dead after selection. Download the
        // route there so observers see the actual IDs and weights after Finish.
        Download(work + count, 2 * ranks, 0);
    }

    internal void CollectRoute(int offset, Span<float> result, Span<ExpertChoice> choices)
    {
        MemoryMarshal.Cast<float, ExpertChoice>(Host(0, choices.Length * 2)).CopyTo(choices);
        if (choices[0].Id < 0)
            throw new InvalidDataException("Non-finite expert router logit.");
        Host(offset, result.Length).CopyTo(result);
        Routed(choices.Length, choices.Length);
        Interlocked.Increment(ref deviceRoutes);
    }
}
