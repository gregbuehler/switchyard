using static Switchyard.CudaDriver;

namespace Switchyard;

internal sealed partial class TransformerModel
{
    private AdaptivePlacement? adaptive;
    private static long ExpertSize(Expert e) => CudaBackend.AlignedBytes(e.Gate) +
        CudaBackend.AlignedBytes(e.Up) + CudaBackend.AlignedBytes(e.Down);

    private sealed partial class State
    {
        // Cancelled and abandoned requests simply discard their observations.
        public AdaptiveRouting? Observations { get; } = model.adaptive?.Begin();
    }

    private sealed class AdaptivePlacement(CudaOptions options, int[] layerIds, int expertCount, long[] sizes)
    {
        private RoutingTrace? history = options.Calibration;
        public AdaptiveRouting Begin() => new(layerIds, expertCount, history);

        public void Update(TransformerModel model, RoutingTrace trace)
        {
            var gpu = model.Cuda!;
            using var scope = gpu.Enter();
            history = trace;
            var order = CudaPlacementPlanner.Order(options with { Calibration = trace }, layerIds, expertCount, sizes);
            // Exchange only equally sized slots. Avoid moving any other
            // weights and cap synchronous uploads at a request boundary.
            var cold = new Dictionary<long, Queue<(Expert Expert, long Score)>>();
            for (var i = order.Length - 1; i >= 0; i--)
            {
                var (index, id) = order[i];
                var expert = model.layers[index].Experts[id];
                if (!expert.Resident)
                    continue;
                if (!cold.TryGetValue(sizes[index], out var slots))
                    cold.Add(sizes[index], slots = new());
                slots.Enqueue((expert, trace.Counts[index][id]));
            }
            int moved = 0;
            foreach (var (index, id) in order)
            {
                var next = model.layers[index].Experts[id];
                if (next.Resident || !cold.TryGetValue(sizes[index], out var slots) ||
                    !slots.TryPeek(out var old) || old.Score >= trace.Counts[index][id])
                    continue;
                slots.Dequeue();
                gpu.Replace([old.Expert.Gate, old.Expert.Up, old.Expert.Down], [next.Gate, next.Up, next.Down]);
                if (++moved >= 32)
                    break;
            }
        }
    }
}

internal sealed unsafe partial class CudaBackend
{
    private long replacements;

    internal void Replace(ReadOnlySpan<WeightMatrix> old, ReadOnlySpan<WeightMatrix> next)
    {
        if (old.Length != 3 || next.Length != 3)
            throw new ArgumentException("Expected three expert projections.");
        var address = old[0].Address;
        long delta = 0;
        for (var i = 0; i < old.Length; i++)
        {
            if (old[i].Device != this || next[i].Device != null)
                throw new InvalidOperationException("Invalid CUDA expert exchange.");
            delta += AlignedBytes(old[i]) - AlignedBytes(next[i]);
        }
        if (delta != 0)
            throw new InvalidOperationException("CUDA expert slot size mismatch.");

        // Detach the old group before the first overwrite. On a copy error
        // neither expert can dispatch against partially replaced weights.
        foreach (var m in old)
            m.Device = null;
        if (transfers != null)
        {
            var bytes = transfers.Upload(address, next);
            Interlocked.Add(ref uploads, bytes);
            if (PrefetchEnabled)
                Interlocked.Add(ref prefetchBytes, bytes);
        }
        else
        {
            foreach (var m in next)
            {
                var data = m.RawBytes;
                fixed (byte* ptr = data)
                    Check(cuMemcpyHtoD_v2(address, ptr, (nuint)data.Length));
                Interlocked.Add(ref uploads, data.Length);
                m.Address = address;
                address += (ulong)AlignedBytes(m);
            }
            // A pageable upload can return while DMA is still in flight on
            // the default stream. Order the next inference behind these copies
            // without stalling the host or synchronizing unrelated streams.
            Check(cuEventRecord(uploaded, 0));
            Check(cuStreamWaitEvent(stream, uploaded, 0));
        }
        var first = matrices.IndexOf(old[0]);
        for (var i = 0; i < next.Length; i++)
        {
            next[i].Device = this;
            matrices[first + i] = next[i];
        }
        replacements++;
    }
}
