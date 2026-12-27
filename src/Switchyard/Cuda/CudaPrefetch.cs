using static Switchyard.CudaDriver;

namespace Switchyard;

internal sealed unsafe partial class CudaBackend
{
    private ExpertTransfers? transfers;
    private long prefetchBytes, hits, predictions, skipped;
    internal bool PrefetchEnabled { get; }

    internal void RecordPrediction(bool hit)
    {
        Interlocked.Increment(ref predictions);
        if (hit)
            Interlocked.Increment(ref hits);
    }

    // Called under Enter(), after all uses of the old experts have finished.
    // A cancelled session may leave DMA running. Never overwrite its staging
    // memory or recycle events until the copy stream has drained.
    internal bool BeginPrefetch(int count)
    {
        if (!PrefetchEnabled)
            throw new InvalidOperationException("Predictive placement is disabled.");
        transfers ??= new ExpertTransfers();
        if (transfers.Begin())
            return true;
        Interlocked.Add(ref skipped, count);
        return false;
    }

    private sealed class ExpertTransfers
    {
        private const int NotReady = 600; // CUDA_ERROR_NOT_READY
        private readonly nint[] ready = new nint[RollingRouting.MaxSwaps];
        private readonly WeightMatrix?[] gates = new WeightMatrix?[RollingRouting.MaxSwaps];
        private nint copy, staging;
        private int count, used;

        public bool Begin()
        {
            if (copy == 0)
                Check(cuStreamCreate(out copy, 1)); // CU_STREAM_NON_BLOCKING
            else
            {
                var status = cuStreamQuery(copy);
                if (status == NotReady)
                    return false;
                Check(status);
            }
            if (staging == 0)
                Check(cuMemAllocHost_v2(out staging, (nuint)RollingRouting.ByteBudget));
            Array.Clear(gates, 0, count);
            count = used = 0;
            return true;
        }

        public int Upload(ulong address, ReadOnlySpan<WeightMatrix> next)
        {
            if (count == ready.Length)
                throw new InvalidOperationException("CUDA prefetch queue is full.");
            if (ready[count] == 0)
                Check(cuEventCreate(out ready[count], 2)); // CU_EVENT_DISABLE_TIMING
            var start = used;
            foreach (var matrix in next)
            {
                var bytes = AlignedBytes(matrix);
                if (bytes > RollingRouting.ByteBudget - used)
                    throw new InvalidOperationException("CUDA prefetch byte budget exceeded.");
                var dest = new Span<byte>((void*)(staging + used), (int)bytes);
                matrix.RawBytes.CopyTo(dest);
                dest[matrix.RawBytes.Length..].Clear();
                matrix.Address = address + (ulong)(used - start);
                used += dest.Length;
            }
            Check(cuMemcpyHtoDAsync_v2(address, staging + start, (nuint)(used - start), copy));
            Check(cuEventRecord(ready[count], copy));
            gates[count++] = next[0];
            return used - start;
        }

        // Queue the dependency before tile submission or graph replay. Other
        // layers, attention and CPU work can proceed during the transfer.
        public void WaitFor(WeightMatrix gate, nint compute)
        {
            for (var i = 0; i < count; i++)
                if (gates[i] == gate)
                {
                    Check(cuStreamWaitEvent(compute, ready[i], 0));
                    gates[i] = null;
                    return;
                }
        }

        public void Release()
        {
            if (copy != 0)
                cuStreamSynchronize(copy);
            foreach (var handle in ready)
                if (handle != 0)
                    cuEventDestroy_v2(handle);
            if (staging != 0)
                cuMemFreeHost(staging);
            if (copy != 0)
                cuStreamDestroy_v2(copy);
        }
    }
}
