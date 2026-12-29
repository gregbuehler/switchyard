using static Switchyard.CudaDriver;

namespace Switchyard;

internal sealed unsafe partial class CudaBackend
{
    private ExpertTransfers? transfers;
    private bool usePageableTransfers;
    private long prefetchBytes, hits, predictions, skipped;
    private bool PrefetchEnabled => Placement == CudaPlacement.Prefetch;

    internal void RecordPrediction(bool hit)
    {
        Interlocked.Increment(ref predictions);
        if (hit)
            Interlocked.Increment(ref hits);
    }

    // Called under Enter(), after all uses of the old experts have finished.
    // A cancelled session may leave DMA running. Never overwrite its staging
    // memory or recycle events until the copy stream has drained.
    internal bool BeginExpertTransfers(int count, long[] sizes)
    {
        if (usePageableTransfers)
            return true;
        if (transfers == null)
        {
            // Rolling can select one expert larger than the staging budget.
            // Keep the pageable path for such models and hosts low on pinned RAM.
            const int outOfMemory = 2; // CUDA_ERROR_OUT_OF_MEMORY
            var largest = sizes.Max();
            if (!PrefetchEnabled && largest > RollingRouting.ByteBudget)
            {
                usePageableTransfers = true;
                return true;
            }
            var capacity = Math.Min(RollingRouting.ByteBudget, largest * RollingRouting.MaxSwaps);
            var status = cuMemAllocHost_v2(out var staging, (nuint)capacity);
            if (!PrefetchEnabled && status == outOfMemory)
            {
                usePageableTransfers = true;
                return true;
            }
            Check(status);
            transfers = new ExpertTransfers(staging, capacity, context);
        }

        // Predictions are optional. Rolling and cost exchanges must be
        // applied in order, independent of copy stream timing.
        if (transfers.Begin(wait: !PrefetchEnabled))
            return true;
        Interlocked.Add(ref skipped, count);
        return false;
    }

    private sealed class ExpertTransfers(nint staging, long capacity, nint context)
    {
        private const int NotReady = 600; // CUDA_ERROR_NOT_READY
        private readonly nint[] ready = new nint[RollingRouting.MaxSwaps];
        private readonly WeightMatrix?[] gates = new WeightMatrix?[RollingRouting.MaxSwaps];
        private readonly record struct UploadJob(ulong Address, int Start, int Bytes,
            WeightMatrix Gate, WeightMatrix Up, WeightMatrix Down);
        private readonly UploadJob[] jobs = new UploadJob[RollingRouting.MaxSwaps];
        private ExpertUploadWorker? worker;
        private nint copy;
        private int count, used;

        public bool Begin(bool wait)
        {
            if (copy == 0)
            {
                Check(cuStreamCreate(out copy, 1)); // CU_STREAM_NON_BLOCKING
                // Keep the predictive policy's nonblocking skip decision and
                // avoid starting another thread for tiny models.
                if (wait && capacity >= 64 * 1024)
                    worker = new ExpertUploadWorker(SubmitOnWorker);
            }
            else if (wait)
            {
                // All submissions must reach the copy stream before its
                // fence can protect buffer and event reuse.
                worker?.WaitFor(count - 1);
                Check(cuStreamSynchronize(copy));
                worker?.Reset();
            }
            else
            {
                var status = cuStreamQuery(copy);
                if (status == NotReady)
                    return false;
                Check(status);
            }
            Array.Clear(gates, 0, count);
            count = used = 0;
            return true;
        }

        public int Upload(ulong address, ReadOnlySpan<WeightMatrix> next)
        {
            if (count == ready.Length)
                throw new InvalidOperationException("CUDA expert transfer queue is full.");
            if (ready[count] == 0)
                Check(cuEventCreate(out ready[count], 2)); // CU_EVENT_DISABLE_TIMING
            var start = used;
            foreach (var matrix in next)
            {
                var bytes = AlignedBytes(matrix);
                if (bytes > capacity - used)
                    throw new InvalidOperationException("CUDA expert transfer byte budget exceeded.");
                matrix.Address = address + (ulong)(used - start);
                used += (int)bytes;
            }
            jobs[count] = new(address, start, used - start, next[0], next[1], next[2]);
            if (worker == null)
                Submit(count);
            else
                worker.Enqueue();
            gates[count++] = next[0];
            return used - start;
        }

        // Never enter the backend lock from this thread. A consumer may be
        // holding it while waiting for an event to be recorded.
        private void SubmitOnWorker(int index)
        {
            Check(cuCtxPushCurrent_v2(context));
            try { Submit(index); }
            finally { Check(cuCtxPopCurrent_v2(out _)); }
        }

        private void Submit(int index)
        {
            var job = jobs[index];
            var destination = new Span<byte>((void*)(staging + job.Start), job.Bytes);
            Pack(job.Gate, ref destination);
            Pack(job.Up, ref destination);
            Pack(job.Down, ref destination);
            Check(cuMemcpyHtoDAsync_v2(job.Address, staging + job.Start, (nuint)job.Bytes, copy));
            Check(cuEventRecord(ready[index], copy));
        }

        private static void Pack(WeightMatrix matrix, ref Span<byte> destination)
        {
            var bytes = matrix.RawBytes;
            var aligned = (int)AlignedBytes(matrix);
            bytes.CopyTo(destination);
            destination[bytes.Length..aligned].Clear();
            destination = destination[aligned..];
        }

        // Queue the dependency before tile submission or graph replay. Other
        // layers, attention and CPU work can proceed during the transfer.
        public void WaitFor(WeightMatrix gate, nint compute)
        {
            for (var i = 0; i < count; i++)
                if (gates[i] == gate)
                {
                    // Waiting on an unrecorded event would succeed immediately.
                    worker?.WaitFor(i);
                    Check(cuStreamWaitEvent(compute, ready[i], 0));
                    gates[i] = null;
                    return;
                }
        }

        public void StopWorker() => worker?.Dispose();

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
