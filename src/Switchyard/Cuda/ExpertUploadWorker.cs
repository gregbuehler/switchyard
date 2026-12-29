using System.Runtime.ExceptionServices;

namespace Switchyard;

// One producer under CudaBackend.Enter publishes consecutive slots in a
// bounded staging buffer. A slot is submitted when its CUDA event has been
// recorded. The event, not this worker, tracks completion of the actual DMA.
internal sealed class ExpertUploadWorker : IDisposable
{
    private readonly object sync = new();
    private readonly Thread thread;
    private readonly Action<int> submit;
    private int queued, submitted;
    private bool stopping;
    private ExceptionDispatchInfo? failure;

    public ExpertUploadWorker(Action<int> submit)
    {
        this.submit = submit;
        thread = new Thread(Run) { IsBackground = true, Name = "Switchyard expert uploads" };
        thread.UnsafeStart();
    }

    public void Enqueue()
    {
        lock (sync)
        {
            ObjectDisposedException.ThrowIf(stopping, this);
            failure?.Throw();
            queued++;
            Monitor.Pulse(sync);
        }
    }

    public void WaitFor(int index)
    {
        if (Volatile.Read(ref submitted) > index)
            return;
        lock (sync)
        {
            if (index >= queued)
                throw new InvalidOperationException("No upload queued for this expert.");
            while (submitted <= index)
            {
                failure?.Throw();
                Monitor.Wait(sync);
            }
        }
    }

    public void Reset()
    {
        lock (sync)
        {
            if (queued != submitted)
                throw new InvalidOperationException("Expert uploads are still pending.");
            queued = submitted = 0;
        }
    }

    private void Run()
    {
        try
        {
            while (true)
            {
                int index;
                lock (sync)
                {
                    while (submitted == queued && !stopping)
                        Monitor.Wait(sync);
                    if (submitted == queued)
                        return;
                    index = submitted;
                }

                submit(index);
                lock (sync)
                {
                    Volatile.Write(ref submitted, index + 1);
                    Monitor.PulseAll(sync);
                }
            }
        }
        catch (Exception error)
        {
            lock (sync)
            {
                failure = ExceptionDispatchInfo.Capture(error);
                Monitor.PulseAll(sync);
            }
        }
    }

    public void Dispose()
    {
        lock (sync)
        {
            stopping = true;
            Monitor.PulseAll(sync);
        }
        thread.Join();
    }
}
