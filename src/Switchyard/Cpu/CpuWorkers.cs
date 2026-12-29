using System.Runtime.ExceptionServices;

namespace Switchyard;

// One team per loaded model. The caller computes partition zero. Publishing
// a new generation releases the workers. The last decrement signals completion.
internal sealed class CpuWorkers(int count) : IDisposable
{
    private readonly object dispatch = new();
    private readonly object signal = new();
    private readonly List<Thread> workers = [];
    private Action<int>? work;
    private ExceptionDispatchInfo? failure;
    private int generation;
    private int remaining;
    private bool stopped;

    public int Count { get; } = count > 0 ? count : throw new ArgumentOutOfRangeException(nameof(count));

    public void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(Volatile.Read(ref stopped), this);

    // Optional caller-only work can run while the other partitions start.
    // Join the team even if that work fails before partition zero begins.
    public void Run(Action<int> action, Action? beforeCaller = null)
    {
        lock (dispatch)
        {
            ThrowIfDisposed();
            while (workers.Count < Count - 1)
            {
                var index = workers.Count + 1;
                var worker = new Thread(() => Worker(index)) { IsBackground = true, Name = $"Switchyard CPU {index}" };
                worker.Start();
                workers.Add(worker);
            }

            remaining = workers.Count;
            failure = null;
            work = action;
            Wake();
            try
            {
                beforeCaller?.Invoke();
                action(0);
            }
            finally
            {
                var wait = new SpinWait();
                while (Volatile.Read(ref remaining) != 0)
                    wait.SpinOnce(-1);
                work = null;
            }
            failure?.Throw();
        }
    }

    private void Wake()
    {
        lock (signal)
        {
            Volatile.Write(ref generation, unchecked(generation + 1));
            Monitor.PulseAll(signal);
        }
    }

    private void Worker(int index)
    {
        var seen = 0;
        while (true)
        {
            // Most projections are only a few microseconds apart. Park the
            // worker during idle time, prompt entry and network backpressure.
            for (var i = 0; i < 1024 && Volatile.Read(ref generation) == seen; i++)
                Thread.SpinWait(4);
            if (Volatile.Read(ref generation) == seen)
            {
                lock (signal)
                {
                    while (generation == seen)
                        Monitor.Wait(signal);
                }
            }
            seen = Volatile.Read(ref generation);
            if (stopped)
                return;
            try
            {
                work!(index);
            }
            catch (Exception error)
            {
                Interlocked.CompareExchange(ref failure, ExceptionDispatchInfo.Capture(error), null);
            }
            finally
            {
                Interlocked.Decrement(ref remaining);
            }
        }
    }

    public void Dispose()
    {
        lock (dispatch)
        {
            if (stopped)
                return;
            Volatile.Write(ref stopped, true);
            Wake();
            foreach (var worker in workers)
                worker.Join();
        }
    }
}
