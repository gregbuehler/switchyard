namespace Switchyard.Tests;

public sealed class ExpertUploadWorkerTests
{
    [Fact]
    public void FirstExpertCanRunBeforeTheRestOfTheBatch()
    {
        using var started = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var slots = new List<int>();
        using var worker = new ExpertUploadWorker(index =>
        {
            slots.Add(index);
            if (index == 1)
            {
                started.Set();
                if (!release.Wait(TimeSpan.FromSeconds(10)))
                    throw new TimeoutException();
            }
        });
        try
        {
            worker.Enqueue();
            worker.Enqueue();
            Assert.True(started.Wait(TimeSpan.FromSeconds(5)));
            worker.WaitFor(0);
            Assert.Throws<InvalidOperationException>(worker.Reset);
        }
        finally { release.Set(); }
        worker.WaitFor(1);
        worker.Reset();
        worker.Enqueue();
        worker.WaitFor(0);
        Assert.Equal([0, 1, 0], slots);
    }

    [Fact]
    public void FailedSubmissionWakesConsumersAndPreventsFurtherUploads()
    {
        using var worker = new ExpertUploadWorker(_ => throw new InvalidDataException("injected"));
        worker.Enqueue();
        Assert.Throws<InvalidDataException>(() => worker.WaitFor(0));
        Assert.Throws<InvalidDataException>(worker.Enqueue);
    }

    [Fact]
    public void ShutdownDrainsAllSubmittedJobs()
    {
        var slots = new List<int>();
        var worker = new ExpertUploadWorker(slots.Add);
        for (var i = 0; i < RollingRouting.MaxSwaps; i++)
            worker.Enqueue();
        worker.Dispose();
        Assert.Equal(Enumerable.Range(0, RollingRouting.MaxSwaps), slots);
        Assert.Throws<ObjectDisposedException>(worker.Enqueue);
    }
}
