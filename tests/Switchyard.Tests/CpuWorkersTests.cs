namespace Switchyard.Tests;

public class CpuWorkersTests
{
    [Fact]
    public async Task SharedTeamPublishesEveryPartitionExactlyOnce()
    {
        using var workers = new CpuWorkers(3);
        var first = new int[3];
        var second = new int[3];
        await Task.WhenAll(Task.Run(() => Exercise(first)), Task.Run(() => Exercise(second)));
        Assert.All(first, count => Assert.Equal(200, count));
        Assert.All(second, count => Assert.Equal(200, count));

        void Exercise(int[] counts)
        {
            for (var i = 0; i < 200; i++)
                workers.Run(index => counts[index]++);
        }
    }

    [Fact]
    public async Task FaultsJoinTheTeamAndAllowReuseAfterIdle()
    {
        using var workers = new CpuWorkers(3);
        var completed = 0;
        foreach (var faulty in new[] { 0, 2 })
        {
            completed = 0;
            Assert.Throws<InvalidDataException>(() => workers.Run(i =>
            {
                if (i == faulty)
                    throw new InvalidDataException();
                Interlocked.Increment(ref completed);
            }));
            Assert.Equal(2, completed);
        }
        await Task.Delay(30);
        workers.Run(_ => Interlocked.Increment(ref completed));
        Assert.Equal(5, completed);
        workers.Dispose();
        Assert.Throws<ObjectDisposedException>(() => workers.Run(_ => { }));
    }

    [Fact]
    public void CallerSubmissionRunsOnceAndJoinsWorkersOnFailure()
    {
        using var team = new CpuWorkers(3);
        var caller = Environment.CurrentManagedThreadId;
        var completed = 0;
        var submissions = 0;
        Assert.Throws<InvalidDataException>(() => team.Run(
            _ => Interlocked.Increment(ref completed),
            () =>
            {
                Assert.Equal(caller, Environment.CurrentManagedThreadId);
                submissions++;
                throw new InvalidDataException();
            }));
        Assert.Equal(1, submissions);
        Assert.Equal(2, completed);
        team.Run(_ => Interlocked.Increment(ref completed), () => submissions++);
        Assert.Equal(2, submissions);
        Assert.Equal(5, completed);
    }

    [Fact]
    public void DisposedModelRejectsNewSessions()
    {
        var model = TestModel.Load();
        model.Dispose();
        Assert.Throws<ObjectDisposedException>(() => model.CreateSession("A"));
    }
}
