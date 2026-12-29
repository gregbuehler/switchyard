namespace Switchyard.Tests;

public sealed class ExpertScheduleTests : IDisposable
{
    private readonly string path = Path.GetTempFileName();

    public void Dispose() => File.Delete(path);

    [Theory]
    [InlineData(1, 7, true, "gate", false)]
    [InlineData(2, 13, true, "up", false)]
    [InlineData(3, 64, true, "down", false)]
    [InlineData(2, 32, false, null, false)]
    [InlineData(2, 17, true, "gate", true)]
    public void ParallelExpertTilesMatchSinglePositionExecution(
        int active, int batch, bool quantize, string? fp32, bool scalar)
    {
        const int width = 128;
        MoeFixture.Write(path, active: active, width: width, expertWidth: width, floatProjection: fp32);
        using var file = new Gguf(path);
        var kernel = scalar ? CpuKernel.Scalar : CpuKernel.Auto;
        using var reference = new TransformerModel(file,
            cpu: new CpuOptions(kernel, threads: 1, quantize: quantize, batchSize: 1));
        using var parallel = new TransformerModel(file,
            cpu: new CpuOptions(kernel, Math.Min(4, Environment.ProcessorCount), quantize: quantize, batchSize: batch));
        // Cover singleton routing, SIMD quartets and tails, changes in group
        // size between adjacent blocks, and transition to single-token decode.
        var mixed = string.Concat(Enumerable.Repeat("ACABB", batch / 5 + 1))[..batch];
        var prefix = new string('A', batch) + mixed;
        foreach (var tail in new[] { "", "A", "CB", "BABC" })
        {
            var serial = reference.CreateSession(prefix + tail, 4);
            var tiled = parallel.CreateSession(prefix + tail, 4);
            serial.Prefill(default);
            tiled.Prefill(default);
            while (serial.FinishReason == null)
            {
                Assert.Equal(serial.Decode(default), tiled.Decode(default));
                Assert.True(serial.LastLogits.SequenceEqual(tiled.LastLogits));
            }
        }
    }

    [Fact]
    public void SingleTokenRowJobsMatchSerialAcrossExpertCounts()
    {
        foreach (var active in new[] { 1, 2, 3 })
        {
            MoeFixture.Write(path, active: active, attention: true, layers: new([14, 12]));
            using var file = new Gguf(path);
            using var serial = new TransformerModel(file, cpu: new CpuOptions(threads: 1, quantize: true, batchSize: 1));
            using var parallel = new TransformerModel(file,
                cpu: new CpuOptions(threads: Math.Min(2, Environment.ProcessorCount), quantize: true, batchSize: 1));
            var expected = serial.CreateSession("ABCACBBCA", 5);
            var actual = parallel.CreateSession("ABCACBBCA", 5);
            expected.Prefill(default);
            actual.Prefill(default);
            while (expected.FinishReason == null)
            {
                Assert.Equal(expected.Decode(default), actual.Decode(default));
                Assert.True(expected.LastLogits.SequenceEqual(actual.LastLogits));
            }
        }
    }

    [Fact]
    public void CancellationAfterRoutingStopsBeforeReductionAndModelRemainsUsable()
    {
        MoeFixture.Write(path, width: 128, expertWidth: 128);
        using var file = new Gguf(path);
        using var model = new TransformerModel(file);
        using var stop = new CancellationTokenSource();
        var prompt = new string('B', 32);
        var canceled = model.CreateSession(prompt, 1);
        model.OnRoute = (_, _, _) => stop.Cancel();
        var error = Assert.Throws<OperationCanceledException>(() => canceled.Prefill(stop.Token));
        Assert.Equal(stop.Token, error.CancellationToken);

        model.OnRoute = null;
        var next = model.CreateSession(prompt, 1);
        next.Prefill(default);
        next.Decode(default);
        Assert.True(next.LastLogits['E'] > next.LastLogits['D']);
    }
}
