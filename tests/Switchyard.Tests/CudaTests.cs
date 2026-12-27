namespace Switchyard.Tests;

public class CudaTests
{
    private sealed class CudaFactAttribute : FactAttribute
    {
        public CudaFactAttribute()
        {
            if (Environment.GetEnvironmentVariable("SWITCHYARD_TEST_CUDA") != "1")
                Skip = "Set SWITCHYARD_TEST_CUDA=1 on a CUDA host.";
        }
    }

    [CudaFact]
    public void MatricesMatchAcrossActivationTypes() => CudaProbe.CheckProjections();

    [CudaFact]
    public void PartialExpertPlacementPreservesOutput()
    {
        var path = Path.GetTempFileName();
        try { CudaProbe.CheckHybrid(path); }
        finally { File.Delete(path); }
    }

    [CudaFact]
    public void GroupedPrefillAndGraphReplayMatchReference()
    {
        var path = Path.GetTempFileName();
        try
        {
            foreach (var mixed in new string?[] { null, "gate", "up", "down" })
            {
                MoeFixture.Write(path, floatProjection: mixed);
                using var file = new Gguf(path);
                var options = new CpuOptions(threads: 1, quantize: true);
                using var cpu = new DenseModel(file, cpu: options);
                using var gpu = new DenseModel(file, cpu: options, cuda: new CudaOptions(Graphs: true));
                gpu.Cuda!.Profiling = true;
                foreach (var input in new[] { "ABACABCCCABAA", "CABCBA" })
                {
                    var expected = cpu.CreateSession(input, 5);
                    var actual = gpu.CreateSession(input, 5);
                    expected.Prefill(default);
                    var before = gpu.Cuda.Stats.Launches;
                    actual.Prefill(default);
                    // QKV, attention output, two expert projections, up
                    // to four rounding kernels and the rank reduction.
                    Assert.InRange(gpu.Cuda.Stats.Launches - before, 5L, 9L);
                    while (expected.FinishReason == null)
                    {
                        Assert.Equal(expected.Decode(default), actual.Decode(default));
                        for (int i = 0; i < actual.LastLogits.Length; i++)
                            Assert.InRange(Math.Abs(expected.LastLogits[i] - actual.LastLogits[i]), 0, 0.0001f);
                    }
                }
                Assert.True(gpu.Cuda.Stats is { GraphReplays: > 0, DeviceAssignments: > 0, HostAssignments: 0 });
            }
        }
        finally { File.Delete(path); }
    }

    [CudaFact]
    public void AdaptiveExchangeIsBetweenCompletedRequests()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, active: 1);
            using var file = new Gguf(path);
            using var model = new DenseModel(file, cuda: new CudaOptions(WeightLimit: 18 * 1024,
                Placement: CudaPlacement.Adaptive, Graphs: true));
            var gpu = model.Cuda!;
            var bytes = gpu.WeightBytes;
            Assert.Equal(1, gpu.Stats.Experts);
            var cancelled = model.CreateSession("BBBBB", 2);
            cancelled.Prefill(default);
            Assert.Throws<OperationCanceledException>(() => cancelled.Decode(new CancellationToken(true)));
            Assert.Equal(0L, gpu.Stats.ExpertReplacements);
            var first = model.CreateSession("CC", 1);
            first.Prefill(default);
            Assert.Equal(0L, gpu.Stats.ExpertReplacements);
            var expected = first.Decode(default);
            Assert.Equal(1L, gpu.Stats.ExpertReplacements);
            var assigned = gpu.Stats.DeviceAssignments;
            var next = model.CreateSession("CC", 1);
            next.Prefill(default);
            Assert.Equal(expected, next.Decode(default));
            Assert.Equal(assigned + 2, gpu.Stats.DeviceAssignments);
            Assert.Equal(bytes, gpu.WeightBytes);
            Assert.Equal(1L, gpu.Stats.ExpertReplacements);
        }
        finally { File.Delete(path); }
    }

    [CudaFact]
    public void RollingUsesOnlyRealDecodeStepsAndKeepsTheWeightCap()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, active: 1);
            using var file = new Gguf(path);
            using var model = new DenseModel(file, cuda: new CudaOptions(WeightLimit: 18 * 1024,
                Placement: CudaPlacement.Rolling, Graphs: true));
            var gpu = model.Cuda!;
            Assert.Equal(1, gpu.Stats.Experts);
            var bytes = gpu.WeightBytes;
            var input = new string('C', 30);
            var warm = model.CreateSession(input, 48);
            warm.LearnDuringDecode = false;
            warm.Prefill(default);
            var expected = new List<int>();
            while (warm.FinishReason == null)
                expected.Add(warm.Decode(default).Id);
            Assert.Equal(0L, gpu.Stats.ExpertReplacements);
            Assert.Equal(48, expected.Count);

            var session = model.CreateSession(input, 48);
            session.Prefill(default);
            Assert.Equal(0L, gpu.Stats.ExpertReplacements);
            var prior = gpu.Stats.DeviceAssignments;
            for (var i = 0; i < expected.Count; i++)
            {
                Assert.Equal(expected[i], session.Decode(default).Id);
                Assert.Equal(i < RollingRouting.Interval ? 0L : 1L, gpu.Stats.ExpertReplacements);
                Assert.Equal(bytes, gpu.WeightBytes);
            }
            Assert.True(gpu.Stats.DeviceAssignments > prior);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void CudaIsLocalAndExplicit()
    {
        Assert.Null(Options.Parse(["run", "file"]).Cuda);
        var options = Options.Parse(["serve", "file", "--cuda-mib", "512", "--cuda-device", "2", "--cuda"]);
        Assert.Equal(new CudaOptions(2, 512L << 20), options.Cuda);
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--cuda-mib", "0"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--cuda-device", "-1"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--cuda", "--metal-output"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--cuda", "--draft-model", "other"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--cuda", "--remote", "local"]));
    }
}
