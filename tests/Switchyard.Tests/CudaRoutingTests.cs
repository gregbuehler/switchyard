namespace Switchyard.Tests;

public class CudaRoutingTests
{
    [Fact]
    public void RequiresRoomForBothRouterAndExpertAddresses()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path);
            using var file = new Gguf(path);
            var config = file.Config;
            var plan = LayerPlan.Create(config.Depth);
            var cpu = new CpuOptions();
            CudaPlacementPreview Plan(CudaOptions o) => CudaPlacementPreview.Create(file, config, plan, cpu, o);
            var baseline = Plan(new(WeightLimit: 1 << 20));
            var cap = baseline.ExpertBytes + baseline.SharedBytes + DeviceRouter.Bytes(config);
            var gpu = new CudaOptions(WeightLimit: cap) { DeviceRouting = true };
            var all = Plan(gpu);
            Assert.Equal(cap, all.SharedBytes + all.ExpertBytes);
            Assert.Equal(baseline.Resident, all.Resident);
            Assert.Throws<ArgumentException>(() => Plan(gpu with { WeightLimit = cap - 1 }));
            Assert.Throws<ArgumentException>(() => Plan(gpu with { Placement = CudaPlacement.Rolling }));
            Assert.True(Options.Parse(["serve", "model", "--cuda-routing"]).Cuda!.DeviceRouting);
            Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "m", "--lookup", "--cuda-routing"]));
        }
        finally { File.Delete(path); }
    }

    [CudaTests.CudaFact]
    public void RoutingPreservesRankTiesAndReplaysWithFreshInputs()
    {
        var path = Path.GetTempFileName();
        try
        {
            foreach (var mixed in new string?[] { null, "gate", "up" })
            {
                MoeFixture.Write(path, active: 2, floatProjection: mixed);
                using var file = new Gguf(path);
                var cpu = new CpuOptions(threads: 1, quantize: true);
                using var reference = new TransformerModel(file, cpu: cpu, cuda: new CudaOptions());
                using var replay = new TransformerModel(file, cpu: cpu, cuda: new CudaOptions(Graphs: true));
                using var routing = new TransformerModel(file, cpu: cpu, cuda: new CudaOptions(Graphs: true) { DeviceRouting = true });
                var expected = new List<ExpertChoice>();
                var actual = new List<ExpertChoice>();
                reference.OnRoute = (_, _, route) => expected.AddRange(route.ToArray());
                routing.OnRoute = (_, _, route) => actual.AddRange(route.ToArray());
                foreach (var prompt in new[] { "A", "B", "C", "CBACBACABC" })
                {
                    var a = reference.CreateSession(prompt, 5);
                    var b = replay.CreateSession(prompt, 5);
                    var c = routing.CreateSession(prompt, 5);
                    a.Prefill(default);
                    b.Prefill(default);
                    c.Prefill(default);
                    while (a.FinishReason == null)
                    {
                        var token = a.Decode(default);
                        Assert.Equal(token, b.Decode(default));
                        Assert.Equal(token, c.Decode(default));
                        Assert.True(a.LastLogits.SequenceEqual(b.LastLogits));
                        for (var j = 0; j < a.LastLogits.Length; j++)
                            Assert.InRange(Math.Abs(a.LastLogits[j] - c.LastLogits[j]), 0, 1e-4f);
                    }
                }
                Assert.Equal(expected.Select(c => c.Id), actual.Select(c => c.Id));
                for (var j = 0; j < actual.Count; j++)
                    Assert.InRange(Math.Abs(expected[j].Weight - actual[j].Weight), 0, 1e-5f);
                Assert.True(routing.Cuda!.Stats is { DeviceRoutes: > 3, ExpertGraphReplays: > 0 });
                Assert.True(replay.Cuda!.Stats is { DeviceRoutes: 0, ExpertGraphReplays: > 0 });
                Assert.Equal(reference.Cuda!.Stats.UploadedBytes, replay.Cuda.Stats.UploadedBytes);
                Assert.Equal(reference.Cuda.Stats.DownloadedBytes, replay.Cuda.Stats.DownloadedBytes);
            }
        }
        finally { File.Delete(path); }
    }
}
