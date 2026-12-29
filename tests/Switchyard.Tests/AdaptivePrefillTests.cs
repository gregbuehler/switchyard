namespace Switchyard.Tests;

public class AdaptivePrefillTests
{
    [Fact]
    public void UsesTheExplicitStagingBudgetInEitherArgumentOrder()
    {
        Assert.False(Options.Parse(["bench", "m", "--cuda-prefill-mib", "32"]).Cuda!.AdaptivePrefill);
        foreach (var command in new[] { "bench", "plan", "run", "serve" })
        {
            var before = Options.Parse([command, "m", "--cuda-prefill-adaptive", "--cuda-prefill-mib", "32"]);
            var after = Options.Parse([command, "m", "--cuda-prefill-mib", "32", "--cuda-prefill-adaptive"]);
            Assert.True(after.Cuda!.AdaptivePrefill);
            Assert.Equal(before.Cuda, after.Cuda);
            Assert.Equal(32L << 20, after.Cuda.PrefillBytes);
            Assert.Throws<ArgumentException>(() => Options.Parse([command, "m", "--cuda-prefill-adaptive"]));
        }
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "m", "--lookup",
            "--cuda-prefill-mib", "32", "--cuda-prefill-adaptive"]));
    }

    [Fact]
    public void OverlapChargesTheExposedDmaTailAndSerialPacking()
    {
        var slowerBus = new PrefillCost(3, 1, 20, 30);
        Assert.Equal(120, slowerBus.Estimate(40, 12, 0));
        Assert.Equal(180, slowerBus.Estimate(40, 12, 3));
        Assert.Equal(122, slowerBus.Estimate(4, 12, 3));
        var slowerPack = new PrefillCost(3, 1, 30, 20);
        Assert.Equal(122, slowerPack.Estimate(4, 12, 3));
    }

    [Fact]
    public void SkipsUploadsWhenTransferOrExistingGpuWorkWouldDominate()
    {
        var plan = new AdaptivePrefill(4);
        int[] Choose(PrefillCost costs, int resident = 0, int attention = 0)
        {
            plan.Begin(costs, false, attention);
            plan.Consider(0, 64, false);
            plan.Consider(1, 32, false);
            plan.Consider(2, 15, false);
            plan.Consider(3, resident, true);
            Assert.Equal(2, plan.Eligible);
            return plan.Select(4).ToArray().Select(c => c.Id).ToArray();
        }
        Assert.Equal([0, 1], Choose(new(10, 1, 3, 2)));
        Assert.Equal([0], Choose(new(2, 1, 3, 2)));
        Assert.Empty(Choose(new(2, 1, 3, 200)));
        Assert.Empty(Choose(new(2, 1, 130, 2)));
        Assert.Empty(Choose(new(2, 1, 5, 2), resident: 160));
        Assert.Empty(Choose(new(2, 1, 5, 2), attention: 160));
        Assert.Empty(Choose(new(1, 2, 5, 2)));
    }

    [Fact]
    public void KeepsTheRightAddressWhenAMissOutranksAHit()
    {
        var plan = new AdaptivePrefill(5);
        var costs = new PrefillCost(12, 1, 15, 5);
        plan.Begin(costs, false, 0);
        plan.Consider(3, 20, false);
        plan.Consider(1, 20, false);
        plan.Consider(0, 17, false);
        var a = plan.Select(2);
        Assert.Equal([1, 3], a.ToArray().Select(c => c.Id));
        Assert.Equal(0, plan.Allocate(a[0].Id));
        Assert.Equal(1, plan.Allocate(a[1].Id));

        plan.Begin(costs, true, 0);
        plan.Consider(2, 64, false);
        plan.Consider(1, 12, false);
        plan.Consider(3, 4, false);
        var b = plan.Select(2);
        Assert.Equal([2, 1], b.ToArray().Select(c => c.Id));
        Assert.Equal(-1, b[0].Slot);
        Assert.Equal(0, b[1].Slot);
        Assert.Equal(1, plan.Allocate(b[0].Id));

        plan.Begin(costs, false, 0);
        plan.Consider(1, 12, false);
        plan.Consider(2, 64, false);
        var next = Assert.Single(plan.Select(2).ToArray());
        Assert.Equal(-1, next.Slot);
    }

    [Fact]
    public void ResetClearsTemporaryAddressesEvenWithoutFixedCandidates()
    {
        var plan = new PrefillPlan(3) { HasTemporarySlots = true };
        plan.Slots[2] = new(256, 512, 768);
        plan.Reset();
        Assert.False(plan.HasTemporarySlots);
        Assert.All(plan.Slots, slot => Assert.False(slot.Active));
    }

    [CudaTests.CudaFact]
    public void PairedWeightsSurviveOnlyOneLayerAndCalibrationDoesNotCountAsInference()
    {
        var path = Path.GetTempFileName();
        try
        {
            const int batch = 64;
            MoeFixture.Write(path, active: 3, layers: new([12, 14]), attention: true, context: 512);
            using var file = new Gguf(path);
            var cpu = new CpuOptions(threads: 1, quantize: true, batchSize: batch);
            var plan = LayerPlan.Create(2);
            var options = new CudaOptions(WeightLimit: 8L << 20, KvTokens: 256, Graphs: true);
            var full = CudaPlacementPreview.Create(file, file.Config, plan, cpu, options);
            var kv = CudaBackend.KvReservation(options, file.Config, plan, cpu);
            const long pool = 3L * 256 * 210 * 2;
            var limited = options with { WeightLimit = full.SharedBytes + kv + pool, PrefillBytes = pool, AdaptivePrefill = true };
            using var reference = new TransformerModel(file, cpu: cpu, cuda: options);
            using var candidate = new TransformerModel(file, cpu: cpu, cuda: limited);
            var gpu = candidate.Cuda!;
            Assert.Equal(2, candidate.PrefillCosts!.Count);
            Assert.True(gpu.Stats is
            {
                Launches: 0, UploadedBytes: 0, DownloadedBytes: 0, StreamedBytes: 0,
                DeviceAssignments: 0, HostAssignments: 0, AdaptivePrefill: true, PrefillCalibrationMs: > 0
            });
            var input = string.Concat(Enumerable.Repeat("ABCB", batch));
            using var cancel = new CancellationTokenSource();
            candidate.OnRoute = (layer, _, _) => { if (layer == 1) cancel.Cancel(); };
            Assert.Throws<OperationCanceledException>(() => candidate.CreateSession(input, 1).Prefill(cancel.Token));
            candidate.OnRoute = null;
            var expected = reference.CreateSession(input, 1);
            expected.Prefill(default);
            var first = expected.Decode(default);
            long? firstBytes = null;
            for (int i = 0; i < 2; i++)
            {
                var before = gpu.Stats;
                var actual = candidate.CreateSession(input, 2);
                actual.Prefill(default);
                Assert.Equal(first, actual.Decode(default));
                for (int j = 0; j < actual.LastLogits.Length; j++)
                    Assert.InRange(Math.Abs(expected.LastLogits[j] - actual.LastLogits[j]), 0, 0.001f);
                var stats = gpu.Stats;
                Assert.Equal(0, stats.Experts);
                Assert.Equal(limited.WeightLimit, stats.WeightBytes + stats.KvBytes + stats.PrefillBytes);
                var hits = stats.PrefillReused - before.PrefillReused;
                var uploads = stats.StreamedExperts - before.StreamedExperts;
                Assert.Equal(24, hits + uploads + stats.PrefillSkipped - before.PrefillSkipped);
                Assert.Equal((hits + uploads) * batch, stats.DeviceAssignments - before.DeviceAssignments);
                Assert.Equal(hits * batch, stats.PrefillReusedAssignments - before.PrefillReusedAssignments);
                firstBytes ??= stats.StreamedBytes - before.StreamedBytes;
                Assert.Equal(firstBytes, stats.StreamedBytes - before.StreamedBytes);
                actual.Decode(default);
                Assert.Equal(stats.StreamedBytes, gpu.StreamedBytes);
                Assert.Equal(stats.PrefillReused, gpu.Stats.PrefillReused);
            }
        }
        finally { File.Delete(path); }
    }
}
