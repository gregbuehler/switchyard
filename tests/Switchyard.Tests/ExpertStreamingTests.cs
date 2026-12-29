namespace Switchyard.Tests;

public class ExpertStreamingTests
{
    [Fact]
    public void SelectsOnlyWholeHotExpertsWithStableTies()
    {
        var plan = new PrefillPlan(6);
        plan.Consider(0, 15);
        plan.Consider(5, 17);
        plan.Consider(1, 16);
        plan.Consider(3, 17);
        plan.Consider(2, 42);
        Assert.Empty(plan.Select(255, 256).ToArray());
        Assert.Equal([2, 3], plan.Select(767, 256).ToArray().Select(c => c.Id));
        Assert.Equal(4, plan.Select(long.MaxValue, 256).Length);
        plan.Slots[2] = new(1, 2, 3);
        plan.Reset();
        Assert.False(plan.Slots[2].Active);
        Assert.Empty(plan.Select(1024, 256).ToArray());
    }

    [Fact]
    public void PreviewCountsTemporarySlotsAndKvBeforePermanentWeights()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, active: 3, layers: new([14, 14]));
            using var file = new Gguf(path);
            var cpu = new CpuOptions(batchSize: 512);
            var plan = LayerPlan.Create(2);
            var options = new CudaOptions(WeightLimit: 8L << 20, KvTokens: 128);
            CudaPlacementPreview Preview(CudaOptions cuda) => CudaPlacementPreview.Create(file, file.Config, plan, cpu, cuda);
            var full = Preview(options);
            Assert.Equal(6, full.Resident.Length);
            var kv = CudaBackend.KvReservation(options, file.Config, plan, cpu);
            var slot = full.ExpertBytes / 6;
            var cap = full.SharedBytes + kv + 3 * slot;
            var limited = options with { WeightLimit = cap, PrefillBytes = slot };
            var preview = Preview(limited);
            Assert.Equal(2, preview.Resident.Length);
            Assert.Equal(cap, kv + slot + preview.SharedBytes + preview.ExpertBytes);
            Assert.Single(Preview(limited with { WeightLimit = cap - 1 }).Resident);
            Assert.Throws<ArgumentException>(() => Preview(limited with { PrefillBytes = slot - 1 }));
            Assert.Throws<ArgumentException>(() => Preview(limited with { WeightLimit = kv + slot }));
            Assert.Throws<ArgumentException>(() => CudaBackend.PrefillReservation(limited, file.Config, new CpuOptions(batchSize: 15), kv));
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void StreamingIsOptInAndRequiresRoomForWeights()
    {
        var parsed = Options.Parse(["bench", "model", "prompt", "--batch-size", "512", "--cuda-mib", "2048", "--cuda-prefill-mib", "32"]);
        Assert.Equal(512, parsed.Cpu.BatchSize);
        Assert.Equal(32L << 20, parsed.Cuda!.PrefillBytes);
        Assert.Equal(0, new CudaOptions().PrefillBytes);
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "model", "prompt", "--cuda-prefill-mib", "0"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "model", "prompt", "--cuda-prefill-mib", "1", "--batch-size", "8"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "model", "prompt", "--cuda-prefill-mib", "32", "--cuda-mib", "32"]));
    }

    [CudaTests.CudaFact]
    public void HighReuseMixedExpertMatchesPermanentCopyAndDecodeStaysOnHost()
    {
        var path = Path.GetTempFileName();
        try
        {
            // Mixed F32 up and Q8 gate, with padding in each temporary slot.
            MoeFixture.Write(path, active: 1, floatProjection: "up", context: 1024);
            using var file = new Gguf(path);
            var cpu = new CpuOptions(quantize: true, batchSize: 512);
            var full = CudaPlacementPreview.Create(file, file.Config, LayerPlan.Create(1), cpu,
                new CudaOptions(WeightLimit: 1 << 20));
            var slot = full.ExpertBytes / 3;
            var cuda = new CudaOptions(WeightLimit: full.SharedBytes + slot, Graphs: true);
            var trace = new RoutingTrace(1, "fixture", [0], 3, 1, [[12, 200, 300]]);
            using var direct = new TransformerModel(file, cpu: cpu,
                cuda: cuda with { Placement = CudaPlacement.Frequency, Calibration = trace });
            using var streamed = new TransformerModel(file, cpu: cpu, cuda: cuda with { PrefillBytes = slot });
            var input = new string('A', 12) + new string('B', 200) + new string('C', 300);
            var expected = direct.CreateSession(input, 1);
            var actual = streamed.CreateSession(input, 3);
            expected.Prefill(default);
            actual.Prefill(default);
            Assert.Equal(expected.Decode(default), actual.Decode(default));
            Assert.True(expected.LastLogits.SequenceEqual(actual.LastLogits));
            var gpu = streamed.Cuda!;
            var stats = gpu.Stats;
            Assert.Equal(0, stats.Experts);
            Assert.Equal(1, stats.StreamedExperts);
            Assert.Equal(300, stats.StreamedAssignments);
            Assert.Equal(300, stats.DeviceAssignments);
            Assert.Equal(212, stats.HostAssignments);
            Assert.Equal(slot, stats.StreamedBytes);
            Assert.Equal(cuda.WeightLimit, stats.WeightBytes + stats.PrefillBytes);
            while (actual.FinishReason == null)
                actual.Decode(default);
            Assert.Equal(stats.DeviceAssignments, gpu.Stats.DeviceAssignments);
            Assert.Equal(stats.HostAssignments + 2, gpu.Stats.HostAssignments);
            streamed.CreateSession(new string('C', 15), 1).Prefill(default);
            Assert.Equal(stats.StreamedBytes, gpu.StreamedBytes);
            Assert.Equal(stats.HostAssignments + 17, gpu.Stats.HostAssignments);
        }
        finally { File.Delete(path); }
    }

    [CudaTests.CudaFact]
    public void PairedPrefillReusesSlotsAcrossLayersAfterCancellation()
    {
        const int batch = 32;
        var path = Path.GetTempFileName();
        try
        {
            foreach (var allTemporary in new[] { false, true })
            {
                // All IDs have equal reuse. In the mixed case permanent ID 0
                // and streamed ID 1 leave ID 2 for the host in both layers.
                MoeFixture.Write(path, active: 3, layers: new(allTemporary ? [12, 14] : [14, 14]), attention: true);
                using var file = new Gguf(path);
                var cpu = new CpuOptions(threads: 1, quantize: true, batchSize: batch);
                var plan = LayerPlan.Create(2);
                var options = new CudaOptions(WeightLimit: 8L << 20, KvTokens: 128, Graphs: true);
                var full = CudaPlacementPreview.Create(file, file.Config, plan, cpu, options);
                var kv = CudaBackend.KvReservation(options, file.Config, plan, cpu);
                const long slot = 3 * 256 * 210; // Three Q6_K matrices of 256 rows each.
                var permanent = full.SharedBytes + kv + (allTemporary ? 0 : 2 * slot);
                var pool = allTemporary ? 3 * slot : slot;
                var direct = allTemporary ? options : options with { WeightLimit = permanent + 2 * slot };
                using var reference = new TransformerModel(file, cpu: cpu, cuda: direct);
                using var candidate = new TransformerModel(file, cpu: cpu,
                    cuda: options with { WeightLimit = permanent + pool, PrefillBytes = pool });
                var input = string.Concat(Enumerable.Repeat("ABCB", batch / 2));
                var gpu = candidate.Cuda!;
                using var cancel = new CancellationTokenSource();
                candidate.OnRoute = (layer, _, _) => { if (layer == 1) cancel.Cancel(); };
                var aborted = candidate.CreateSession(input, 1);
                Assert.Throws<OperationCanceledException>(() => aborted.Prefill(cancel.Token));
                candidate.OnRoute = null;
                var before = gpu.Stats;
                Assert.True(before.StreamedExperts > 0);
                var expected = reference.CreateSession(input, 1);
                var actual = candidate.CreateSession(input, 1);
                expected.Prefill(default);
                actual.Prefill(default);
                Assert.Equal(expected.Decode(default), actual.Decode(default));
                Assert.True(expected.LastLogits.SequenceEqual(actual.LastLogits));
                var stats = gpu.Stats;
                Assert.Equal(allTemporary ? 0 : 2, stats.Experts);
                Assert.Equal(permanent + pool, stats.WeightBytes + stats.KvBytes + stats.PrefillBytes);
                Assert.Equal(allTemporary ? 12 : 4, stats.StreamedExperts - before.StreamedExperts);
                Assert.Equal(allTemporary ? 2 * full.ExpertBytes : 4 * slot, stats.StreamedBytes - before.StreamedBytes);
                Assert.Equal(allTemporary ? 12 * batch : 4 * batch, stats.StreamedAssignments - before.StreamedAssignments);
                Assert.Equal(reference.Cuda!.Stats.DeviceAssignments, stats.DeviceAssignments - before.DeviceAssignments);
                Assert.Equal(reference.Cuda.Stats.HostAssignments, stats.HostAssignments - before.HostAssignments);
            }
        }
        finally { File.Delete(path); }
    }
}
