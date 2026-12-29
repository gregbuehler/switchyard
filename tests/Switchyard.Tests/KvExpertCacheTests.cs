namespace Switchyard.Tests;

public class KvExpertCacheTests
{
    [Fact]
    public void ReclaimsOnlyWholeSlotsBeforeTheFirstOverlappingPosition()
    {
        var cache = new KvExpertCache(3, 768, 4096, 32);
        Assert.Throws<ArgumentOutOfRangeException>(() => cache.Trim(33));
        Assert.Equal(0, cache.Trim(0));
        Assert.Equal(3, cache.Free);
        cache.Add(2, new(3328, 3584, 3840));
        cache.Add(0, new(2560, 2816, 3072));
        cache.Add(1, new(1792, 2048, 2304));
        Assert.Equal(0, cache.Trim(14));
        Assert.Equal(0, cache.Free);
        Assert.Throws<InvalidOperationException>(() => cache.Add(1, new(1, 2, 3)));
        Assert.Equal(768, cache.Trim(15));
        Assert.True(cache[2].Active);
        Assert.True(cache[0].Active);
        Assert.False(cache[1].Active);
        Assert.Equal(1536, cache.Trim(32));
        Assert.Equal(0, cache.Trim(0));
        Assert.Equal(0, cache.Count);
        Assert.False(cache[2].Active);
    }

    [Fact]
    public void RequiresKvAndUsesNoSeparateExpertReservation()
    {
        Assert.False(new CudaOptions().KvExperts);
        Assert.True(Options.Parse(["bench", "m", "--cuda-kv-experts", "--cuda-kv", "4096"]).Cuda!.KvExperts);
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "m", "--cuda-kv-experts"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "m", "--cuda-kv-experts", "--cuda-kv", "4096", "--batch-size", "8"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "m", "--cuda-kv-experts", "--cuda-kv", "4096", "--cuda-prefill-mib", "16"]));
    }

    [CudaTests.CudaFact]
    public void BorrowsReusesAndReturnsSpaceAcrossPairedBatchesAndNewPrompts()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, active: 1, attention: true, context: 512);
            using var file = new Gguf(path);
            foreach (var precision in new[] { KvPrecision.Float16, KvPrecision.Float32 })
            {
                var cpu = new CpuOptions(threads: 1, batchSize: 32, quantize: true, kvPrecision: precision);
                var plan = LayerPlan.Create(1);
                var options = new CudaOptions(WeightLimit: 1 << 20, KvTokens: 256, Graphs: true);
                var full = CudaPlacementPreview.Create(file, file.Config, plan, cpu, options);
                var kv = CudaBackend.KvReservation(options, file.Config, plan, cpu);
                var limited = options with { WeightLimit = full.SharedBytes + kv, KvExperts = true };
                Assert.Empty(CudaPlacementPreview.Create(file, file.Config, plan, cpu, limited).Resident);
                using var reference = new TransformerModel(file, cpu: cpu, cuda: options);
                using var candidate = new TransformerModel(file, cpu: cpu, cuda: limited);
                var gpu = candidate.Cuda!;
                foreach (var (letter, n) in new[] { ('C', 64), ('B', 256), ('A', 96) })
                {
                    var input = new string(letter, n);
                    var expected = reference.CreateSession(input, 2);
                    var actual = candidate.CreateSession(input, 2);
                    expected.Prefill(default);
                    actual.Prefill(default);
                    Assert.Equal(expected.Decode(default), actual.Decode(default));
                    Assert.True(expected.LastLogits.SequenceEqual(actual.LastLogits));
                    Assert.Equal(expected.Decode(default), actual.Decode(default));
                    var stats = gpu.Stats;
                    Assert.Equal(0, stats.PrefillBytes);
                    Assert.Equal(limited.WeightLimit, stats.WeightBytes + stats.KvBytes);
                    Assert.Equal(n == 256 ? 0 : full.ExpertBytes / 3, stats.KvExpertBytes);
                    Assert.True(stats.PrefillReused > 0);
                }
                Assert.Equal(3, gpu.Stats.StreamedExperts);
                Assert.Equal(0, gpu.Stats.Experts);

                // A shorter conversation can borrow the tail of this branch.
                // Resuming the longer branch must restore KV over those slots
                // before graph replay consumes its final device position.
                var prompt = string.Concat(Enumerable.Repeat("ABC", 85));
                var original = reference.CreateSession(prompt, 2);
                var resumed = candidate.CreateSession(prompt, 2);
                original.Prefill(default);
                resumed.Prefill(default);
                Assert.Equal(original.Decode(default), resumed.Decode(default));
                Assert.Equal(0, gpu.Stats.KvExpertBytes);
                candidate.CreateSession(new string('C', 64), 1).Prefill(default);
                Assert.True(gpu.Stats.KvExpertBytes > 0);
                Assert.Equal(original.Decode(default), resumed.Decode(default));
                Assert.True(original.LastLogits.SequenceEqual(resumed.LastLogits));
                Assert.Equal(0, gpu.Stats.KvExpertBytes);
            }
        }
        finally { File.Delete(path); }
    }
}
