namespace Switchyard.Tests;

public class CudaAttentionGraphTests
{
    [Fact]
    public void ReplayGridsCoverTheLiveTilesAndRespectTheCudaLimit()
    {
        foreach (var flash in new[] { false, true })
            foreach (var (count, expected) in new[] { (0, 0), (5, 8), (8, 8), (9, 16), (32769, 65535), (65535, 65535) })
            {
                var grid = new CudaBackend.AttentionGrid(count, flash);
                Assert.Equal(new CudaBackend.AttentionGrid(expected, flash), grid.ForReplay());
            }
    }

    [CudaTests.CudaFact]
    public void ReplaysUseFreshPositionsAfterBranchChangesAndTileBoundaries()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, width: 128, expertWidth: 128, attention: true, active: 3, context: 1152);
            using var file = new Gguf(path);
            foreach (var precision in new[] { KvPrecision.Float32, KvPrecision.Float16 })
                foreach (var flash in new[] { false, true })
                {
                    var cpu = new CpuOptions(threads: 1, batchSize: 32, quantize: true, kvPrecision: precision);
                    var options = new CudaOptions(KvTokens: 1030) { FlashDecode = flash };
                    using var baseline = new TransformerModel(file, cpu: cpu, cuda: options);
                    using var candidate = new TransformerModel(file, cpu: cpu, cuda: options with { Graphs = true });
                    // Switch from ordinary to split decode, grow a partially
                    // full grid, cross a grid boundary and leave the KV window.
                    foreach (var length in new[] { 508, 637, 1021, 511 })
                    {
                        var prompt = string.Concat(Enumerable.Repeat("ABC", length / 3 + 1))[..length];
                        var a = baseline.CreateSession(prompt, 14);
                        var b = candidate.CreateSession(prompt, 14);
                        a.Prefill(default);
                        b.Prefill(default);
                        var before = candidate.Cuda!.Stats.AttentionGraphReplays;
                        for (var i = 0; i < 14; i++)
                        {
                            Assert.Equal(a.Decode(default), b.Decode(default));
                            Assert.True(a.LastLogits.SequenceEqual(b.LastLogits));
                        }
                        var stats = candidate.Cuda.Stats;
                        Assert.True(stats.AttentionGraphReplays > before);
                        Assert.Equal(baseline.Cuda!.Stats.AttentionTokens, stats.AttentionTokens);
                        Assert.Equal(baseline.Cuda.Stats.FlashTokens, stats.FlashTokens);
                        Assert.Equal(baseline.Cuda.Stats.DownloadedBytes, stats.DownloadedBytes);
                    }
                    Assert.Equal(0, baseline.Cuda!.Stats.AttentionGraphReplays);
                    Assert.Equal(flash, candidate.Cuda!.Stats.FlashTokens > 0);
                }
        }
        finally { File.Delete(path); }
    }
}
