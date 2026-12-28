namespace Switchyard.Tests;

public class TiledAttentionTests
{
    private const int Block = TransformerModel.AttentionBlock;

    [Fact]
    public void TiledAttentionRequiresExplicitLocalHostSelection()
    {
        foreach (var command in new[] { "plan", "serve", "run", "bench" })
        {
            Assert.False(Options.Parse([command, "model"]).Cpu.TiledAttention);
            var cpu = Options.Parse([command, "model", "--tiled-attention", "--kv-cache", "q8"]).Cpu;
            Assert.True(cpu.TiledAttention);
            Assert.Contains("tiled attention", cpu.ToString());
            Assert.Throws<ArgumentException>(() => Options.Parse([command, "model", "--tiled-attention", "--tuned"]));
            Assert.Throws<ArgumentException>(() =>
                Options.Parse([command, "model", "--cuda-kv", "32", "--tiled-attention"]));
        }
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "model", "--remote", "host", "--tiled-attention"]));
        Assert.Equal(Block, TransformerModel.ScoreCapacity(int.MaxValue, true));
        Assert.Equal(13, TransformerModel.ScoreCapacity(13, true));
        Assert.Equal(32768, TransformerModel.ScoreCapacity(32768, false));
    }

    [Theory]
    [InlineData(7, 1)]
    [InlineData(16, 1)]
    [InlineData(16, 2)]
    [InlineData(128, 2)]
    public void PartialAndCompleteBlocksMatchFullAttention(int width, int heads)
    {
        var random = new Random(772);
        float[] Input(int size) => Enumerable.Range(0, size).Select(_ => random.NextSingle() * 2 - 1).ToArray();
        var query = Input(width * heads);
        var key = Input(width);
        var value = Input(width);
        var output = new float[query.Length];
        var expected = new float[query.Length];
        var scores = new float[heads * Block];
        var history = new float[4 * width];
        foreach (var precision in Enum.GetValues<KvPrecision>())
        {
            var cache = new KvCache(Block * 3 + 5, width * 2, precision, heads: 2);
            for (var t = 0; t < Block * 3 + 5; t++)
                cache.Commit(t, Input(width * 2), Input(width * 2));
            var pages = new KvHistory(cache);
            foreach (var count in new[] { 1, 3, Block - 1, Block, Block + 1, Block + 3, Block + 4,
                         Block + 5, 2 * Block, 2 * Block + 1, 3 * Block + 5 })
            {
                TransformerModel.AttendGroup(pages, 1, count - 1, query, key, value, expected,
                    new float[heads * count], history, attentionScale: 0.75f);
                TransformerModel.AttendGroup(pages, 1, count - 1, query, key, value, output,
                    scores, history, attentionScale: 0.75f, tiled: true);
                if (count <= Block)
                    Assert.Equal(expected, output);
                for (var i = 0; i < output.Length; i++)
                    Assert.InRange(MathF.Abs(output[i] - expected[i]), 0, 0.00001f);
            }
        }
    }

    [Fact]
    public void IndependentRunningMaximaCanChangeByThousands()
    {
        const int width = 16;
        var cache = new KvCache(Block * 2 + 1, width, KvPrecision.Float32);
        var query = new float[2 * width];
        query[0] = 1;
        query[width] = -1;
        var key = new float[width];
        var value = new float[width];
        for (var i = 0; i < Block * 2; i++)
        {
            key[0] = i < Block ? -10000 : 0;
            value[0] = i < Block ? -7 : 11;
            cache.Commit(i, key, value);
        }
        key[0] = 10000;
        value[0] = 3;
        var output = new float[query.Length];
        TransformerModel.AttendGroup(new KvHistory(cache), 0, Block * 2, query, key, value, output,
            new float[2 * Block], new float[4 * width], attentionScale: 1, tiled: true);
        Assert.Equal(3, output[0]);
        Assert.Equal(-7, output[width]);
    }

    [Fact]
    public void TiledQ8BatchAndPrefixReplayMatchColdSerialLogits()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, attention: true, generated: ["ok"]);
            using var file = new Gguf(path);
            using var serial = new TransformerModel(file, cpu: new CpuOptions(threads: 1, batchSize: 1,
                kvPrecision: KvPrecision.Q8, tiledAttention: true));
            using var batched = new TransformerModel(file, cpu: new CpuOptions(batchSize: 13,
                kvPrecision: KvPrecision.Q8, tiledAttention: true));
            var prefix = new string('A', Block + 3);
            var cache = batched.CreatePromptCache(Block * 3);
            batched.CreateSession(prefix, 1).Prefill(default, cache);
            var prompt = prefix + new string('B', Block + 2);
            var expected = serial.CreateSession(prompt, 3);
            var actual = batched.CreateSession(prompt, 3);
            expected.Prefill(default);
            actual.Prefill(default, cache);
            Assert.True(actual.CachedTokens > Block);
            while (expected.FinishReason == null)
            {
                Assert.Equal(expected.Decode(default), actual.Decode(default));
                Assert.True(expected.LastLogits.SequenceEqual(actual.LastLogits));
            }
        }
        finally { File.Delete(path); }
    }
}
