namespace Switchyard.Tests;

public sealed class KvHistoryTests
{
    [Theory]
    [InlineData("f32")]
    [InlineData("f16")]
    [InlineData("q8")]
    public void SharedPagesAndPrivateTailMatchContiguousAttention(string mode)
    {
        var precision = Options.Parse(["bench", "model", "--kv-cache", mode]).Cpu.KvPrecision;
        const int heads = 2, width = 64, channels = heads * width, positions = 281;
        var rng = new Random(1028);
        float[] Input(int n) => Enumerable.Range(0, n).Select(_ => rng.NextSingle() * 2 - 1).ToArray();
        KvCache Allocate(int count) => new(count, channels, precision, heads);
        var contiguous = Allocate(positions);
        for (var t = 0; t < positions; t++)
            contiguous.Commit(t, Input(channels), Input(channels));

        // Each page has an unread tail from another branch. Cross both
        // four-token vector tiles and 128-token online softmax boundaries.
        var slices = new List<KvSlice>();
        int end = 0;
        foreach (var count in new[] { 3, 32, 91, 5, 124, 8 })
        {
            var block = Allocate(count + 2);
            contiguous.CopyRangeTo(block, end, 0, count);
            end += count;
            slices.Add(new([Allocate(count), block], end));
        }
        var shared = new KvPrefix(new object(), slices.ToArray());
        var suffix = Allocate(positions - end);
        contiguous.CopyRangeTo(suffix, end, 0, positions - end);
        var history = new KvHistory(suffix, shared, layer: 1);
        Assert.Equal(suffix.StorageBytes, history.PrivateBytes);
        Assert.Throws<ArgumentException>(() => history.Commit(end - 1, Input(channels), Input(channels)));

        foreach (var tiled in new[] { false, true })
            foreach (var queries in new[] { 1, 2 })
            {
                var query = Input(queries * width);
                var key = Input(width);
                var value = Input(width);
                var scores = new float[queries * TransformerModel.ScoreCapacity(positions, tiled)];
                var tile = new float[4 * width];
                float[] Attend(KvHistory source)
                {
                    var output = new float[query.Length];
                    TransformerModel.AttendGroup(source, 1, positions - 1, query, key, value, output, scores, tile, tiled: tiled);
                    return output;
                }
                Assert.Equal(Attend(new KvHistory(contiguous)), Attend(history));
            }

        // Publishing a continuation after eviction can span several old
        // pages and the private suffix. Never quantize those bytes again.
        var copy = Allocate(20);
        history.CopyRangeTo(copy, 248, 20);
        for (var h = 0; h < heads; h++)
        {
            var offset = contiguous.HeadOffset(h) + 248 * width;
            var scratch = new float[20 * width];
            Assert.Equal(contiguous.ReadKey(offset, scratch).ToArray(), copy.ReadKey(copy.HeadOffset(h), scratch).ToArray());
            Assert.Equal(contiguous.ReadValue(offset, scratch).ToArray(), copy.ReadValue(copy.HeadOffset(h), scratch).ToArray());
        }

        if (precision == KvPrecision.Float32)
        {
            foreach (var start in new[] { 0, 2, 3, 35, 129, 230, 255, 262, 263, 268 })
            {
                var length = Math.Min(40, positions - start);
                var expected = new float[2 * length * channels];
                var actual = new float[expected.Length];
                contiguous.CopyInterleaved(start, expected);
                history.CopyInterleaved(start, length, actual);
                Assert.Equal(expected, actual);
            }
        }
    }

    [Theory]
    [InlineData("f32")]
    [InlineData("f16")]
    [InlineData("q8")]
    public void HitsReserveOnlyNewPositionsAndSurvivePageTrimmingAndClear(string mode)
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, attention: true, generated: ["ok"]);
            using var file = new Gguf(path);
            using var model = new TransformerModel(file, cpu: Options.Parse(["bench", "model", "--kv-cache", mode]).Cpu);
            var prompt = string.Concat(Enumerable.Repeat("ABC", 177));
            var cache = model.CreatePromptCache(prompt.Length + 8, maxEntries: 1)!;
            var cold = model.CreateSession(prompt, 5);
            cold.Prefill(default, cache);
            Assert.Equal((prompt.Length + 4) * model.KvBytesPerToken, cold.PrivateKvBytes);

            var warm = model.CreateSession(prompt, 5);
            warm.Prefill(default, cache);
            Assert.Equal(prompt.Length, warm.CachedTokens);
            Assert.Equal(4 * model.KvBytesPerToken, warm.PrivateKvBytes);
            var one = model.CreateSession(prompt, 1);
            one.Prefill(default, cache);
            Assert.Equal(0, one.PrivateKvBytes);

            var fork = model.CreateSession(prompt[..^11] + "DDD", 5);
            fork.Prefill(default, cache);
            Assert.Equal(prompt.Length - 11, fork.CachedTokens);
            Assert.Equal(7 * model.KvBytesPerToken, fork.PrivateKvBytes);
            Assert.Equal(1, cache.Stats.Evictions);
            cache.Clear();
            var reference = model.CreateSession(prompt[..^11] + "DDD", 5);
            reference.Prefill(default);
            Assert.Equal(cold.Decode(default), one.Decode(default));
            Assert.Equal(one.LastLogits.ToArray(), cold.LastLogits.ToArray());
            Assert.Equal("length", one.FinishReason);
            warm.Decode(default);
            while (cold.FinishReason == null)
            {
                Assert.Equal(cold.Decode(default), warm.Decode(default));
                Assert.True(warm.LastLogits.SequenceEqual(cold.LastLogits));
            }
            while (reference.FinishReason == null)
            {
                Assert.Equal(reference.Decode(default), fork.Decode(default));
                Assert.True(fork.LastLogits.SequenceEqual(reference.LastLogits));
            }
        }
        finally { File.Delete(path); }
    }
}
