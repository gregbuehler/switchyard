namespace Switchyard.Tests;

public class KvCacheTests
{
    [Fact]
    public void CacheModeIsIndependentOfMatrixPrecisionAndOwnedByHost()
    {
        foreach (var command in new[] { "bench", "plan", "run", "serve" })
        {
            Assert.False(Options.Parse([command, "model"]).Cpu.HalfCache);
            Assert.True(Options.Parse([command, "model", "--kv-cache", "f16", "--weights", "f32"]).Cpu.HalfCache);
            Assert.True(Options.Parse([command, "model", "--kv-cache", "f16", "--activations", "q8"]).Cpu.HalfCache);
        }
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--kv-cache", "q8"]));
        Assert.Throws<ArgumentException>(() =>
            Options.Parse(["run", "model", "--kv-cache", "f16", "--remote", "host"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", "model", "--profile"]));
        Assert.True(Options.Parse(["bench", "--profile"]).Profile);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void HistoryKeepsEachHeadContiguousAfterScratchReuse(bool half)
    {
        const int width = 18, positions = 7;
        var cache = new KvCache(positions, width, half, heads: 2);
        Assert.Equal(positions * KvCache.BytesPerPosition(width, 1, half), cache.StorageBytes);
        var scratch = new float[2 * width];
        var expected = new float[positions * width];
        for (var t = 0; t < positions; t++)
        {
            var k = scratch.AsSpan(0, width);
            var v = scratch.AsSpan(width, width);
            for (var i = 0; i < width; i++)
            {
                var x = (t * width + i) / 7.0f;
                k[i] = x;
                v[i] = -x;
                expected[t * width + i] = half ? (float)(Half)x : x;
            }
            cache.Commit(t, k, v);
            k.Fill(44);
            v.Fill(45);
        }
        var head = new float[width / 2];
        for (var offset = 0; offset < expected.Length; offset += head.Length)
        {
            var key = expected[offset..(offset + head.Length)];
            var location = cache.HeadOffset(offset % width / head.Length) + offset / width * head.Length;
            Assert.Equal(key, cache.ReadKey(location, head).ToArray());
            Assert.Equal(key.Select(x => -x), cache.ReadValue(location, head).ToArray());
        }
        Assert.Throws<OverflowException>(() => new KvCache(int.MaxValue, 2, half));
        Assert.Throws<ArgumentException>(() => new KvCache(1, 3, half, heads: 2));
        Assert.Throws<ArgumentException>(() => cache.Commit(positions, new float[width], new float[width]));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PairedAttentionMatchesIndependentQueriesAtTileBoundaries(bool half)
    {
        const int heads = 3, capacity = 18;
        var rng = new Random(307);
        float[] Input(int n) => Enumerable.Range(0, n).Select(_ => rng.NextSingle() * 2 - 1).ToArray();
        foreach (var width in new[] { System.Numerics.Vector<float>.Count, 64, 128 })
        {
            var cache = new KvCache(capacity, heads * width, half, heads);
            for (var pos = 0; pos < capacity; pos++)
            {
                cache.Commit(pos, Input(heads * width), Input(heads * width));
                // A replay sees the committed history but supplies its own
                // current token. It must not read the slot just written.
                var currentKey = Input(width);
                var currentValue = Input(width);
                var pair = Input(2 * width);
                var actual = new float[2 * width];
                var expected = new float[2 * width];
                var tile = new float[4 * width];
                var head = pos % heads;
                TransformerModel.AttendGroup(cache, head, pos, pair, currentKey, currentValue, actual,
                    new float[2 * (pos + 1)], tile);
                foreach (var start in new[] { 0, width })
                    TransformerModel.AttendGroup(cache, head, pos, pair.AsSpan(start, width), currentKey, currentValue,
                        expected.AsSpan(start, width), new float[pos + 1], tile);
                Assert.Equal(expected, actual);
            }
        }
    }

    [Fact]
    public void ExpandAllFiniteHalfPatternsIncludingNegativeZeroAndSubnormals()
    {
        var values = Enumerable.Range(0, 65536).Select(i => BitConverter.UInt16BitsToHalf((ushort)i))
            .Where(Half.IsFinite).Select(x => (float)x).ToArray();
        var cache = new KvCache(1, values.Length, true);
        cache.Commit(0, values, values);
        var output = cache.ReadKey(0, new float[values.Length]);
        for (var i = 0; i < values.Length; i++)
            Assert.Equal(BitConverter.SingleToInt32Bits(values[i]), BitConverter.SingleToInt32Bits(output[i]));
    }

    [Fact]
    public void RejectHalfOverflowAndNonFiniteEntries()
    {
        var cache = new KvCache(1, 1, true);
        Assert.Throws<InvalidDataException>(() => cache.Commit(0, [float.MaxValue], [1]));
        Assert.Throws<InvalidDataException>(() => cache.Commit(0, [1], [float.NaN]));
    }

    [Fact]
    public void ProfileClosesPartialWindowsAndExcludesFirstSample()
    {
        using var model = TestModel.Load(cpu: new CpuOptions(halfCache: true));
        var session = model.CreateSession("C", 68);
        session.Prefill(default);
        session.Decode(default);
        var profile = new DecodeProfile();
        session.Profile = profile;
        while (session.FinishReason == null)
        {
            Assert.Equal("C", session.Decode(default).Text);
            profile.Step(10, session.FinishReason != null);
        }
        Assert.Equal(2, profile.Windows.Count);
        var first = profile.Windows[0];
        Assert.Equal((1, 64, 640.0, 100.0), (first.First, first.Last, first.TotalMs, first.Rate));
        var last = profile.Windows[1];
        Assert.Equal((65, 67, 30.0), (last.First, last.Last, last.TotalMs));
    }
}
