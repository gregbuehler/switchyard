namespace Switchyard.Tests;

public class KvCacheTests
{
    [Fact]
    public void CacheModeIsIndependentOfMatrixPrecisionAndOwnedByHost()
    {
        foreach (var command in new[] { "bench", "plan", "run", "serve" })
        {
            Assert.Equal(KvPrecision.Float32, Options.Parse([command, "model"]).Cpu.KvPrecision);
            Assert.Equal(KvPrecision.Float16, Options.Parse([command, "model", "--kv-cache", "f16", "--weights", "f32"]).Cpu.KvPrecision);
            Assert.Equal(KvPrecision.Float16, Options.Parse([command, "model", "--kv-cache", "f16", "--activations", "q8"]).Cpu.KvPrecision);
            Assert.Equal(KvPrecision.Q8, Options.Parse([command, "model", "--kv-cache", "q8"]).Cpu.KvPrecision);
        }
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--kv-cache", "q4"]));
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
        var precision = half ? KvPrecision.Float16 : KvPrecision.Float32;
        var cache = new KvCache(positions, width, precision, heads: 2);
        Assert.Equal(positions * KvCache.BytesPerPosition(width, 1, precision, heads: 2), cache.StorageBytes);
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
        Assert.Throws<OverflowException>(() => new KvCache(int.MaxValue, 2, precision));
        Assert.Throws<ArgumentException>(() => new KvCache(1, 3, precision, heads: 2));
        Assert.Throws<ArgumentException>(() => cache.Commit(positions, new float[width], new float[width]));
    }

    [Theory]
    [InlineData("f32")]
    [InlineData("f16")]
    [InlineData("q8")]
    public void PairedAttentionMatchesIndependentQueriesAtTileBoundaries(string mode)
    {
        var precision = Options.Parse(["bench", "model", "--kv-cache", mode]).Cpu.KvPrecision;
        const int heads = 3, capacity = 18;
        var rng = new Random(307);
        float[] Input(int n) => Enumerable.Range(0, n).Select(_ => rng.NextSingle() * 2 - 1).ToArray();
        foreach (var width in new[] { System.Numerics.Vector<float>.Count, 64, 128 })
        {
            var cache = new KvCache(capacity, heads * width, precision, heads);
            var pages = new KvHistory(cache);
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
                TransformerModel.AttendGroup(pages, head, pos, pair, currentKey, currentValue, actual,
                    new float[2 * (pos + 1)], tile);
                foreach (var start in new[] { 0, width })
                    TransformerModel.AttendGroup(pages, head, pos, pair.AsSpan(start, width), currentKey, currentValue,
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
        var cache = new KvCache(1, values.Length, KvPrecision.Float16);
        cache.Commit(0, values, values);
        var output = cache.ReadKey(0, new float[values.Length]);
        for (var i = 0; i < values.Length; i++)
            Assert.Equal(BitConverter.SingleToInt32Bits(values[i]), BitConverter.SingleToInt32Bits(output[i]));
    }

    [Fact]
    public void RejectHalfOverflowAndNonFiniteEntries()
    {
        var cache = new KvCache(1, 1, KvPrecision.Float16);
        Assert.Throws<InvalidDataException>(() => cache.Commit(0, [float.MaxValue], [1]));
        Assert.Throws<InvalidDataException>(() => cache.Commit(0, [1], [float.NaN]));
    }

    [Fact]
    public void Q8AttentionUsesRoundedHistoryAndUnroundedCurrentProjection()
    {
        var cache = new KvCache(2, 2, KvPrecision.Q8);
        cache.Commit(0, [127, 1.75f], [127, 3.25f]);
        cache.Commit(1, [127, 0.25f], [127, -1.25f]);
        var output = new float[2];
        TransformerModel.AttendGroup(new KvHistory(cache), 0, 1, [0, 1], [127, 0.25f], [127, -1.25f],
            output, new float[2], new float[8], attentionScale: 0.5f);

        // The first position's scale is one, so its second key and value
        // round to 2 and 3. The current position keeps both fractions.
        var ratio = MathF.Exp((0.25f - 2) * 0.5f);
        Assert.Equal((3 - 1.25f * ratio) / (1 + ratio), output[1], 5);
    }

    [Fact]
    public void Q8RejectsNonFiniteDataAndHandlesZeroAndExtremeGroups()
    {
        var cache = new KvCache(1, 2, KvPrecision.Q8);
        Assert.Throws<InvalidDataException>(() => cache.Commit(0, [float.NaN, 0], [0, 1]));
        Assert.Throws<InvalidDataException>(() => cache.Commit(0, [0, 1], [1, float.NegativeInfinity]));
        cache.Commit(0, [float.MaxValue, -float.MaxValue], [-float.Epsilon, float.Epsilon]);
        var restored = cache.ReadKey(0, new float[2]);
        Assert.InRange(restored[0], float.MaxValue * 0.99f, float.MaxValue);
        Assert.Equal(-restored[0], restored[1]);
        Assert.Equal(new[] { -float.Epsilon, float.Epsilon }, cache.ReadValue(0, new float[2]).ToArray());
        cache.Commit(0, [0, 0], [0, 0]);
        Assert.Equal(new float[2], cache.ReadKey(0, new float[2]).ToArray());
        Assert.Equal(new float[2], cache.ReadValue(0, new float[2]).ToArray());
        Assert.Throws<ArgumentException>(() => cache.CopyInterleaved(0, new float[4]));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(68)]
    [InlineData(128)]
    public void Q8ScalesBelongToIndividualHeadsTokensAndPlanes(int width)
    {
        const int heads = 3, positions = 8;
        var cache = new KvCache(positions, heads * width, KvPrecision.Q8, heads);
        var page = new KvCache(4, heads * width, KvPrecision.Q8, heads);
        var bytes = 2L * heads * (width + 4 * ((width + 31) / 32));
        Assert.Equal(positions * bytes, cache.StorageBytes);
        Assert.Equal(28 * bytes, KvCache.BytesPerPosition(heads * width, 28, KvPrecision.Q8, heads));

        var input = new float[width * heads];
        var expected = new float[input.Length * positions];
        for (var t = 0; t < positions; t++)
        {
            for (var h = 0; h < heads; h++)
            {
                for (var i = 0; i < width; i++)
                {
                    var scale = (1 << (i / 32 + h)) * (t + 1);
                    var x = i % 32 == 0 ? 127f : i % 2 == 0 ? 3.5f : -2.5f;
                    input[h * width + i] = x * scale;
                    expected[cache.HeadOffset(h) + t * width + i] = MathF.Round(x) * scale;
                }
            }
            cache.Commit(t, input, input.Select(x => -x / 4).ToArray());
        }
        cache.CopyRangeTo(page, 2, 1, 3);
        for (var h = 0; h < heads; h++)
        {
            var start = cache.HeadOffset(h) + 2 * width;
            var key = expected[start..(start + 3 * width)];
            var offset = page.HeadOffset(h) + width;
            Assert.Equal(key, page.ReadKey(offset, new float[key.Length]).ToArray());
            Assert.Equal(key.Select(x => -x / 4), page.ReadValue(offset, new float[key.Length]).ToArray());
            Assert.Equal(key[1..^1], page.ReadKey(offset + 1, new float[key.Length - 2]).ToArray());
        }
        var half = new KvCache(positions, heads * width, KvPrecision.Float16, heads);
        Assert.Throws<ArgumentException>(() => cache.CopyRangeTo(half, 0, 0, 1));
        Assert.Throws<ArgumentException>(() => half.CopyRangeTo(cache, 0, 0, 1));
    }

    [Fact]
    public void ProfileClosesPartialWindowsAndExcludesFirstSample()
    {
        using var model = TestModel.Load(cpu: new CpuOptions(kvPrecision: KvPrecision.Float16));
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
