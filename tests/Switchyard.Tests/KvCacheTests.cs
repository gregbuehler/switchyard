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
    public void FirstPassHistorySurvivesReplayAndScratchReuse(bool half)
    {
        const int width = 18, positions = 7;
        var cache = new KvCache(positions, width, half);
        Assert.Equal(positions * KvCache.BytesPerPosition(width, 1, half), cache.StorageBytes);
        var scratch = new float[2 * width];
        var expected = new float[positions * width];
        for (var t = 0; t < positions; t++)
        {
            var (k, v) = cache.Destinations(t, false, scratch);
            for (var i = 0; i < width; i++)
            {
                var x = (t * width + i) / 7.0f;
                k.Span[i] = x;
                v.Span[i] = -x;
                expected[t * width + i] = half ? (float)(Half)x : x;
            }
            cache.Commit(t, k.Span, v.Span);
            var replay = cache.Destinations(t, true, scratch);
            replay.Key.Span.Fill(44);
            replay.Value.Span.Fill(45);
        }
        var head = new float[width / 2];
        for (var offset = 0; offset < expected.Length; offset += head.Length)
        {
            var key = expected[offset..(offset + head.Length)];
            Assert.Equal(key, cache.ReadKey(offset, head).ToArray());
            Assert.Equal(key.Select(x => -x), cache.ReadValue(offset, head).ToArray());
        }
        Assert.Throws<OverflowException>(() => new KvCache(int.MaxValue, 2, half));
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
