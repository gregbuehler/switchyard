using System.Diagnostics;
using Xunit.Abstractions;

namespace Switchyard.Tests;

public class LongContextTests(ITestOutputHelper log)
{
    // One KV head and two queries. Measure one attention step at a known
    // history length without loading weights or timing the synthetic prefill.
    [Theory]
    [InlineData(2048)]
    [InlineData(8192)]
    [InlineData(16384)]
    [InlineData(32768)]
    public void CompareAttentionAcrossCachePrecisions(int positions)
    {
        const int width = 128;
        var tile = new float[4 * width];
        var query = new float[2 * width];
        var key = new float[width];
        var value = new float[width];
        var output = new float[query.Length];
        var baseline = new float[query.Length];
        var samples = new double[7];
        foreach (var precision in new[] { KvPrecision.Float32, KvPrecision.Float16, KvPrecision.Q8 })
        {
            var random = new Random(73);
            var cache = new KvCache(positions, width, precision);
            for (var t = 0; t < positions; t++)
            {
                for (var i = 0; i < width; i++)
                {
                    key[i] = random.NextSingle() * 2 - 1;
                    value[i] = random.NextSingle() * 2 - 1;
                }
                cache.Commit(t, key, value);
            }
            for (var i = 0; i < query.Length; i++)
                query[i] = random.NextSingle() * 2 - 1;

            Assert.Equal(positions * KvCache.BytesPerPosition(width, 1, precision), cache.StorageBytes);
            var pages = new KvHistory(cache);
            var full = new float[query.Length];
            foreach (var tiled in new[] { false, true })
            {
                var scores = new float[2 * TransformerModel.ScoreCapacity(positions, tiled)];
                void Step() => TransformerModel.AttendGroup(pages, 0, positions - 1, query,
                    key, value, output, scores, tile, tiled: tiled);

                for (var i = 0; i < 3; i++)
                    Step();
                for (var i = 0; i < samples.Length; i++)
                {
                    var start = Stopwatch.GetTimestamp();
                    Step();
                    samples[i] = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
                }
                if (!tiled)
                {
                    output.CopyTo(full, 0);
                    if (precision == KvPrecision.Float32)
                        output.CopyTo(baseline, 0);
                }
                var relative = RelativeError(output, baseline);
                var tileError = RelativeError(output, full);
                Array.Sort(samples);
                log.WriteLine($"{positions} positions · {precision} · {cache.StorageBytes} KV bytes · " +
                    $"{(tiled ? "tiled" : "full")} · {scores.Length * sizeof(float)} score bytes · " +
                    $"{samples[samples.Length / 2]:F1} µs median · relative L2 {relative:G4} · vs full {tileError:G4}");
                Assert.InRange(relative, 0, precision == KvPrecision.Q8 ? 0.01 : 0.001);
                Assert.InRange(tileError, 0, 0.0001);
            }
        }
    }

    private static double RelativeError(float[] actual, float[] expected)
    {
        double squaredError = 0, squaredSignal = 0;
        for (var i = 0; i < actual.Length; i++)
        {
            var difference = actual[i] - expected[i];
            squaredError += difference * difference;
            squaredSignal += expected[i] * expected[i];
        }
        return Math.Sqrt(squaredError / squaredSignal);
    }
}
