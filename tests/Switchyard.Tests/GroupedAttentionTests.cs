using System.Runtime.InteropServices;

namespace Switchyard.Tests;

public class GroupedAttentionTests
{
    [Fact]
    public void DispatchSelectsCompatibleGroups()
    {
        // Preserve split decode and the generic kernel for other head widths.
        Assert.Equal(1, CudaBackend.AttentionGroup(1, 1280, 4, 128));
        foreach (var d in new[] { 64, 96, 256 })
            Assert.Equal(1, CudaBackend.AttentionGroup(128, 32, 4, d));

        // A group must stay inside one KV head. Six queries sharing a head
        // allow pairs even when the batch would otherwise use quartets.
        Assert.Equal(1, CudaBackend.AttentionGroup(128, 32, 32, 128));
        Assert.Equal(1, CudaBackend.AttentionGroup(128, 24, 8, 128));
        Assert.Equal(2, CudaBackend.AttentionGroup(128, 24, 4, 128));
        Assert.Equal(4, CudaBackend.AttentionGroup(128, 12, 3, 128));

        Assert.Equal(1, CudaBackend.AttentionGroup(19, 32, 4, 128));
        Assert.Equal(2, CudaBackend.AttentionGroup(20, 32, 4, 128));
        Assert.Equal(2, CudaBackend.AttentionGroup(39, 32, 4, 128));
        Assert.Equal(4, CudaBackend.AttentionGroup(40, 32, 4, 128));
    }

    [CudaTests.CudaFact]
    public void GroupedPrefillMatchesFloat32() => Compare(KvPrecision.Float32);

    [CudaTests.CudaFact]
    public void GroupedPrefillMatchesFloat16() => Compare(KvPrecision.Float16);

    [Fact]
    public void TensorPrefillNeedsRoomForOutputAndAtLeastOneCompleteSplit()
    {
        const int rows = 32 * 16, room = rows * (128 + 130);
        Assert.Equal(0, CudaBackend.TensorParts(127, 16, 32, 4, 128, room));
        Assert.Equal(0, CudaBackend.TensorParts(128, 15, 32, 4, 128, room));
        Assert.Equal(0, CudaBackend.TensorParts(128, 16, 32, 4, 64, room));
        Assert.Equal(0, CudaBackend.TensorParts(128, 16, 32, 4, 128, room - 1));
        Assert.Equal(1, CudaBackend.TensorParts(128, 16, 32, 4, 128, room));
        Assert.Equal(8, CudaBackend.TensorParts(128, 16, 32, 4, 128, int.MaxValue));
    }

    [CudaTests.CudaFact]
    public void TensorPrefillRespectsTailMasksAndCausalHistory() => Compare(KvPrecision.Float16, true);

    private static void Compare(KvPrecision precision, bool tensor = false)
    {
        const int d = 128, heads = 32, kvHeads = 4, maxBatch = 128;
        const int queryWidth = d * heads, kvWidth = d * kvHeads;
        const int capacity = (maxBatch + 2) * d + 2 * maxBatch * (queryWidth + kvWidth);
        var cache = new KvCache(2048 + maxBatch, kvWidth, precision, kvHeads);
        var history = new KvHistory(cache);
        var random = new Random(271);
        float[] Data(int length) => Enumerable.Range(0, length).Select(_ => random.NextSingle() * 2 - 1).ToArray();
        var prefix = new float[2 * kvWidth];
        for (var t = 0; t < 2048; t++)
        {
            for (var i = 0; i < prefix.Length; i++)
                prefix[i] = random.NextSingle() * 4 - 2;
            history.Commit(t, prefix.AsSpan(0, kvWidth), prefix.AsSpan(kvWidth));
        }

        var norms = Data(2 * d);
        var rotations = Data(maxBatch * d);
        var queries = Data(maxBatch * queryWidth);
        var keys = Data(maxBatch * kvWidth);
        var values = Data(maxBatch * kvWidth);
        // The second position has equal attention on both values. Only
        // its predecessor should have been rounded to history precision.
        queries.AsSpan(queryWidth, queryWidth).Clear();
        values[0] = 1f / 3;
        values[kvWidth] = 1f / 7;

        using var gpu = new CudaBackend(new() { TensorPrefill = tensor },
            capacity + (tensor ? 3 * maxBatch * heads * 130 : 0));
        gpu.ReserveKv(cache.Positions, 1, cache.StorageBytes, precision);
        using var scope = gpu.Enter();
        foreach (var (first, n) in new[] { (0, 23), (0, 43), (117, 23), (128, 17), (489, 43), (2027, 128) })
        {
            Assert.Equal(n == 17 ? 1 : n == 23 ? 2 : 4, CudaBackend.AttentionGroup(n, heads, kvHeads, d));
            var before = gpu.Stats;
            var actual = Run(first, n, n);
            var expected = Run(first, n, 8);
            Assert.True(Array.TrueForAll(actual, float.IsFinite));
            if (tensor && first >= 128)
            {
                Assert.Equal(n, gpu.Stats.TensorPrefillTokens - before.TensorPrefillTokens);
                var max = 0f;
                double sum = 0;
                for (int i = 0; i < actual.Length; i++)
                {
                    float diff = MathF.Abs(actual[i] - expected[i]);
                    max = Math.Max(max, diff);
                    sum += diff * diff;
                }
                Assert.InRange(max, 0f, 0.002f);
                Assert.InRange(Math.Sqrt(sum / actual.Length), 0, 0.00025);
                continue;
            }
            Assert.Equal(before.TensorPrefillTokens, gpu.Stats.TensorPrefillTokens);
            Assert.Equal(n == 17 ? 0 : n, gpu.Stats.GroupedAttentionTokens - before.GroupedAttentionTokens);
            Assert.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())),
                $"Grouped {precision} attention differs at prefix {first}, batch {n}.");
            if (first == 0)
            {
                Assert.Equal(values[0], actual[0]);
                float prior = precision == KvPrecision.Float16 ? (float)(Half)values[0] : values[0];
                Assert.Equal((prior + values[kvWidth]) * 0.5f, actual[queryWidth]);
            }
        }

        // A fresh prefix upload starts each comparison. Within a run, each
        // prepare_heads appends the chunk's K/V to the same device history.
        float[] Run(int first, int n, int chunk)
        {
            gpu.RestoreKv(0, history, first, kvWidth);
            var result = new float[n * queryWidth];
            for (var t = 0; t < n; t += chunk)
            {
                int count = Math.Min(chunk, n - t);
                if (chunk < n)
                    Assert.Equal(1, CudaBackend.AttentionGroup(count, heads, kvHeads, d));
                int q = (count + 2) * d, k = q + count * queryWidth;
                int v = k + count * kvWidth, output = v + count * kvWidth;
                var input = gpu.Host(0, output);
                norms.CopyTo(input);
                rotations.AsSpan(t * d, count * d).CopyTo(input[(2 * d)..]);
                queries.AsSpan(t * queryWidth, count * queryWidth).CopyTo(input[q..]);
                keys.AsSpan(t * kvWidth, count * kvWidth).CopyTo(input[k..]);
                values.AsSpan(t * kvWidth, count * kvWidth).CopyTo(input[v..]);
                gpu.UploadInput(0, output);
                gpu.Attend(0, first + t, count, heads, kvHeads, d, 1e-6f, q, output);
                gpu.Download(output, count * queryWidth);
                gpu.Finish();
                gpu.Host(output, count * queryWidth).CopyTo(result.AsSpan(t * queryWidth));
            }
            return result;
        }
    }
}
