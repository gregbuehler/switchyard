using System.Runtime.InteropServices;

namespace Switchyard.Tests;

public sealed class HalfKvTests : IDisposable
{
    private readonly string path = Path.GetTempFileName();
    public void Dispose() => File.Delete(path);

    [Fact]
    public void PlanChargesTwoBytesPerKeyAndValueAndKeepsFp32Default()
    {
        MoeFixture.Write(path);
        using var file = new Gguf(path);
        var config = file.Config;
        var plan = LayerPlan.Create(config.Depth);
        var baseline = Options.Parse(["plan", path, "--cuda-kv", "16"]);
        var half = Options.Parse(["plan", path, "--cuda-kv", "16", "--kv-cache", "f16"]);
        Assert.Equal(KvPrecision.Float32, baseline.Cpu.KvPrecision);
        Assert.Equal(4096, CudaBackend.KvReservation(baseline.Cuda!, config, plan, baseline.Cpu));
        var cuda = half.Cuda!;
        var reserved = CudaBackend.KvReservation(cuda, config, plan, half.Cpu);
        Assert.Equal(2048, reserved);
        Assert.Throws<ArgumentException>(() => CudaBackend.KvReservation(
            cuda with { WeightLimit = reserved }, config, plan, half.Cpu));
        Assert.Throws<ArgumentException>(() => CudaBackend.KvReservation(
            cuda with { KvTokens = config.Context + 1 }, config, plan, half.Cpu));
        CudaPlacementPreview Preview(long cap, CpuOptions cpu) =>
            CudaPlacementPreview.Create(file, config, plan, cpu, cuda with { WeightLimit = cap });
        var full = Preview(1 << 20, half.Cpu);
        var budget = full.SharedBytes + full.ExpertBytes + reserved;
        Assert.Equal(full.Resident, Preview(budget, half.Cpu).Resident);
        Assert.True(Preview(budget, baseline.Cpu).Resident.Length < full.Resident.Length);
    }

    [Fact]
    public void RestoreInterleavesStoredBitsAcrossHeadsAndSharedPages()
    {
        const int heads = 3, width = 24;
        KvCache Page(int n) => new(n, width, KvPrecision.Float16, heads);
        var pages = new[] { Page(5), Page(7), Page(5) };
        var prefix = new KvPrefix(new object(), [new([pages[0]], 3), new([pages[1]], 9)]);
        var history = new KvHistory(pages[2], prefix);
        var expected = new Half[14 * 2 * width];
        float[] special = [-0f, 0f, 65504f, -65504f, (float)Half.Epsilon, 1f + 1f / 2048, 1f + 3f / 2048];
        for (var t = 0; t < 14; t++)
        {
            var row = Enumerable.Range(0, 2 * width).Select(i => MathF.Sin(i + 47 * t)).ToArray();
            if (t == 2)
                special.CopyTo(row, 0);
            var (page, start) = t < 3 ? (0, 0) : t < 9 ? (1, 3) : (2, 9);
            pages[page].Commit(t - start, row.AsSpan(0, width), row.AsSpan(width));
            for (var i = 0; i < row.Length; i++)
                expected[t * row.Length + i] = (Half)row[i];
        }
        foreach (var start in new[] { 0, 2, 3, 8, 9, 12 })
        {
            var count = Math.Min(10, 14 - start);
            var pinned = new float[count * width];
            var target = MemoryMarshal.Cast<float, Half>(pinned.AsSpan());
            history.CopyInterleaved(start, count, target);
            var source = expected.AsSpan(start * 2 * width, target.Length);
            Assert.True(MemoryMarshal.AsBytes(source).SequenceEqual(MemoryMarshal.AsBytes(target)));
        }
        Assert.Throws<ArgumentException>(() => history.CopyInterleaved(0, 1, new float[2 * width]));
        var full = new KvCache(1, width, KvPrecision.Float32);
        Assert.Throws<ArgumentException>(() => full.CopyInterleaved(0, new Half[2 * width]));
    }

    [CudaTests.CudaFact]
    public void BatchedAttentionUsesCurrentFp32ValuesAndRoundsEarlierRowsWithinTheBatch()
    {
        // Zero Q and K give uniform causal weights. Detect rounding the current
        // row too early, or retaining a previous row at full precision.
        const int n = 5, first = 126, heads = 4, kvHeads = 2;
        foreach (var d in new[] { 32, 128, 256 })
        {
            var width = d * kvHeads;
            var query = (n + 2) * d;
            var values = query + n * (heads + kvHeads) * d;
            var result = values + n * width;
            var cache = new KvCache(first + n, width, KvPrecision.Float16, kvHeads);
            using var gpu = new CudaBackend(new(), result + n * heads * d);
            gpu.ReserveKv(cache.Positions, 1, cache.StorageBytes, KvPrecision.Float16);
            using var scope = gpu.Enter();
            gpu.RestoreKv(0, new KvHistory(cache), first, width);
            var input = gpu.Host(0, result);
            input.Clear();
            for (var i = 0; i < n * width; i++)
                input[values + i] = 1.0003f + i * 0.0017f;
            gpu.UploadInput(0, result);
            gpu.Attend(0, first, n, heads, kvHeads, d, 1e-6f, query, result);
            gpu.Download(result, n * heads * d);
            gpu.Finish();
            var output = gpu.Host(result, n * heads * d);
            for (var h = 0; h < heads; h++)
                for (var j = 0; j < d; j++)
                {
                    float prior = 0;
                    for (var t = 0; t < n; t++)
                    {
                        var current = input[values + t * width + h / 2 * d + j];
                        var expected = (prior + current) / (first + t + 1);
                        Assert.InRange(Math.Abs(expected - output[(t * heads + h) * d + j]), 0, 1e-7f);
                        prior += (float)(Half)current;
                    }
                }
        }
    }

    [CudaTests.CudaFact]
    public void HalfRestoreAndSplitDecodeMatchFp32WithOnlyPriorRowsRounded()
    {
        const int d = 128, heads = 4, kvHeads = 2, width = d * kvHeads;
        const int query = 3 * d, output = query + d * heads + 2 * width;
        var half = new KvCache(641, width, KvPrecision.Float16, kvHeads);
        var rounded = new KvCache(641, width, KvPrecision.Float32, kvHeads);
        var random = new Random(87);
        var row = new float[2 * width];
        for (var t = 0; t < half.Positions; t++)
        {
            for (var i = 0; i < row.Length; i++)
                row[i] = random.NextSingle() * 4 - 2;
            half.Commit(t, row.AsSpan(0, width), row.AsSpan(width));
            for (var i = 0; i < row.Length; i++)
                row[i] = (float)(Half)row[i];
            rounded.Commit(t, row.AsSpan(0, width), row.AsSpan(width));
        }
        var input = Enumerable.Range(0, output).Select(_ => random.NextSingle() * 2 - 1).ToArray();
        foreach (var first in new[] { 0, 511, 512, 639, 640 })
        {
            var capacity = output + (first / 128 + 2) * heads * d;
            var reference = Run(rounded, KvPrecision.Float32, first, capacity - 1);
            var fused = Run(half, KvPrecision.Float16, first, capacity - 1);
            var split = Run(half, KvPrecision.Float16, first, capacity);
            Assert.Equal(fused, split);
            for (var i = 0; i < reference.Length; i++)
                Assert.InRange(Math.Abs(reference[i] - fused[i]), 0, 1e-6f);
        }

        float[] Run(KvCache cache, KvPrecision precision, int first, int capacity)
        {
            using var gpu = new CudaBackend(new(), capacity);
            gpu.ReserveKv(cache.Positions, 1, cache.StorageBytes, precision);
            using var scope = gpu.Enter();
            var before = gpu.Stats.UploadedBytes;
            gpu.RestoreKv(0, new KvHistory(cache), first, width);
            Assert.Equal(first * cache.StorageBytes / cache.Positions, gpu.Stats.UploadedBytes - before);
            input.CopyTo(gpu.Host(0, input.Length));
            gpu.UploadInput(0, input.Length);
            gpu.Attend(0, first, 1, heads, kvHeads, d, 1e-6f, query, output);
            gpu.Download(output, heads * d);
            gpu.Finish();
            return gpu.Host(output, heads * d).ToArray();
        }
    }

    [CudaTests.CudaFact]
    public void EvictedDevicePrefixAndHostFallbackPreserveHalfHistory()
    {
        MoeFixture.Write(path, width: 128, expertWidth: 128, active: 3, attention: true, generated: ["ok"]);
        using var file = new Gguf(path);
        var options = new CpuOptions(threads: 1, kvPrecision: KvPrecision.Float16);
        var prompt = string.Concat(Enumerable.Repeat("ABC", 90));
        var window = prompt.Length + 3;
        using var model = new TransformerModel(file, cpu: options, cuda: new CudaOptions(KvTokens: window));
        using var host = new TransformerModel(file, cpu: options, cuda: new CudaOptions());
        var cache = model.CreatePromptCache(2 * window)!;
        var cold = model.CreateSession(prompt, 7);
        cold.Prefill(default, cache);
        var warm = model.CreateSession(prompt, 7);
        warm.Prefill(default, cache);
        Assert.Equal(prompt.Length, warm.CachedTokens);
        cache.Clear();
        model.CreateSession("BB", 1).Prefill(default);
        var reference = host.CreateSession(prompt, 7);
        reference.Prefill(default);
        while (reference.FinishReason == null)
        {
            var token = reference.Decode(default);
            Assert.Equal(token, warm.Decode(default));
            Assert.Equal(token, cold.Decode(default));
            Assert.True(warm.LastLogits.SequenceEqual(cold.LastLogits));
            for (var i = 0; i < cold.LastLogits.Length; i++)
                Assert.InRange(Math.Abs(reference.LastLogits[i] - cold.LastLogits[i]), 0, 1e-4f);
        }
        Assert.Equal(model.KvBytesPerToken * window, model.Cuda!.Stats.KvBytes);
        Assert.Equal(prompt.Length + 2 + 6, model.Cuda.Stats.AttentionTokens);
    }
}
