namespace Switchyard.Tests;

public class FlashDecodeTests
{
    [Fact]
    public void FlashRequiresAnExplicitLongDeviceWindow()
    {
        foreach (var command in new[] { "plan", "run", "serve", "bench" })
        {
            Assert.False(Options.Parse([command, "model", "--cuda-kv", "513"]).Cuda!.FlashDecode);
            var options = Options.Parse([command, "model", "--cuda-flash", "--cuda-kv", "513", "--kv-cache", "f16"]);
            Assert.True(options.Cuda!.FlashDecode);
            Assert.Equal(513, options.Cuda.KvTokens);
            Assert.Equal(KvPrecision.Float16, options.Cpu.KvPrecision);
            Assert.Throws<ArgumentException>(() => Options.Parse([command, "model", "--cuda-flash"]));
            Assert.Throws<ArgumentException>(() =>
                Options.Parse([command, "model", "--cuda-kv", "512", "--cuda-flash"]));
        }
        Assert.Throws<ArgumentException>(() =>
            Options.Parse(["run", "model", "--cuda-kv", "513", "--cuda-flash", "--tiled-attention"]));
        Assert.Throws<ArgumentException>(() =>
            Options.Parse(["run", "model", "--cuda-kv", "513", "--cuda-flash", "--tuned"]));
    }

    [Fact]
    public void FlashValidatesHeadWidthAndHistoryBeforeOpeningCuda()
    {
        var path = Path.GetTempFileName();
        try
        {
            var flash = new CudaOptions(KvTokens: 513) { FlashDecode = true };
            foreach (var width in new[] { 32, 128 })
            {
                MoeFixture.Write(path, width: width, expertWidth: width, context: 1024);
                using var file = new Gguf(path);
                var config = new ModelConfig(file);
                var plan = LayerPlan.Create(config.Depth);
                long Reserve(CudaOptions options, KvPrecision precision = KvPrecision.Float32) =>
                    CudaBackend.KvReservation(options, config, plan, new CpuOptions(kvPrecision: precision));
                if (width != 128)
                {
                    Assert.Throws<ArgumentException>(() => Reserve(flash));
                    continue;
                }
                Assert.Equal(513 * 2 * 128 * sizeof(float), Reserve(flash));
                Assert.Equal(513 * 2 * 128 * sizeof(ushort), Reserve(flash, KvPrecision.Float16));
                Assert.Throws<ArgumentException>(() => Reserve(flash, KvPrecision.Q8));
                Assert.Throws<ArgumentException>(() => Reserve(flash with { KvTokens = 0 }));
                Assert.Throws<ArgumentException>(() => Reserve(flash with { KvTokens = 512 }));
                Assert.Throws<ArgumentException>(() => Reserve(flash with { KvTokens = 1025 }));
            }
        }
        finally { File.Delete(path); }
    }

    [CudaTests.CudaFact]
    public void FlashCoversDispatchThresholdPartialWarpsAndExactScratch() =>
        Compare(512, 513, 514, 543, 544, 545, 575, 576, 577, 640, 641);

    [CudaTests.CudaFact]
    public void FlashMergesMoreThan128ChunksWithGroupedQueries() =>
        Compare(8192, 8193, 8256, 8257);

    private static void Compare(params int[] lengths)
    {
        const int d = 128, heads = 4, kvHeads = 2, width = d * kvHeads;
        const int query = 3 * d, input = query + heads * d + 2 * width;
        static int Room(int length) => heads * (d + ((length + 63) / 64) * (d + 2));
        int positions = lengths.Max(), capacity = input + Room(positions);
        var random = new Random(311);
        var data = Enumerable.Range(0, input).Select(_ => random.NextSingle() * 2 - 1).ToArray();
        // Identity rotation. Make the first query favor the current token,
        // whose K and V would change if read back through FP16 history.
        data.AsSpan(0, d).Fill(1);
        data.AsSpan(d, d).Fill(1.0004f);
        data.AsSpan(2 * d, d / 2).Clear();
        data.AsSpan(2 * d + d / 2, d / 2).Fill(1);
        data.AsSpan(query, d).Fill(1);
        data.AsSpan(query + heads * d, d).Fill(1);
        data.AsSpan(query + heads * d + width, d).Fill(1.0004f);

        foreach (var precision in new[] { KvPrecision.Float32, KvPrecision.Float16 })
        {
            var cache = new KvCache(positions, width, precision, kvHeads);
            var history = new KvHistory(cache);
            var row = new float[2 * width];
            for (var t = 0; t < positions; t++)
            {
                for (var i = 0; i < row.Length; i++)
                    row[i] = random.NextSingle() * 4 - 2;
                history.Commit(t, row.AsSpan(0, width), row.AsSpan(width));
            }
            var options = new CudaOptions(KvTokens: positions);
            using var ordered = new CudaBackend(options, capacity);
            using var flash = new CudaBackend(options with { FlashDecode = true }, capacity);
            ordered.ReserveKv(positions, 1, cache.StorageBytes, precision);
            flash.ReserveKv(positions, 1, cache.StorageBytes, precision);

            foreach (var length in lengths)
            {
                var expected = Run(ordered, length, Room(length), false);
                // Moving the output one float forward leaves room for the
                // ordered path but puts the last Flash mass out of bounds.
                Assert.Equal(expected, Run(flash, length, Room(length) - 1, false));
                bool split = length > CudaBackend.SplitThreshold;
                var actual = Run(flash, length, Room(length), split);
                Assert.Equal(actual, Run(flash, length, Room(length), split));
                Assert.Contains(expected, x => x != 0);
                for (var i = 0; i < expected.Length; i++)
                    Assert.InRange(MathF.Abs(expected[i] - actual[i]), 0, 0.00002f);
            }

            float[] Run(CudaBackend gpu, int length, int room, bool expectFlash)
            {
                int first = length - 1, output = capacity - room;
                using var scope = gpu.Enter();
                gpu.RestoreKv(0, history, first, width);
                // Only the prefix matches the fixture after prepare_heads.
                gpu.CommitKv(0, history, first);
                data.CopyTo(gpu.Host(0, input));
                gpu.Host(input, capacity - input).Fill(-17);
                gpu.UploadInput(0, capacity);
                var before = gpu.Stats;
                gpu.Attend(0, first, 1, heads, kvHeads, d, 1e-6f, query, output);
                gpu.Download(output, heads * d);
                gpu.Download(capacity - 1, 1);
                gpu.Finish();

                Assert.Equal(first < CudaBackend.SplitThreshold ? 2L : 3L, gpu.Stats.Launches - before.Launches);
                Assert.Equal(expectFlash ? 1L : 0L, gpu.Stats.FlashTokens - before.FlashTokens);
                // Both split kernels have identical launch counts. Only
                // Flash writes the last slot, the final chunk's softmax mass.
                float last = gpu.Host(capacity - 1, 1)[0];
                if (expectFlash)
                    Assert.InRange(last, 1f, 64f);
                else
                    Assert.Equal(-17f, last);
                return gpu.Host(output, heads * d).ToArray();
            }
        }
    }
}
