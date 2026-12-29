namespace Switchyard.Tests;

public class CudaTests
{
    internal sealed class CudaFactAttribute : FactAttribute
    {
        public CudaFactAttribute()
        {
            if (Environment.GetEnvironmentVariable("SWITCHYARD_TEST_CUDA") != "1")
                Skip = "Set SWITCHYARD_TEST_CUDA=1 on a CUDA host.";
        }
    }

    [Fact]
    public void DeviceKvValidatesWindowAndBudgetBeforeOpeningCuda()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path);
            using var file = new Gguf(path);
            var config = new ModelConfig(file);
            var plan = LayerPlan.Create(config.Depth);
            var cpu = new CpuOptions();
            long Reserve(int tokens, long cap) => CudaBackend.KvReservation(new(WeightLimit: cap, KvTokens: tokens), config, plan, cpu);
            Assert.Throws<ArgumentException>(() => Reserve(257, long.MaxValue));
            Assert.Throws<ArgumentException>(() => Reserve(16, 4096));
            Assert.Equal(4096, Reserve(16, 4097));
            var q8 = new CpuOptions(kvPrecision: KvPrecision.Q8);
            Assert.Equal(0, CudaBackend.KvReservation(new(), config, plan, q8));
            Assert.Throws<ArgumentException>(() => CudaBackend.KvReservation(new(KvTokens: 16), config, plan, q8));
            CudaPlacementPreview Plan(long cap, int tokens) =>
                CudaPlacementPreview.Create(file, config, plan, cpu, new(WeightLimit: cap, KvTokens: tokens));
            Assert.Throws<ArgumentException>(() => Plan(4097, 16));
            var all = Plan(long.MaxValue, 0);
            var limit = all.SharedBytes + all.ExpertBytes;
            Assert.Equal(all.Resident, Plan(limit + 4096, 16).Resident);
            Assert.True(Plan(limit, 16).Resident.Length < all.Resident.Length);
        }
        finally { File.Delete(path); }
    }

    [CudaFact]
    public void DeviceAttentionMirrorsHostAcrossTileBoundaryBranchesAndFallback()
    {
        var path = Path.GetTempFileName();
        try
        {
            // Keep sparse routing on the original cases. At 276 tokens two
            // experts nearly tie for second place. Include all three there
            // to measure attention error before a top-k cutoff amplifies it.
            foreach (var (d, repeats, active) in new[] { (32, 177, 2), (128, 44, 2), (128, 92, 3) })
            {
                MoeFixture.Write(path, width: d, expertWidth: d, active: active, attention: true, generated: ["ok"]);
                using var file = new Gguf(path);
                var options = new CpuOptions(threads: 1, quantize: false);
                using var host = new TransformerModel(file, cpu: options, cuda: new CudaOptions());
                // Cross a cache page on one case. Alternating branches forces
                // interleaved host uploads before attention leaves the GPU window.
                var prefix = string.Concat(Enumerable.Repeat("ABC", repeats));
                var window = prefix.Length + 3;
                using var gpu = new TransformerModel(file, cpu: options, cuda: new CudaOptions(KvTokens: window));
                var cache = gpu.CreatePromptCache(2 * window);
                Assert.Equal(window * gpu.KvBytesPerToken, gpu.Cuda!.Stats.KvBytes);
                var a = Start(prefix);
                var before = gpu.Cuda.Stats.UploadedBytes;
                var b = Start(prefix + "B");
                Assert.Equal(prefix.Length, b.Device.CachedTokens);
                Assert.Equal(7 * gpu.KvBytesPerToken, b.Device.PrivateKvBytes);
                Assert.InRange(gpu.Cuda.Stats.UploadedBytes - before, 1, prefix.Length * gpu.KvBytesPerToken - 1);
                cache!.Clear();
                for (var i = 0; i < 7; i++)
                {
                    Step(a.Host, a.Device);
                    Step(b.Host, b.Device);
                }
                Assert.Equal(prefix.Length + 6, gpu.Cuda.Stats.AttentionTokens);

                (TransformerModel.Session Host, TransformerModel.Session Device) Start(string input)
                {
                    var x = host.CreateSession(input, 7);
                    var y = gpu.CreateSession(input, 7);
                    x.Prefill(default);
                    y.Prefill(default, cache);
                    return (x, y);
                }
                static void Step(TransformerModel.Session x, TransformerModel.Session y)
                {
                    Assert.Equal(x.Decode(default), y.Decode(default));
                    for (var j = 0; j < y.LastLogits.Length; j++)
                        Assert.InRange(Math.Abs(x.LastLogits[j] - y.LastLogits[j]), 0, 0.0001f);
                }
            }
        }
        finally { File.Delete(path); }
    }

    [CudaFact]
    public void HostReadAheadPreservesRoutesLogitsAndDeviceWorkAcrossThreshold()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, active: 2, attention: true, layers: new([14, 14]), context: 1056);
            using var file = new Gguf(path);
            const int window = 1028;
            var cuda = new CudaOptions(WeightLimit: 960 * 1024 + window * 4096, KvTokens: window);
            using var serial = new TransformerModel(file, cpu: new CpuOptions(threads: 1, quantize: true), cuda: cuda);
            using var parallel = new TransformerModel(file, cpu: new CpuOptions(threads: 2, quantize: true), cuda: cuda);
            Assert.Equal(2, parallel.Cuda!.Stats.Experts);

            var input = string.Concat(Enumerable.Repeat("ABC", 341));
            var reference = serial.CreateSession(input, 8);
            var candidate = parallel.CreateSession(input, 8);
            reference.Prefill(default);
            candidate.Prefill(default);
            var expected = new List<(int, int, ExpertChoice)>();
            var actual = new List<(int, int, ExpertChoice)>();
            serial.OnRoute = (layer, position, choices) =>
            {
                foreach (var choice in choices)
                    expected.Add((layer, position, choice));
            };
            parallel.OnRoute = (layer, position, choices) =>
            {
                foreach (var choice in choices)
                    actual.Add((layer, position, choice));
            };
            // Cross both the read-ahead threshold and the end of mirrored KV.
            while (reference.FinishReason == null)
            {
                Assert.Equal(reference.Decode(default), candidate.Decode(default));
                Assert.True(reference.LastLogits.SequenceEqual(candidate.LastLogits));
            }
            Assert.Equal(7 * 2 * 2, actual.Count);
            Assert.Contains(actual, choice => choice.Item2 >= window);
            Assert.Equal(expected, actual);
            Assert.Equal(serial.Cuda!.Stats, parallel.Cuda.Stats);
        }
        finally { File.Delete(path); }
    }

    [CudaFact]
    public void PairedPrefillMatchesSerialBlocksAcrossLayersAndScratchBoundary()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, active: 3, attention: true, layers: new([14, 14]), context: 544);
            using var file = new Gguf(path);
            // Eight positions now fit one resident per layer without the
            // device-only hidden region. Two residents still force serial
            // attention at eight positions, but fit at 32. At 128 the
            // adjacent attention buffer follows a compressed rank download.
            foreach (var (size, experts) in new[] { (8, 2), (8, 4), (32, 2), (32, 4), (32, 0), (128, 4) })
            {
                var window = Math.Max(160, 4 * size + 32);
                var budget = (640 + experts * 160) * 1024 + window * 4096;
                using var model = new TransformerModel(file, cpu: new CpuOptions(threads: 2, quantize: true, batchSize: size),
                    cuda: new CudaOptions(WeightLimit: budget, KvTokens: window));
                var gpu = model.Cuda!;
                Assert.Equal(experts, gpu.Stats.Experts);
                gpu.Profiling = true;
                var input = string.Concat(Enumerable.Repeat("ABC", 2 * size))[..(4 * size + 3)];
                // With all experts on CPU the next attention can be queued
                // before CPU evaluation observes cancellation. Reuse that model.
                using var stop = new CancellationTokenSource();
                model.OnRoute = (_, _, _) => stop.Cancel();
                var cancelled = model.CreateSession(input, 1);
                Assert.Throws<OperationCanceledException>(() => cancelled.Prefill(stop.Token));

                var routes = new List<(int, int, ExpertChoice)>();
                model.OnRoute = (layer, position, choices) =>
                {
                    foreach (var choice in choices)
                        routes.Add((layer, position, choice));
                };

                // Extending the cache by one block per request forces the
                // serial schedule with identical batch shapes and placement.
                var cache = model.CreatePromptCache(4 * size + 3);
                for (var i = 1; i <= 4; i++)
                {
                    var block = model.CreateSession(input[..(i * size)], 1);
                    block.Prefill(default, cache);
                    Assert.Equal((i - 1) * size, block.CachedTokens);
                }
                var expected = model.CreateSession(input, 4);
                expected.Prefill(default, cache);
                Assert.Equal(4 * size, expected.CachedTokens);
                var serialRoutes = routes.ToArray();
                routes.Clear();

                var before = gpu.DecodeCounters();
                var actual = model.CreateSession(input, 4);
                actual.Prefill(default);
                var delta = gpu.DecodeCounters() - before;
                Assert.Equal(size == 8 && experts == 4 ? 10L : 4L, delta.ProjectionCalls);
                Assert.Equal(serialRoutes, routes);
                while (expected.FinishReason == null)
                {
                    Assert.Equal(expected.Decode(default), actual.Decode(default));
                    Assert.True(expected.LastLogits.SequenceEqual(actual.LastLogits));
                }
            }
        }
        finally { File.Delete(path); }
    }

    [CudaFact]
    public void PairedPrefillRestoresEvictedPrefixAndKeepsTheFinalActivation()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, active: 3, attention: true, layers: new([14, 14]));
            using var file = new Gguf(path);
            using var model = new TransformerModel(file, cpu: new CpuOptions(threads: 2, quantize: true, batchSize: 32),
                cuda: new CudaOptions(WeightLimit: 960 * 1024 + 128 * 4096, KvTokens: 128));
            var gpu = model.Cuda!;
            gpu.Profiling = true;
            var input = string.Concat(Enumerable.Repeat("ABC", 32));
            var cache = model.CreatePromptCache(96);
            model.CreateSession(input[..32], 1).Prefill(default, cache);

            // A separate cache replaces the device mirror while evaluating
            // the same positions serially, one complete block per request.
            var other = model.CreatePromptCache(96);
            model.CreateSession(input[..32], 1).Prefill(default, other);
            model.CreateSession(input[..64], 1).Prefill(default, other);
            var expected = model.CreateSession(input, 1);
            expected.Prefill(default, other);
            Assert.Equal(64, expected.CachedTokens);

            var before = gpu.DecodeCounters();
            var actual = model.CreateSession(input, 1);
            actual.Prefill(default, cache);
            Assert.Equal(32, actual.CachedTokens);
            // Each layer needs its own prefix restore, so only the second
            // block's attention can overlap the preceding expert work.
            Assert.Equal(2L, (gpu.DecodeCounters() - before).ProjectionCalls);
            Assert.Equal(expected.Decode(default), actual.Decode(default));
            Assert.True(expected.LastLogits.SequenceEqual(actual.LastLogits));

            var hit = model.CreateSession(input, 1);
            hit.Prefill(default, cache);
            Assert.Equal(input.Length, hit.CachedTokens);
            hit.Decode(default);
            Assert.True(expected.LastLogits.SequenceEqual(hit.LastLogits));
        }
        finally { File.Delete(path); }
    }

    [CudaFact]
    public void SplitDecodeMatchesFusedAttentionAtWorkspaceAndTileBoundaries()
    {
        const int d = 128, heads = 4, kvHeads = 2, width = d * kvHeads;
        const int query = 3 * d, output = query + d * heads + 2 * width;
        var cache = new KvCache(641, width, KvPrecision.Float32, kvHeads);
        var history = new KvHistory(cache);
        var random = new Random(64);
        var row = new float[2 * width];
        for (var t = 0; t < cache.Positions; t++)
        {
            for (var i = 0; i < row.Length; i++)
                row[i] = random.NextSingle() * 4 - 2;
            history.Commit(t, row.AsSpan(0, width), row.AsSpan(width));
        }
        var input = Enumerable.Range(0, output).Select(_ => random.NextSingle() * 2 - 1).ToArray();
        foreach (var first in new[] { 511, 512, 639, 640 })
        {
            var capacity = output + (first / 128 + 2) * heads * d;
            var expected = Run(first, capacity - 1, 2);
            var actual = Run(first, capacity, first < 512 ? 2 : 3);
            Assert.Contains(actual, v => v != 0);
            Assert.Equal(expected, actual);
        }

        float[] Run(int first, int capacity, int launches)
        {
            using var gpu = new CudaBackend(new(), capacity);
            gpu.ReserveKv(cache.Positions, 1, cache.StorageBytes);
            using var scope = gpu.Enter();
            gpu.RestoreKv(0, history, first, width);
            input.CopyTo(gpu.Host(0, input.Length));
            gpu.UploadInput(0, input.Length);
            var before = gpu.Stats.Launches;
            gpu.Attend(0, first, 1, heads, kvHeads, d, 1e-6f, query, output);
            gpu.Download(output, heads * d);
            gpu.Finish();
            Assert.Equal(launches, gpu.Stats.Launches - before);
            return gpu.Host(output, heads * d).ToArray();
        }
    }

    [CudaFact]
    public void MatricesMatchAcrossActivationTypes() => CudaProbe.CheckProjections();

    [CudaFact]
    public void PartialExpertPlacementPreservesOutput()
    {
        var path = Path.GetTempFileName();
        try { CudaProbe.CheckHybrid(path); }
        finally { File.Delete(path); }
    }

    [CudaFact]
    public void GroupedPrefillAndGraphReplayMatchReference()
    {
        var path = Path.GetTempFileName();
        try
        {
            foreach (var mixed in new string?[] { null, "gate", "up", "down" })
            {
                MoeFixture.Write(path, floatProjection: mixed);
                using var file = new Gguf(path);
                var options = new CpuOptions(threads: 1, quantize: true);
                using var cpu = new TransformerModel(file, cpu: options);
                using var gpu = new TransformerModel(file, cpu: options, cuda: new CudaOptions(Graphs: true));
                gpu.Cuda!.Profiling = true;
                foreach (var input in new[] { "ABACABCCCABAA", "CABCBA" })
                {
                    var expected = cpu.CreateSession(input, 5);
                    var actual = gpu.CreateSession(input, 5);
                    expected.Prefill(default);
                    var before = gpu.Cuda.Stats.Launches;
                    actual.Prefill(default);
                    // QKV, attention output, two expert projections, up
                    // to four rounding kernels and the rank reduction.
                    // Mixed input or FP32 can add one staging kernel.
                    Assert.InRange(gpu.Cuda.Stats.Launches - before, 5L, 10L);
                    while (expected.FinishReason == null)
                    {
                        Assert.Equal(expected.Decode(default), actual.Decode(default));
                        for (int i = 0; i < actual.LastLogits.Length; i++)
                            Assert.InRange(Math.Abs(expected.LastLogits[i] - actual.LastLogits[i]), 0, 0.0001f);
                    }
                }
                Assert.True(gpu.Cuda.Stats is { GraphReplays: > 0, DeviceAssignments: > 0, HostAssignments: 0 });
            }
        }
        finally { File.Delete(path); }
    }

    [CudaFact]
    public void SmallAndLargeTransfersPreserveHeadersAndRoundOnlyTheSuffix()
    {
        const int limit = 65536 / sizeof(float);
        const int header = CudaBackend.TileFloats;
        using var gpu = new CudaBackend(new(), limit + 128);
        using var scope = gpu.Enter();
        Assert.Throws<ArgumentException>(() => gpu.UploadInput(0, 32, 31));
        Assert.Throws<ArgumentException>(() => gpu.UploadInput(0, 32, 64));
        var input = new float[limit + 32];
        var suffix = input.AsSpan(header);
        for (var i = 0; i < header; i++)
            input[i] = BitConverter.Int32BitsToSingle(unchecked((int)0xff800001) + i);
        for (var i = 32; i < suffix.Length; i++)
            suffix[i] = MathF.Sin(i);
        var small = Transfer(limit - 32);
        var large = Transfer(limit);
        Assert.Equal(BitConverter.SingleToInt32Bits(input[0]), BitConverter.SingleToInt32Bits(small[0]));
        Assert.Equal(input[..header].Select(BitConverter.SingleToInt32Bits),
            large[..header].Select(BitConverter.SingleToInt32Bits));
        Assert.Equal(small, large[..small.Length]);
        Assert.Equal(new float[32], small[header..(header + 32)]);
        Assert.NotEqual(input[header + 32], small[header + 32]);
        Assert.Equal(gpu.Stats.UploadedBytes, gpu.Stats.DownloadedBytes);

        float[] Transfer(int rounded)
        {
            const int offset = 3;
            var length = rounded + header;
            var buffer = gpu.Host(offset, length);
            input.AsSpan(0, length).CopyTo(buffer);
            gpu.UploadInput(offset, length, rounded);
            gpu.Finish();
            buffer.Clear();
            gpu.Download(offset, length);
            gpu.Finish();
            return buffer.ToArray();
        }
    }

    [CudaFact]
    public void SingleTokenQkvMatchesBatchedProjectionAndGraphReplay()
    {
        using var workers = new CpuWorkers(1);
        foreach (var (type, mixed) in new[] { (8u, false), (8u, true), (11u, false), (12u, false), (14u, false), (14u, true) })
        {
            var width = type == 8 ? 544 : 512;
            var q = CudaProbe.Matrix(type, width, 17);
            var k = CudaProbe.Matrix(mixed ? 0u : type, width, 7, 23);
            var v = CudaProbe.Matrix(type, width, 7, 42);
            // Include a complete K-quant group and a partial tail.
            var count = type is 12 or 14 ? 7 : 2;
            using var gpu = new CudaBackend(new(Graphs: true), count * (width + 31));
            gpu.Reserve(false, q, k, v);
            gpu.Upload();
            foreach (var quantized in new[] { false, true })
            {
                var options = new CpuOptions(threads: 1, quantize: quantized);
                var lanes = Enumerable.Range(0, count).Select(_ => new CpuMatVec(options, width, workers)).ToArray();
                var inputs = lanes.Select((_, t) => Enumerable.Range(0, width)
                    .Select(i => MathF.Sin(i + 0.3f * t)).ToArray()).ToArray();
                var expected = lanes.Select(_ => new float[31]).ToArray();
                for (var t = 0; t < lanes.Length; t++)
                    lanes[t].Prepare(inputs[t], new(q, expected[t].AsMemory(0, 17)),
                        new(k, expected[t].AsMemory(17, 7)), new(v, expected[t].AsMemory(24)));
                CpuMatVec.ProjectBatch(lanes, lanes.Length);
                for (var t = 0; t < lanes.Length; t++)
                {
                    var actual = new float[31];
                    lanes[t].Project(inputs[t], new(q, actual.AsMemory(0, 17)),
                        new(k, actual.AsMemory(17, 7)), new(v, actual.AsMemory(24)));
                    Assert.Equal(expected[t], actual);
                }
            }
            Assert.Equal(2L * (count - 1), gpu.Stats.GraphReplays);
        }
    }

    [CudaFact]
    public void SingleTokenQ8ExpertsMatchBatchedTiles() => CheckSingleExpert(8);

    [CudaFact]
    public void SingleTokenQ3ExpertsMatchBatchedTiles() => CheckSingleExpert(11);

    [CudaFact]
    public void SingleTokenQ4ExpertsMatchBatchedTiles() => CheckSingleExpert(12);

    [CudaFact]
    public void SingleTokenQ6ExpertsMatchBatchedTiles() => CheckSingleExpert(14);

    [CudaFact]
    public void MixedKQuantExpertsPreserveDistinctGateAndUpInputs()
    {
        CheckSingleExpert(12, 0, 14);
        CheckSingleExpert(0, 14, 12);
    }

    private static void CheckSingleExpert(uint type, uint? upType = null, uint? downType = null)
    {
        const int width = 512;
        var gate = CudaProbe.Matrix(type, width, width, 1);
        var up = CudaProbe.Matrix(upType ?? type, width, width, 2);
        var down = CudaProbe.Matrix(downType ?? type, width, width, 3);
        using var gpu = new CudaBackend(new(), 16 * width + CudaBackend.TileFloats);
        gpu.Reserve(true, gate, up, down);
        gpu.Upload();
        using var scope = gpu.Enter();
        foreach (var rounded in new[] { false, true })
        {
            // With one of two ranks resident the first activation warp
            // starts after an unaligned 20-float tile header.
            var singles = Enumerable.Range(0, 4).Select(t => Run(1, rounded, t)).ToArray();
            Assert.Contains(singles[0], x => x != 0);
            for (var count = 2; count <= 4; count++)
            {
                var actual = Run(count, rounded, 0);
                for (var t = 0; t < count; t++)
                    Assert.Equal(singles[t], actual.AsSpan((count - 1 - t) * width, width).ToArray());
            }
        }

        float[] Run(int count, bool rounded, int first)
        {
            // Scramble the route order and reverse output slots so that
            // using a token index for a down projection cannot pass.
            var indices = Enumerable.Range(0, count).Select(i => (i + 1) % count).ToArray();
            var slots = indices.Select(i => count - 1 - i).ToArray();
            gpu.SetTile(0, gate, up, down, indices, slots);
            var input = gpu.Host(CudaBackend.TileFloats, count * width);
            for (var i = 0; i < input.Length; i++)
                input[i] = MathF.Cos((first * width + i) * 0.17f);
            var result = gpu.RunTiles(1, count, 2, count, width, width,
                rounded && gate.Packed, rounded && up.Packed, rounded && down.Packed);
            gpu.Finish();
            return gpu.Host(result, count * width).ToArray();
        }
    }

    [Fact]
    public void DevicePrefixMaximizesEliminatedRowsAboveTheTransferThreshold()
    {
        Assert.Equal(default, RankPrefix.Choose([0, 42, 2], 256));
        Assert.Equal(new RankPrefix(64, 2), RankPrefix.Choose([8, 15, 64], 256));
        // Third-ranked experts can join the prefix for 50 tokens.
        // Saving 100 rows beats two ranks for all 80 and four for 10.
        Assert.Equal(new RankPrefix(50, 3), RankPrefix.Choose([0, 10, 30, 40, 10], 256));
        Assert.Equal(default, RankPrefix.Choose([150, 250], 4096));
    }

    [CudaFact]
    public void MixedPrefillOnlyCombinesLeadingRanksAndDownloadsFewerBytes()
    {
        var path = Path.GetTempFileName();
        try
        {
            const int width = 256;
            MoeFixture.Write(path, active: 3, width: width, expertWidth: width, floatProjection: "gate", context: 512);
            using var file = new Gguf(path);
            CpuOptions Cpu(int size) => new(threads: Math.Min(Environment.ProcessorCount, 4), quantize: true, batchSize: size);
            var full = CudaPlacementPreview.Create(file, file.Config, LayerPlan.Create(1), Cpu(128), new(WeightLimit: long.MaxValue));
            var cuda = new CudaOptions(WeightLimit: full.SharedBytes + 2 * full.ExpertBytes / 3, Graphs: true);
            using var baseline = new TransformerModel(file, cpu: Cpu(32), cuda: cuda);
            using var candidate = new TransformerModel(file, cpu: Cpu(128), cuda: cuda);
            Assert.Equal(2, candidate.Cuda!.Stats.Experts);
            // A and B select both residents first, in opposite orders.
            // C selects the CPU expert first. Reuse the schedule across
            // transitions between compressed, ordinary and tail batches.
            var mixed = string.Concat(Enumerable.Repeat("ABC", 42)) + "AB";
            foreach (var (prompt, rows) in new[] { (mixed, 86), (new string('C', 128), 0),
                (new string('A', 128), 128), (mixed + "CAB", 86) })
            {
                var a = baseline.CreateSession(prompt, 3);
                var b = candidate.CreateSession(prompt, 3);
                var beforeA = baseline.Cuda!.Stats.DownloadedBytes;
                var beforeB = candidate.Cuda.Stats.DownloadedBytes;
                a.Prefill(default);
                b.Prefill(default);
                var saved = (baseline.Cuda.Stats.DownloadedBytes - beforeA) - (candidate.Cuda.Stats.DownloadedBytes - beforeB);
                Assert.Equal((long)rows * width * sizeof(float), saved);
                while (a.FinishReason == null)
                {
                    Assert.Equal(a.Decode(default), b.Decode(default));
                    Assert.True(a.LastLogits.SequenceEqual(b.LastLogits));
                }
                Assert.Equal(a.FinishReason, b.FinishReason);
            }
        }
        finally { File.Delete(path); }
    }

    [CudaFact]
    public void MixedDecodeSubmitsOnTheCallerWhileCpuRowsRun()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, active: 3, attention: true, layers: new([14]));
            using var file = new Gguf(path);
            var cpu = new CpuOptions(threads: Math.Min(4, Environment.ProcessorCount), quantize: true);
            var full = CudaPlacementPreview.Create(file, file.Config, LayerPlan.Create(1), cpu, new(WeightLimit: long.MaxValue));
            // Two resident experts and one split over the CPU team.
            var options = new CudaOptions(WeightLimit: full.SharedBytes + 2 * full.ExpertBytes / 3);
            using var baseline = new TransformerModel(file, cpu: cpu, cuda: options);
            using var candidate = new TransformerModel(file, cpu: cpu, cuda: options with { Graphs = true });
            foreach (var prompt in new[] { "ABC", "BACABC", "CBC" })
            {
                var a = baseline.CreateSession(prompt, 12);
                var b = candidate.CreateSession(prompt, 12);
                a.Prefill(default);
                b.Prefill(default);
                for (var step = 0; step < 12; step++)
                {
                    Assert.Equal(a.Decode(default), b.Decode(default));
                    Assert.True(a.LastLogits.SequenceEqual(b.LastLogits));
                }
            }
            var stats = candidate.Cuda!.Stats;
            Assert.Equal(2, stats.Experts);
            Assert.True(stats.ExpertGraphReplays > 0);
            Assert.Equal(2 * stats.HostAssignments, stats.DeviceAssignments);
        }
        finally { File.Delete(path); }
    }

    [CudaFact]
    public void MeasureCostsOnPartiallyResidentExpertGroups()
    {
        var dir = Directory.CreateTempSubdirectory();
        try
        {
            var path = Path.Combine(dir.FullName, "pair.gguf");
            var output = Path.Combine(dir.FullName, "timings.json");
            MoeFixture.Write(path, active: 1, layers: new([12, 14]));
            using var file = new Gguf(path);
            var cpu = new CpuOptions(threads: 1, quantize: true);
            var config = new ModelConfig(file);
            var plan = LayerPlan.Create(config.Depth);
            var preview = CudaPlacementPreview.Create(file, config, plan, cpu, new(WeightLimit: long.MaxValue));
            var cap = preview.SharedBytes + preview.ExpertBytes / 3;
            using var model = new TransformerModel(file, cpu: cpu, cuda: new(WeightLimit: cap));
            var trace = RoutingTrace.Create(file, config, plan);
            model.MeasureExpertCosts(trace, 0, output, null);
            var profile = ExpertCosts.Load(output);
            Assert.Equal(2, profile.Formats.Length);
            Assert.Equal(2, profile.Resolve(file, trace, cpu, 0).Length);
        }
        finally { dir.Delete(true); }
    }

    [CudaFact]
    public void MixedExpertMapMatchesSingleFileUnderPartialResidency()
    {
        var dir = Directory.CreateTempSubdirectory();
        try
        {
            var basePath = Path.Combine(dir.FullName, "base.gguf");
            var donor = Path.Combine(dir.FullName, "donor.gguf");
            var control = Path.Combine(dir.FullName, "control.gguf");
            var map = Path.Combine(dir.FullName, "layers.json");
            MoeFixture.Write(basePath, layers: new([12, 12]));
            MoeFixture.Write(donor, layers: new([14, 14], Head: 2));
            MoeFixture.Write(control, layers: new([12, 14]));
            static string Digest(string path) =>
                Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(path)));
            File.WriteAllText(map, System.Text.Json.JsonSerializer.Serialize(new
            {
                version = 1,
                baseSha256 = Digest(basePath),
                donorSha256 = Digest(donor),
                donor = "donor.gguf",
                donorLayers = new[] { 1 }
            }));

            using var mixed = new Gguf(basePath, map);
            using var file = new Gguf(control);
            var cpu = new CpuOptions(threads: 1, quantize: true);
            var config = new ModelConfig(mixed);
            var plan = LayerPlan.Create(config.Depth);
            var all = CudaPlacementPreview.Create(mixed, config, plan, cpu, new(WeightLimit: long.MaxValue));
            var cap = new CudaOptions(WeightLimit: all.SharedBytes + 300 * 1024, Graphs: true);
            var preview = CudaPlacementPreview.Create(mixed, config, plan, cpu, cap);
            using var expected = new TransformerModel(file, cpu: cpu, cuda: cap);
            using var actual = new TransformerModel(mixed, cpu: cpu, cuda: cap);
            Assert.Equal(2, actual.Cuda!.Stats.Experts);
            Assert.Equal(preview.SharedBytes + preview.ExpertBytes, actual.Cuda.WeightBytes);
            var a = expected.CreateSession("ABCAA", 5);
            var b = actual.CreateSession("ABCAA", 5);
            a.Prefill(default);
            b.Prefill(default);
            while (a.FinishReason == null)
            {
                Assert.Equal(a.Decode(default), b.Decode(default));
                Assert.Equal(a.LastLogits.ToArray(), b.LastLogits.ToArray());
            }
            Assert.True(actual.Cuda.Stats is { GraphReplays: > 0, DeviceAssignments: > 0, HostAssignments: > 0 });
        }
        finally { dir.Delete(true); }
    }

    [CudaFact]
    public void AdaptiveExchangeIsBetweenCompletedRequests()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, active: 1);
            using var file = new Gguf(path);
            using var model = new TransformerModel(file, cuda: new CudaOptions(WeightLimit: 18 * 1024,
                Placement: CudaPlacement.Adaptive, Graphs: true));
            var gpu = model.Cuda!;
            var bytes = gpu.WeightBytes;
            Assert.Equal(1, gpu.Stats.Experts);
            var cancelled = model.CreateSession("BBBBB", 2);
            cancelled.Prefill(default);
            Assert.Throws<OperationCanceledException>(() => cancelled.Decode(new CancellationToken(true)));
            Assert.Equal(0L, gpu.Stats.ExpertReplacements);
            var first = model.CreateSession("CC", 1);
            first.Prefill(default);
            Assert.Equal(0L, gpu.Stats.ExpertReplacements);
            var expected = first.Decode(default);
            Assert.Equal(1L, gpu.Stats.ExpertReplacements);
            var assigned = gpu.Stats.DeviceAssignments;
            var next = model.CreateSession("CC", 1);
            next.Prefill(default);
            Assert.Equal(expected, next.Decode(default));
            Assert.Equal(assigned + 2, gpu.Stats.DeviceAssignments);
            Assert.Equal(bytes, gpu.WeightBytes);
            Assert.Equal(1L, gpu.Stats.ExpertReplacements);
        }
        finally { File.Delete(path); }
    }

    [CudaFact]
    public void RepeatedUploadBatchesKeepEverySlotValidAcrossGraphReplays()
    {
        const int width = 256;
        const int count = RollingRouting.MaxSwaps;
        WeightMatrix[] Expert(int seed) => Enumerable.Range(0, 3)
            .Select(i => CudaProbe.Matrix(14, width, width, seed * 3 + i)).ToArray();
        var original = Enumerable.Range(0, count).Select(Expert).ToArray();
        var reversed = Enumerable.Range(0, count).Reverse().Select(Expert).ToArray();
        using var gpu = new CudaBackend(new(Placement: CudaPlacement.Rolling, Graphs: true), 4 * width + CudaBackend.TileFloats);
        foreach (var expert in original)
            gpu.Reserve(true, expert);
        gpu.Upload();
        using var scope = gpu.Enter();
        var expected = original.Select(Run).ToArray();
        var size = gpu.WeightBytes / count;
        for (var round = 0; round < 8; round++)
        {
            var reverse = round % 2 == 0;
            var old = reverse ? original : reversed;
            var next = reverse ? reversed : original;
            Assert.True(gpu.BeginExpertTransfers(count, [size]));
            for (var i = 0; i < count; i++)
                gpu.Replace(old[i], next[i]);
            // Reuse the staging area without consuming some batches, as
            // happens when the next token does not select a new resident.
            if (round % 3 == 1)
                continue;
            for (var i = 0; i < count; i++)
                Assert.Equal(expected[reverse ? count - 1 - i : i], Run(next[i]));
        }
        Assert.Equal(8 * count, gpu.Stats.ExpertReplacements);
        Assert.True(gpu.Stats.ExpertGraphReplays > 0);

        float[] Run(WeightMatrix[] expert)
        {
            gpu.SetTile(0, expert[0], expert[1], expert[2], [0], [0]);
            gpu.Host(CudaBackend.TileFloats, width).Fill(0.25f);
            var result = gpu.RunTiles(1, 1, 2, 1, width, width, true, true, true);
            gpu.Finish();
            return gpu.Host(result, width).ToArray();
        }
    }

    [CudaFact]
    public void CancelAfterPrefetchAndRevisitTheSlotOnAnotherRequest() =>
        CheckCancelledExchange(CudaPlacement.Prefetch, 4);

    [CudaFact]
    public void CancelAfterRollingExchangeAndRevisitTheSlotOnAnotherRequest() =>
        CheckCancelledExchange(CudaPlacement.Rolling, RollingRouting.Interval);

    [CudaFact]
    public void CancelAfterBackgroundUploadAndReuseGraphOnAnotherRequest() =>
        CheckCancelledExchange(CudaPlacement.Rolling, RollingRouting.Interval, width: 256);

    private static void CheckCancelledExchange(CudaPlacement placement, int firstSwap, int width = 32)
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, active: 1, width: width, expertWidth: width);
            using var file = new Gguf(path);
            var full = CudaPlacementPreview.Create(file, file.Config, LayerPlan.Create(1), new CpuOptions(),
                new(WeightLimit: long.MaxValue));
            var cap = full.SharedBytes + full.ExpertBytes / 3;
            using var model = new TransformerModel(file, cuda: new CudaOptions(WeightLimit: cap,
                Placement: placement, Graphs: true));
            using var reference = new TransformerModel(file);
            var gpu = model.Cuda!;
            var swaps = 0;
            foreach (var prompt in new[] { "CC", "BB", "AA", "CC" })
            {
                var session = model.CreateSession(prompt, 48);
                session.Prefill(default);
                for (var i = 0; i <= firstSwap; i++)
                    session.Decode(default);
                Assert.Equal(++swaps, gpu.Stats.ExpertReplacements);
                Assert.Throws<OperationCanceledException>(() => session.Decode(new CancellationToken(true)));

                // An exchange outlives its triggering request. The
                // next request must see complete weights, even in prefill.
                var next = model.CreateSession(prompt, 1);
                var expected = reference.CreateSession(prompt, 1);
                var assigned = gpu.Stats.DeviceAssignments;
                next.Prefill(default);
                expected.Prefill(default);
                Assert.Equal(expected.Decode(default), next.Decode(default));
                Assert.Equal(assigned + 2, gpu.Stats.DeviceAssignments);
                for (var i = 0; i < expected.LastLogits.Length; i++)
                    Assert.InRange(Math.Abs(expected.LastLogits[i] - next.LastLogits[i]), 0, 0.0001f);
            }
            Assert.Equal(0, gpu.Stats.PrefetchEvaluated);
        }
        finally { File.Delete(path); }
    }

    [CudaFact]
    public void RollingUsesOnlyRealDecodeStepsAndKeepsTheWeightCap() =>
        CheckPlacement(CudaPlacement.Rolling, RollingRouting.Interval);

    [CudaFact]
    public void SmoothedPlacementPreservesGreedyTokensAndKeepsTheWeightCap() =>
        CheckPlacement(CudaPlacement.Smoothed, RollingRouting.SmoothedInterval);

    [CudaFact]
    public void PrefetchPreservesGreedyTokensAndRecordsNextTokenHits() =>
        CheckPlacement(CudaPlacement.Prefetch, 4);

    private static void CheckPlacement(CudaPlacement placement, int firstSwap)
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, active: 1);
            using var file = new Gguf(path);
            using var model = new TransformerModel(file, cuda: new CudaOptions(WeightLimit: 18 * 1024,
                Placement: placement, Graphs: true));
            var gpu = model.Cuda!;
            Assert.Equal(1, gpu.Stats.Experts);
            var bytes = gpu.WeightBytes;
            var input = new string('C', 30);
            var warm = model.CreateSession(input, 48);
            warm.LearnDuringDecode = false;
            warm.Prefill(default);
            var expected = new List<int>();
            while (warm.FinishReason == null)
                expected.Add(warm.Decode(default).Id);
            Assert.Equal(0L, gpu.Stats.ExpertReplacements);
            Assert.Equal(48, expected.Count);

            var session = model.CreateSession(input, 48);
            session.Prefill(default);
            Assert.Equal(0L, gpu.Stats.ExpertReplacements);
            var prior = gpu.Stats.DeviceAssignments;
            for (var i = 0; i < expected.Count; i++)
            {
                Assert.Equal(expected[i], session.Decode(default).Id);
                Assert.Equal(i < firstSwap ? 0L : 1L, gpu.Stats.ExpertReplacements);
                Assert.Equal(bytes, gpu.WeightBytes);
            }
            Assert.True(gpu.Stats.DeviceAssignments > prior);
            if (placement == CudaPlacement.Prefetch)
            {
                Assert.Equal(1, gpu.Stats.PrefetchEvaluated);
                Assert.Equal(1, gpu.Stats.PrefetchHits);
                Assert.Equal(3 * 1280, gpu.Stats.PrefetchBytes);
            }
            else
                Assert.Equal(0, gpu.Stats.PrefetchBytes);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void CudaIsLocalAndExplicit()
    {
        Assert.Null(Options.Parse(["run", "file"]).Cuda);
        var options = Options.Parse(["serve", "file", "--cuda-mib", "512", "--cuda-device", "2", "--cuda"]);
        Assert.Equal(new CudaOptions(2, 512L << 20), options.Cuda);
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--cuda-mib", "0"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--cuda-device", "-1"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--cuda", "--metal-output"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--cuda", "--draft-model", "other"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--cuda", "--remote", "local"]));
    }
}
