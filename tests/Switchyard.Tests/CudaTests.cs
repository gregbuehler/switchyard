namespace Switchyard.Tests;

public class CudaTests
{
    private sealed class CudaFactAttribute : FactAttribute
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
            foreach (var d in new[] { 32, 128 })
            {
                MoeFixture.Write(path, width: d, expertWidth: d, attention: true, generated: ["ok"]);
                using var file = new Gguf(path);
                var options = new CpuOptions(threads: 1, quantize: false);
                using var host = new TransformerModel(file, cpu: options, cuda: new CudaOptions());
                // Cross a cache page on one case. Alternating branches forces
                // interleaved host uploads before attention leaves the GPU window.
                var prefix = string.Concat(Enumerable.Repeat("ABC", d == 32 ? 177 : 44));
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
        foreach (var (type, mixed) in new[] { (8u, false), (8u, true), (11u, false) })
        {
            var width = type == 11 ? 512 : 544;
            var q = CudaProbe.Matrix(type, width, 17);
            var k = CudaProbe.Matrix(mixed ? 0u : type, width, 7, 23);
            var v = CudaProbe.Matrix(type, width, 7, 42);
            using var gpu = new CudaBackend(new(Graphs: true), 2 * (width + 31));
            gpu.Reserve(false, q, k, v);
            gpu.Upload();
            foreach (var quantized in new[] { false, true })
            {
                var options = new CpuOptions(threads: 1, quantize: quantized);
                var lanes = new[] { new CpuMatVec(options, width, workers), new CpuMatVec(options, width, workers) };
                var inputs = lanes.Select((_, t) => Enumerable.Range(0, width)
                    .Select(i => MathF.Sin(i + 0.3f * t)).ToArray()).ToArray();
                var expected = new[] { new float[31], new float[31] };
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
            Assert.Equal(2L, gpu.Stats.GraphReplays);
        }
    }

    [CudaFact]
    public void SingleTokenQ3ExpertsMatchBatchedTiles() => CheckSingleExpert(11);

    [CudaFact]
    public void SingleTokenQ4ExpertsMatchBatchedTiles() => CheckSingleExpert(12);

    [CudaFact]
    public void SingleTokenQ6ExpertsMatchBatchedTiles() => CheckSingleExpert(14);

    private static void CheckSingleExpert(uint type)
    {
        const int width = 512;
        var gate = CudaProbe.Matrix(type, width, width, 1);
        var up = CudaProbe.Matrix(type, width, width, 2);
        var down = CudaProbe.Matrix(type, width, width, 3);
        using var gpu = new CudaBackend(new(), 6 * width + CudaBackend.TileFloats);
        gpu.Reserve(true, gate, up, down);
        gpu.Upload();
        using var scope = gpu.Enter();
        foreach (var rounded in new[] { false, true })
        {
            // With only one of two ranks resident the header is 20 floats.
            // The first Q8 activation warp starts after that unaligned prefix.
            var expected = Run(2, rounded);
            var actual = Run(1, rounded);
            Assert.Contains(expected, x => x != 0);
            Assert.Equal(expected, actual);
        }

        float[] Run(int count, bool rounded)
        {
            int[] indices = [0, 1];
            gpu.SetTile(0, gate, up, down, indices.AsSpan(0, count), indices.AsSpan(0, count));
            var input = gpu.Host(CudaBackend.TileFloats, count * width);
            for (var i = 0; i < input.Length; i++)
                input[i] = MathF.Cos(i * 0.17f);
            var result = gpu.RunTiles(1, count, 2, count, width, width, rounded, rounded, rounded);
            gpu.Finish();
            return gpu.Host(result, width).ToArray();
        }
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
    public void CancelAfterPrefetchAndRevisitTheSlotOnAnotherRequest()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, active: 1);
            using var file = new Gguf(path);
            using var model = new TransformerModel(file, cuda: new CudaOptions(WeightLimit: 18 * 1024,
                Placement: CudaPlacement.Prefetch, Graphs: true));
            using var reference = new TransformerModel(file);
            var gpu = model.Cuda!;
            var swaps = 0;
            foreach (var prompt in new[] { "CC", "BB", "AA", "CC" })
            {
                var session = model.CreateSession(prompt, 48);
                session.Prefill(default);
                for (var i = 0; i <= 4; i++)
                    session.Decode(default);
                Assert.Equal(++swaps, gpu.Stats.ExpertReplacements);
                Assert.Throws<OperationCanceledException>(() => session.Decode(new CancellationToken(true)));

                // An abandoned prediction still owns its GPU slot. The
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
