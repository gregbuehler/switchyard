namespace Switchyard.Tests;

public class MoePrefillTests : IDisposable
{
    private readonly string path = Path.GetTempFileName();
    public void Dispose() => File.Delete(path);

    private static readonly CpuOptions Cpu = new(threads: Math.Min(2, Environment.ProcessorCount), quantize: true, kvPrecision: KvPrecision.Float16, batchSize: 32);
    private static readonly CudaOptions Gpu = new(KvTokens: 512, WeightLimit: 64L << 20, Graphs: true)
    {
        TensorPrefill = true,
        MoeBatch = 128,
        MoeMinimum = 64
    };

    [Fact]
    public void LargeBatchIsIndependentOfTheRegularLaneCount()
    {
        string[] args = ["bench", "test.gguf", "--activations", "q8", "--kv-cache", "f16", "--batch-size", "32", "--cuda-kv", "4096"];
        var mode = Options.Parse([.. args, "--cuda-moe-min", "96", "--cuda-moe-prefill", "2048"]);
        Assert.Equal(32, mode.Cpu.BatchSize);
        Assert.Equal(2048, mode.Cuda!.MoeBatch);
        Assert.Equal(96, mode.Cuda.MoeMinimum);
        Assert.True(mode.Cuda.TensorPrefill);
        Assert.False(mode.Cuda.MoeHalf);
        var half = Options.Parse([.. args, "--cuda-moe-precision", "f16", "--cuda-moe-prefill", "4096"]);
        Assert.True(half.Cuda!.MoeHalf);
        Assert.Equal(32, half.Cpu.BatchSize);
        Assert.Throws<ArgumentException>(() => Options.Parse([.. args, "--cuda-moe-precision", "q8"]));
        Assert.Throws<ArgumentException>(() => Options.Parse([.. args, "--cuda-moe-prefill", "256", "--cuda-moe-precision", "f32"]));
        Assert.Throws<ArgumentException>(() => Options.Parse([.. args, "--cuda-moe-min", "64"]));
        Assert.Throws<ArgumentException>(() => Options.Parse([.. args, "--cuda-moe-prefill", "129"]));
        Assert.Throws<ArgumentException>(() => Options.Parse([.. args, "--cuda-moe-prefill", "128", "--cuda-moe-min", "256"]));
        Assert.Throws<ArgumentException>(() => Options.Parse([.. args, "--cuda-moe-prefill", "128", "--cuda-routing"]));
    }

    [Fact]
    public void PlanChargesBothBanksAndRequiresResidentAttentionAndQ4K()
    {
        MoeFixture.Write(path, context: 512, heads: 2, layers: new([12, 12]));
        using var file = new Gguf(path);
        var config = file.Config;
        var plan = LayerPlan.Create(2);
        MoeShape.ValidateWeights(file, config, plan);
        var shape = MoeShape.Create(Gpu, config, Cpu)!;
        Assert.Equal(3 * 3 * 256 * 144, shape.BankBytes);
        long reserved = CudaBackend.KvReservation(Gpu, config, plan, Cpu) + 2L * shape.BankBytes;
        var full = CudaPlacementPreview.Create(file, config, plan, Cpu, Gpu);
        var none = Gpu with { WeightLimit = reserved + full.SharedBytes };
        Assert.Empty(CudaPlacementPreview.Create(file, config, plan, Cpu, none).Resident);
        Assert.Throws<ArgumentException>(() => CudaPlacementPreview.Create(file, config, plan, Cpu,
            none with { WeightLimit = none.WeightLimit - 1 }));
        Assert.Throws<ArgumentException>(() => MoeShape.Create(Gpu with { KvExperts = true }, config, Cpu));
        Assert.Throws<ArgumentException>(() => MoeShape.Create(Gpu with { KvTokens = 127 }, config, Cpu));
    }

    [Fact]
    public void PlanOnlySharesTheVocabularyWhenItFitsAndIsResident()
    {
        MoeFixture.Write(path, context: 512, heads: 2, layers: new([12, 12]), extraTokens: 2500);
        using var file = new Gguf(path);
        var config = file.Config;
        var plan = LayerPlan.Create(config.Depth);
        var shape = MoeShape.Create(Gpu, config, Cpu)!;
        long reserved = 2L * shape.BankBytes;
        Assert.Equal(reserved, shape.ExtraBytes(reserved - 1, long.MaxValue));
        Assert.Equal(reserved, shape.ExtraBytes(reserved + 1, reserved + 1));
        Assert.Equal(0, shape.ExtraBytes(reserved, reserved));
        var full = CudaPlacementPreview.Create(file, config, plan, Cpu, Gpu);
        var limit = CudaBackend.KvReservation(Gpu, config, plan, Cpu) + full.SharedBytes + full.ExpertBytes;
        var tight = CudaPlacementPreview.Create(file, config, plan, Cpu, Gpu with { WeightLimit = limit });
        Assert.Equal(6, tight.Resident.Length);
    }

    [CudaTests.CudaFact]
    public void VocabularyIsRestoredBeforeDecodeAfterSuccessOrCancellation()
    {
        MoeFixture.Write(path, context: 512, heads: 2, layers: new([12, 12]), attention: true, extraTokens: 2500);
        using var file = new Gguf(path);
        var plan = LayerPlan.Create(file.Config.Depth);
        var shape = MoeShape.Create(Gpu, file.Config, Cpu)!;
        var shared = CudaPlacementPreview.Create(file, file.Config, plan, Cpu, Gpu).SharedBytes;
        var cap = shared + CudaBackend.KvReservation(Gpu, file.Config, plan, Cpu) + 3 * shape.MatrixBytes;
        using var model = new TransformerModel(file, cpu: Cpu, cuda: Gpu with { WeightLimit = cap });
        var gpu = model.Cuda!;
        Assert.True(gpu.Stats.MoeSharesOutput);
        Assert.Equal(1, gpu.Stats.Experts);
        float[] Sample()
        {
            var request = model.CreateSession("ABC", 1);
            request.Prefill(default);
            request.Decode(default);
            return request.LastLogits.ToArray();
        }
        var expected = Sample();
        Assert.Contains(expected, x => x != 0);
        var input = new string('A', 240);
        using var stop = new CancellationTokenSource();
        model.OnRoute = (layer, _, _) => { if (layer == 1) stop.Cancel(); };
        Assert.Throws<OperationCanceledException>(() => model.CreateSession(input, 1).Prefill(stop.Token));
        model.OnRoute = null;
        Assert.Equal(2L * shape.BankBytes, gpu.Stats.MoeRestoredBytes);
        Assert.Equal(expected, Sample());
        model.CreateSession(input, 1).Prefill(default);
        Assert.Equal(4L * shape.BankBytes, gpu.Stats.MoeRestoredBytes);
        Assert.Equal(expected, Sample());
    }

    [Fact]
    public void MixedQuantizationIsRejected()
    {
        MoeFixture.Write(path, context: 512, heads: 2, layers: new([12, 14]));
        using var file = new Gguf(path);
        Assert.Throws<ArgumentException>(() => MoeShape.ValidateWeights(file, file.Config, LayerPlan.Create(2)));
    }

    [Fact]
    public void BulkCommitKeepsEachHeadAndChecksBeforeWriting()
    {
        var prefix = new KvPrefix(new object(), [new([new KvCache(2, 6, KvPrecision.Float16, 2)], 2)]);
        var suffix = new KvCache(3, 6, KvPrecision.Float16, 2);
        var history = new KvHistory(suffix, prefix);
        var values = Enumerable.Range(0, 36).Select(i => (Half)(i - 13)).ToArray();
        history.CommitHalf(2, 3, 6, values);
        Assert.Throws<ArgumentException>(() => history.CommitHalf(1, 3, 6, values));
        Assert.Throws<ArgumentException>(() => history.CommitHalf(3, 3, 6, values));
        var invalid = values.ToArray();
        invalid[0] = Half.MaxValue;
        invalid[^1] = Half.NaN;
        Assert.Throws<InvalidDataException>(() => history.CommitHalf(2, 3, 6, invalid));
        invalid[1] = Half.NegativeInfinity;
        Assert.Throws<InvalidDataException>(() => history.CommitHalf(2, 3, 6, invalid));
        var copy = new Half[36];
        suffix.CopyInterleaved<Half>(0, copy);
        Assert.Equal(values, copy);
    }

    [CudaTests.CudaFact]
    public void CalibrationIsIsolatedAndOverridable()
    {
        MoeFixture.Write(path, context: 512, heads: 2, layers: new([12]), attention: true);
        using var file = new Gguf(path);
        using var model = new TransformerModel(file, cpu: Cpu, cuda: Gpu with { MoeMinimum = 0 });
        var stats = model.Cuda!.Stats;
        Assert.True(stats.MoeCalibrationMs > 0);
        Assert.InRange(stats.MoePrefillMinimum, 32, 129);
        Assert.Equal(0, stats.DeviceAssignments + stats.MoePrefillTokens + stats.AttentionTokens);
        model.CreateSession(new string('A', 128), 1).Prefill(default);
        Assert.Equal(128, model.Cuda.Stats.AttentionTokens);
    }

    [CudaTests.CudaFact]
    public void HalfProductsReduceActivationErrorAgainstExpandedWeights()
    {
        // Keep the active set fixed. Compare before vocabulary projection
        // so its Q8 rounding cannot hide an error in the streamed products.
        MoeFixture.Write(path, active: 3, context: 512, heads: 2, layers: new([12]), attention: true);
        using var file = new Gguf(path);
        using var reference = new TransformerModel(file, cpu: new CpuOptions(threads: 1, packed: false));
        using var integer = new TransformerModel(file, cpu: Cpu, cuda: Gpu);
        using var half = new TransformerModel(file, cpu: Cpu, cuda: Gpu with { MoeHalf = true });

        static float[] Activation(TransformerModel model, string prompt)
        {
            var cache = model.CreatePromptCache(256);
            Assert.NotNull(cache);
            model.CreateSession(prompt, 1).Prefill(default, cache);
            var restored = cache.Restore(model, null, model.Tokenizer.Encode(prompt, default), default);
            Assert.NotNull(restored);
            Assert.Equal(256, restored.Final.Length);
            return restored.Final.ToArray();
        }

        double energy = 0, integerError = 0, halfError = 0;
        var input = string.Concat(Enumerable.Repeat("ABC", 23));
        foreach (int length in new[] { 67, 68, 69 })
        {
            var expected = Activation(reference, input[..length]);
            var q8 = Activation(integer, input[..length]);
            var f16 = Activation(half, input[..length]);
            for (int i = 0; i < expected.Length; i++)
            {
                energy += expected[i] * expected[i];
                integerError += Math.Pow(q8[i] - expected[i], 2);
                halfError += Math.Pow(f16[i] - expected[i], 2);
            }
        }
        Assert.InRange(Math.Sqrt(halfError / energy), 0, 0.005);
        Assert.True(halfError < integerError, $"Squared errors FP16 {halfError}, Q8 {integerError}");
    }

    [CudaTests.CudaFact]
    public void PopularExpertsCanExceedTheTemporaryRowLimit()
    {
        CompareSplit(false);
        CompareSplit(true);
    }

    private void CompareSplit(bool half)
    {
        // All 16 experts together receive more than 16,384 assignments.
        // Split within the bank, then compare against two smaller batches.
        MoeFixture.Write(path, active: 16, experts: 16, context: 2048, heads: 2, layers: new([12, 12]), attention: true);
        using var file = new Gguf(path);
        var options = Gpu with { KvTokens = 2048, MoeBatch = 1088, MoeHalf = half };
        using var model = new TransformerModel(file, cpu: Cpu, cuda: options);
        using var split = new TransformerModel(file, cpu: Cpu, cuda: options with { MoeBatch = 544 });
        var input = string.Concat(Enumerable.Repeat("ABC", 353));
        var single = model.CreateSession(input, 1);
        var reference = split.CreateSession(input, 1);
        single.Prefill(default);
        reference.Prefill(default);
        Assert.Equal(2, model.Cuda!.Stats.MoePrefillGroups);
        Assert.Equal(4, split.Cuda!.Stats.MoePrefillGroups);
        Assert.Equal(reference.Decode(default), single.Decode(default));
        Assert.True(reference.LastLogits.SequenceEqual(single.LastLogits));
    }

    [CudaTests.CudaFact]
    public void StreamedExpertsReuseBanksAndRecoverAfterCancellation()
    {
        CompareBanks(false);
        CompareBanks(true);
    }

    private void CompareBanks(bool half)
    {
        const int ranks = 33;
        MoeFixture.Write(path, active: ranks, context: 512, heads: 2, experts: ranks, layers: new([12, 12]), attention: true);
        using var file = new Gguf(path);
        var plan = LayerPlan.Create(2);
        var shape = MoeShape.Create(Gpu, file.Config, Cpu)!;
        var shared = CudaPlacementPreview.Create(file, file.Config, plan, Cpu, Gpu).SharedBytes;
        var cap = shared + 2L * shape.BankBytes + CudaBackend.KvReservation(Gpu, file.Config, plan, Cpu)
            + 2 * 3 * shape.MatrixBytes;
        using var model = new TransformerModel(file, cpu: Cpu, cuda: Gpu with { WeightLimit = cap, MoeHalf = half });
        Assert.Equal(half ? "f16" : "q8", model.Cuda!.Stats.MoePrecision);
        using var ordered = new TransformerModel(file, cpu: Cpu, cuda: Gpu with { MoeBatch = 0, MoeMinimum = 0 });
        var gpu = model.Cuda!;
        Assert.Equal(2, gpu.Stats.Experts);
        Assert.Equal(0, gpu.Stats.MoeCalibrationMs);
        var input = string.Concat(Enumerable.Repeat("ABC", 100));
        using var stop = new CancellationTokenSource();
        model.OnRoute = (layer, _, _) => { if (layer == 1) stop.Cancel(); };
        Assert.Throws<OperationCanceledException>(() => model.CreateSession(input, 1).Prefill(stop.Token));
        model.OnRoute = null;
        var before = gpu.Stats;
        var cache = model.CreatePromptCache(512);
        var prefix = model.CreateSession(input[..97], 1);
        prefix.Prefill(default, cache);
        Assert.Equal(97, gpu.Stats.MoePrefillTokens - before.MoePrefillTokens);
        Assert.Equal(6, gpu.Stats.MoePrefillGroups - before.MoePrefillGroups);
        Assert.Equal(64L * 3 * shape.MatrixBytes, gpu.Stats.MoePrefillBytes - before.MoePrefillBytes);
        model.CreateSession(input[..32], 1).Prefill(default);
        Assert.Equal(97, gpu.Stats.MoePrefillTokens - before.MoePrefillTokens);
        var cached = model.CreateSession(input, 2);
        cached.Prefill(default, cache);
        Assert.Equal(97, cached.CachedTokens);
        var direct = model.CreateSession(input, 2);
        direct.Prefill(default);
        var reference = ordered.CreateSession(input, 2);
        reference.Prefill(default);
        Assert.Equal(input.Length * 2, gpu.Stats.MoePrefillTokens - before.MoePrefillTokens);
        Assert.Equal(direct.Decode(default), cached.Decode(default));
        reference.Decode(default);
        for (int i = 0; i < cached.LastLogits.Length; ++i)
        {
            Assert.InRange(Math.Abs(cached.LastLogits[i] - direct.LastLogits[i]), 0, 0.001f);
            Assert.InRange(Math.Abs(reference.LastLogits[i] - direct.LastLogits[i]), 0, 0.02f);
        }
    }
}
