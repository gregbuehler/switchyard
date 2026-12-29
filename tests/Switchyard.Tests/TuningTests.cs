using System.Text.Json;

namespace Switchyard.Tests;

public sealed class TuningTests : IDisposable
{
    private readonly DirectoryInfo temp = Directory.CreateTempSubdirectory("switchyard-tune-");
    private string Model => Path.Combine(temp.FullName, "probe.gguf");
    public void Dispose() => temp.Delete(recursive: true);

    [Fact]
    public void LocalTuningIsExplicitAndUsesTheSameBackendOnReplay()
    {
        var defaults = Options.Parse(["tune", Model]);
        Assert.Equal(3, defaults.Runs);
        Assert.Equal(16, defaults.Limit);
        Assert.False(Options.Parse(["run", Model]).Tuned);
        var trial = Options.Parse(["tune", Model, "A", "--cuda-mib", "128", "--cuda-device", "2",
            "--cuda-graphs", "--cuda-placement", "contiguous", "--runs", "1", "--max-tokens", "2"]);
        Assert.Equal("A", trial.Prompt);
        Assert.Equal(1, trial.Runs);
        Assert.Equal(2, trial.Limit);
        foreach (var command in new[] { "bench", "run", "plan", "serve" })
        {
            var reuse = Options.Parse([command, Model, "--tuned", "--cuda-mib", "128", "--cuda-device", "2",
                "--cuda-graphs", "--cuda-placement", "contiguous"]);
            Assert.True(reuse.Tuned);
            Assert.Equal(trial.Cuda, reuse.Cuda);
        }
        Assert.Throws<ArgumentException>(() => Options.Parse(["tune"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["tune", Model, "--runs", "0"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["tune", Model, "--cuda"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["tune", Model, "--cuda-mib", "64", "--cuda-placement", "rolling"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", Model, "--remote", "x", "--tuned"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", Model, "--tuned", "--threads", "1"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", Model, "--tuned", "--kv-cache", "q8"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["plan", Model, "--tuned", "--skip-layers", "1"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", Model, "--tuned", "--metal-output"]));
    }

    [Fact]
    public void TimesRealMoEInferenceWithoutPersistingTextAndReusesMeasurements()
    {
        MoeFixture.Write(Model);
        const string prompt = "Synthetic secret omitted from timing profiles. ABC";
        var options = Options.Parse(["tune", Model, prompt, "--runs", "1", "--max-tokens", "2"]);
        var profile = TransformerModel.Tune(Model, options, temp.FullName);
        var path = Assert.Single(Directory.GetFiles(temp.FullName, "*.json"));
        var json = File.ReadAllText(path);
        Assert.DoesNotContain(prompt, json);
        Assert.DoesNotContain(Model, json);
        Assert.Equal(prompt.Length, profile.PromptTokens);
        Assert.Equal(2, profile.OutputTokens);
        Assert.Contains(profile.Trials, t => t.BatchSize == 8 && !t.Quantize);
        Assert.Contains(profile.Trials, t => t.BatchSize == 64 && !t.Quantize);
        Assert.DoesNotContain(profile.Trials, t => t.BatchSize == 128);
        Assert.All(profile.Trials, t => Assert.True(t.FirstMs > 0 && t.TotalMs >= t.FirstMs));
        if (new CpuOptions().InterleaveRows == new CpuOptions(quantize: true).InterleaveRows)
            Assert.Contains(profile.Trials, t => t.Quantize);
        var restored = TuningProfile.Load(temp.FullName, TuningKey.Create(Model, null));
        Assert.Equal(profile.Trials, restored.Trials);
        var run = Options.Parse(["run", Model, "--tuned"]);
        run.ApplyTuning(restored);
        Assert.False(run.Cpu.Quantize);
        var best = restored.Trials.Where(t => t.Matched && !t.Quantize).MinBy(t => t.TotalMs)!;
        Assert.Equal((best.Threads, best.BatchSize), (run.Cpu.Threads, run.Cpu.BatchSize));
        using var file = new Gguf(Model);
        using var model = new TransformerModel(file, cpu: run.Cpu);
        var session = model.CreateSession(prompt, 2);
        session.Prefill(default);
        Assert.InRange(session.Decode(default).Id, 0, model.Tokenizer.Count - 1);
    }

    [Fact]
    public void LongCpuPromptsMeasureLargeBatchesAndOnlySelectMatchingOutput()
    {
        MoeFixture.Write(Model);
        var prompt = string.Concat(Enumerable.Repeat("ABC", 45));
        var options = Options.Parse(["tune", Model, prompt, "--runs", "1", "--max-tokens", "3"]);
        var profile = TransformerModel.Tune(Model, options, temp.FullName);
        var saved = TuningProfile.Load(temp.FullName, profile.Key);
        var large = Assert.Single(saved.Trials, t => t.BatchSize == 128 && !t.Quantize);
        Assert.True(large.Matched);
        var baseline = saved.Trials[0] with { TotalMs = 12, FirstMs = 10 };
        large = large with { TotalMs = 6, FirstMs = 4 };
        var faster = saved with { Trials = [baseline, large] };
        Assert.Equal(128, faster.Select(false).BatchSize);
        var mismatch = faster with { Trials = [baseline, large with { Matched = false }] };
        Assert.Equal(32, mismatch.Select(false).BatchSize);
        Assert.Throws<InvalidDataException>(() => (faster with { PromptTokens = 64 }).Save(temp.FullName));
    }

    [Fact]
    public void RejectsTamperingAndKeysByWeightsHardwareAndDeviceBudget()
    {
        using (var output = File.Create(Model))
            TestModel.Write(output);
        var profile = TransformerModel.Tune(Model, Options.Parse(["tune", Model, "--runs", "1"]), temp.FullName);
        Assert.All(profile.Trials, t => Assert.False(t.Quantize));
        Assert.Throws<InvalidDataException>(() => profile.Select(true));
        var key = profile.Key;
        Assert.Equal(typeof(TransformerModel).Module.ModuleVersionId, key.Build);
        var previousBuild = key with { Build = Guid.NewGuid() };
        Assert.NotEqual(TuningProfile.Location(temp.FullName, key), TuningProfile.Location(temp.FullName, previousBuild));
        Assert.NotEqual(key, TuningKey.Create(Model, new CudaOptions(WeightLimit: 1L << 20)));
        Assert.NotEqual(TuningKey.Create(Model, new CudaOptions(WeightLimit: 1L << 20)),
            TuningKey.Create(Model, new CudaOptions(WeightLimit: 2L << 20)));
        var copy = Model + ".copy";
        File.Copy(Model, copy);
        Assert.Equal(key, TuningKey.Create(copy, null));
        using (var output = File.Create(Model))
            TestModel.Write(output, mismatch: 0);
        Assert.Throws<FileNotFoundException>(() => TuningProfile.Load(temp.FullName, TuningKey.Create(Model, null)));
        var path = TuningProfile.Location(temp.FullName, key);
        var baseline = profile.Trials[0];
        foreach (var invalid in new[]
        {
            profile with { Key = key with { Cpu = "other CPU" } },
            profile with { Key = previousBuild },
            profile with { Key = key with { Version = 1 } },
            profile with { Residency = new("unexpected", 256, 4096, 1, 0) },
            profile with { Trials = [baseline with { Threads = 0 }] },
            profile with { Trials = [baseline with { TotalMs = -1 }] },
            profile with { Trials = [baseline with { Matched = false }] },
            profile with { Trials = [baseline, baseline] }
        })
        {
            File.WriteAllText(path, JsonSerializer.Serialize(invalid, JsonSerializerOptions.Web));
            Assert.Throws<InvalidDataException>(() => TuningProfile.Load(temp.FullName, key));
        }
        File.WriteAllText(path, """{"runs":1,"runs":1}""");
        Assert.Throws<JsonException>(() => TuningProfile.Load(temp.FullName, key));
        profile.Save(temp.FullName);
        Assert.Equal(profile.Trials, TuningProfile.Load(temp.FullName, key).Trials);
        Assert.Empty(Directory.GetFiles(temp.FullName, "*.tmp"));
    }

    [Fact]
    public void TunedCudaRequiresTheMeasuredDeviceAndAllocation()
    {
        MoeFixture.Write(Model);
        var options = Options.Parse(["bench", Model, "--tuned", "--cuda-mib", "100", "--cuda-graphs"]);
        var key = TuningKey.Create(Model, options.Cuda);
        Assert.NotEqual(key, TuningKey.Create(Model, options.Cuda! with { Device = 1 }));
        Assert.NotEqual(key, TuningKey.Create(Model, options.Cuda! with { Graphs = false }));
        Assert.NotEqual(key, TuningKey.Create(Model, options.Cuda! with { Placement = CudaPlacement.Contiguous }));
        var measured = new TuningResidency("sample GPU", 51200, 1024, 15, 2);
        var cpu = new CpuOptions();
        var profile = new TuningProfile(key, measured, 1, 8, 4,
            [new(cpu.Threads, cpu.BatchSize, false, 2, 4, true)]);
        profile.Save(temp.FullName);
        options.ApplyTuning(TuningProfile.Load(temp.FullName, key));
        var expected = options.Cuda!.ExpectedResidency!;
        Assert.Equal(measured, expected);
        expected.RequireMatch(measured with { });
        foreach (var changed in new[]
        {
            measured with { Device = "other GPU" }, measured with { WeightBytes = 50944 },
            measured with { WorkspaceBytes = 512 }, measured with { Projections = 12 },
            measured with { Experts = 1 }
        })
            Assert.Throws<InvalidDataException>(() => expected.RequireMatch(changed));
        Assert.Throws<InvalidDataException>(() => (profile with { Residency = null }).Save(temp.FullName));
        Assert.Throws<InvalidDataException>(() => (profile with
        {
            Residency = measured with { WeightBytes = 101L << 20 }
        }).Save(temp.FullName));
    }

    private sealed class CudaTuningFactAttribute : FactAttribute
    {
        public CudaTuningFactAttribute()
        {
            if (Environment.GetEnvironmentVariable("SWITCHYARD_TEST_CUDA") != "1")
                Skip = "Set SWITCHYARD_TEST_CUDA=1 on a CUDA host.";
        }
    }

    [CudaTuningFact]
    public void ModelLoadChecksMeasuredResidencyBeforeUsingTunedCuda()
    {
        MoeFixture.Write(Model);
        var trial = Options.Parse(["tune", Model, "ABC", "--cuda-mib", "1", "--max-tokens", "2", "--runs", "1"]);
        var profile = TransformerModel.Tune(Model, trial, temp.FullName);
        var run = Options.Parse(["run", Model, "--tuned", "--cuda-mib", "1"]);
        run.ApplyTuning(TuningProfile.Load(temp.FullName, TuningKey.Create(Model, run.Cuda)));
        using var file = new Gguf(Model);
        using (var model = new TransformerModel(file, cpu: run.Cpu, cuda: run.Cuda))
            Assert.Equal(profile.Residency, model.Cuda!.Residency);

        // Keep the same model and card but reduce the allocation below the original cap.
        var constrained = run.Cuda! with { WeightLimit = profile.Residency!.WeightBytes - 256 };
        Assert.Throws<InvalidDataException>(() => new TransformerModel(file, cpu: run.Cpu, cuda: constrained));
    }

    [CudaTuningFact]
    public void ActivationTrialsUseSeparateCapturedGraphsOnSharedWeights()
    {
        const int width = 512, rows = 13;
        using var gpu = new CudaBackend(new(Graphs: true), width + rows);
        var matrix = CudaProbe.Matrix(8, width, rows);
        var reference = CudaProbe.Matrix(8, width, rows);
        gpu.Reserve(false, matrix);
        gpu.Upload();
        using var team = new CpuWorkers(1);
        var input = Enumerable.Range(0, width).Select(i => MathF.Sin(0.31f * i)).ToArray();
        var expected = new float[rows];
        var actual = new float[rows];
        foreach (var (quantize, replays) in new[] { (false, 0L), (true, 0L), (true, 1L), (false, 2L) })
        {
            var matvec = new CpuMatVec(new CpuOptions(threads: 1, quantize: quantize), width, team);
            matvec.Multiply(input, matrix, actual);
            matvec.Multiply(input, reference, expected);
            Assert.Equal(replays, gpu.Stats.GraphReplays);
            for (var i = 0; i < rows; i++)
                Assert.InRange(Math.Abs(actual[i] - expected[i]), 0, 0.0001f * Math.Max(1f, Math.Abs(expected[i])));
        }
    }

    [Fact]
    public void FastMismatchesAndImplicitApproximationCannotWin()
    {
        MoeFixture.Write(Model);
        var key = TuningKey.Create(Model, null);
        var profile = new TuningProfile(key, null, 1, 64, 8,
            [new(1, 8, false, 1, 2, false), new(1, 32, false, 2, 4, true), new(1, 64, true, 1, 1.5, true)]);
        Assert.Equal(32, profile.Select(false).BatchSize);
        var q8 = Options.Parse(["serve", Model, "--tuned", "--activations", "q8"]);
        q8.ApplyTuning(profile);
        Assert.True(q8.Cpu.Quantize);
        Assert.Equal(64, q8.Cpu.BatchSize);
        Assert.Throws<InvalidDataException>(() => (profile with { Trials = [new(1, 32, true, 1, 2, false)] }).Select(true));
    }
}

public sealed class LocalOptionsTests
{
    [Fact]
    public void AdmissionQueueDefaultsToImmediateRejection()
    {
        Assert.Equal(0, Options.Parse(["serve", "m"]).QueueSize);
        Assert.Equal(128, Options.Parse(["serve", "m", "--queue-size", "128"]).QueueSize);
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", "m", "--queue-size", "-1"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", "m", "--queue-size", "129"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "m", "--queue-size", "1"]));
    }

    [Fact]
    public void JsonSchemaEnablesOnlyDirectLocalChat()
    {
        var options = Options.Parse(["run", "m", "--json-schema", "shape.json"]);
        Assert.True(options.Chat);
        Assert.Equal("shape.json", options.JsonSchema);
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "m", "--json-schema", "file", "--remote", "x"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "m", "--json-schema", "file", "--format", "integer"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "m", "--json-schema", "file", "--effort", "low"]));
    }
}
