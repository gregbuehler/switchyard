using System.Text.Json;

namespace Switchyard.Tests;

public sealed class PlacementTests : IDisposable
{
    private readonly DirectoryInfo temp = Directory.CreateTempSubdirectory("switchyard-placement-");
    private string Model => Path.Combine(temp.FullName, "fixture.gguf");
    private string Routes => Path.Combine(temp.FullName, "routes.json");
    public void Dispose() => temp.Delete(recursive: true);

    [Fact]
    public void CostProfileMatchesCpuAndRoutesAndEveryEncoding()
    {
        MoeFixture.Write(Model, layers: new([12, 14]));
        using var file = new Gguf(Model);
        var config = new ModelConfig(file);
        var trace = RoutingTrace.Create(file, config, LayerPlan.Create(2));
        var cpu = new CpuOptions();
        var profile = new ExpertCosts(1, trace.RouterDigest, trace.TopK, cpu.ToString(), "test", 0,
            [new(12, 12, 12, 40, 20), new(14, 14, 14, 100, 20)]);
        profile.Save(Routes);
        Assert.Equal([10.0, 40.0], ExpertCosts.Load(Routes).Resolve(file, trace, cpu, 0));
        foreach (var invalid in new[] { profile with { TopK = 7 }, profile with { RouterDigest = "x" },
            profile with { Cpu = "" }, profile with { Formats = [profile.Formats[0]] },
            profile with { Formats = [..profile.Formats, profile.Formats[0]] } })
            Assert.Throws<InvalidDataException>(() => invalid.Resolve(file, trace, cpu, 0));
        Assert.Throws<ArgumentException>(() => Options.Parse(["plan", "m", "--cuda-placement", "cost"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "m", "--measure-costs", "x"]));
    }

    [Fact]
    public void CostPlacementAndExchangesUseBenefitPerByte()
    {
        var trace = new RoutingTrace(1, "r", [0, 1], 3, 1, [[10, 9, 1], [11, 7, 2]]);
        var options = new CudaOptions(Placement: CudaPlacement.Cost, Calibration: trace, SavingsUs: [1, 4]);
        var ordered = CudaPlacementPlanner.Order(options, trace.Layers, 3, [100, 200]);
        Assert.Equal([(1, 0), (0, 0), (1, 1), (0, 1)], ordered[..4]);
        var tracker = new RollingRouting(2, 3, [0.01, 0.02]);
        for (var i = 0; i < RollingRouting.Interval; i++)
        {
            tracker.Observe(0, [new(1, 1)]);
            tracker.Observe(1, [new(i < 12 ? 1 : 2, 1)]);
            var moves = tracker.Advance((_, id) => id == 0, [100, 200]);
            if (i + 1 == RollingRouting.Interval)
                Assert.Equal(1, moves[0].Layer);
        }
    }

    [Fact]
    public void CpuCalibrationCountsOnlyTimedWorkAndPlansWithoutDriver()
    {
        MoeFixture.Write(Model);
        var options = Options.Parse(["bench", Model, "ABCCBA", "--save-routes", Routes,
            "--max-tokens", "1", "--runs", "2", "--profile"]);
        Assert.Null(options.Cuda);
        Benchmark.Run(Model, options);
        using var file = new Gguf(Model);
        var identity = RoutingTrace.Create(file, new ModelConfig(file), LayerPlan.Create(1));
        var trace = identity.Load(Routes);
        Assert.Equal([12L, 8, 4], trace.Counts.Single());
        Assert.Equal(24, trace.Selections);
        Assert.DoesNotContain("ABCCBA", File.ReadAllText(Routes));
        Assert.Throws<IOException>(() => trace.Save(Routes));
        var test = Path.Combine(temp.FullName, "eval.json");
        Benchmark.Run(Model, Options.Parse(["bench", Model, "CC", "--save-routes", test,
            "--max-tokens", "1", "--runs", "1"]));
        Assert.Equal([2L, 0, 2], identity.Load(test).Counts.Single());
        Benchmark.Run(Model, Options.Parse(["plan", Model, "--cuda-placement", "frequency",
            "--cuda-routes", Routes, "--cuda-mib", "1", "--eval-routes", test]));
    }

    [Fact]
    public void OnlyFreshPromptPositionsAndDecodeEnterCalibration()
    {
        MoeFixture.Write(Model);
        var noWork = Options.Parse(["bench", Model, "ABC", "--prompt-cache", "16",
            "--save-routes", Routes, "--max-tokens", "1", "--runs", "1"]);
        Assert.Throws<InvalidDataException>(() => Benchmark.Run(Model, noWork));
        Assert.False(File.Exists(Routes));
        var decode = Options.Parse(["bench", Model, "ABC", "--prompt-cache", "16",
            "--save-routes", Routes, "--max-tokens", "3", "--runs", "1"]);
        Benchmark.Run(Model, decode);
        using var file = new Gguf(Model);
        var trace = RoutingTrace.Create(file, new ModelConfig(file), LayerPlan.Create(1)).Load(Routes);
        Assert.Equal(4, trace.Selections);
    }

    [Fact]
    public void ChatCalibrationSkipsWarmup()
    {
        MoeFixture.Write(Model, generated: ["OK"]);
        var tasks = Path.Combine(temp.FullName, "tasks.json");
        var report = Path.Combine(temp.FullName, "report.json");
        File.WriteAllText(tasks, """[{"prompt":"Secret task.","expected":"OK"}]""");
        Benchmark.Run(Model, Options.Parse(["bench", Model, "--save-routes", Routes, "--tasks", tasks,
            "--effort", "none", "--report", report, "--max-tokens", "1"]));
        using var file = new Gguf(Model);
        var trace = RoutingTrace.Create(file, new ModelConfig(file), LayerPlan.Create(1)).Load(Routes);
        using var json = JsonDocument.Parse(File.ReadAllText(report));
        var attempt = json.RootElement.GetProperty("modes")[0].GetProperty("attempts")[0];
        Assert.Equal(2 * attempt.GetProperty("prompt").GetInt32(), trace.Selections);
        Assert.DoesNotContain("Secret task", File.ReadAllText(Routes));
    }

    [Fact]
    public void CalibrationRejectsIncompatibleOrInvalidData()
    {
        MoeFixture.Write(Model);
        using var file = new Gguf(Model);
        var config = new ModelConfig(file);
        var identity = RoutingTrace.Create(file, config, LayerPlan.Create(1));
        var trace = identity with { Counts = [[2, 2, 0]] };
        foreach (var bad in new[]
        {
            trace with { Version = 0 }, trace with { RouterDigest = "wrong" }, trace with { Layers = [1] },
            trace with { ExpertCount = 4 }, trace with { TopK = 1 }, trace with { Counts = [[2, 2]] },
            trace with { Counts = [[0, 0, 0]] }, trace with { Counts = [[2, 0, 0]] },
            trace with { Counts = [[-1, 1, 2]] }, trace with { Counts = [[1, 1, 1]] },
            trace with { Counts = [[long.MaxValue, 1, 0]] }
        })
        {
            File.WriteAllText(Routes, JsonSerializer.Serialize(bad, JsonSerializerOptions.Web));
            Assert.Throws<InvalidDataException>(() => identity.Load(Routes));
        }
        File.WriteAllText(Routes, """{"version":1,"version":1}""");
        Assert.Throws<JsonException>(() => identity.Load(Routes));
        Assert.Throws<ArgumentException>(() => RoutingTrace.Create(file, config, LayerPlan.Create(1, loop: "0-0")));
    }

    [Fact]
    public void PlacementIsDeterministicAndUsesOriginalLayerIds()
    {
        int[] layers = [1, 3];
        var trace = new RoutingTrace(1, "test", layers, 3, 1, [[50, 49, 1], [35, 31, 34]]);
        (int, int)[] Order(CudaPlacement policy, long[]? bytes = null) =>
            CudaPlacementPlanner.Order(new CudaOptions(Placement: policy, Calibration: trace), layers, 3, bytes);
        Assert.Equal([(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)], Order(CudaPlacement.RoundRobin));
        Assert.Equal([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)], Order(CudaPlacement.Contiguous));
        Assert.Equal([(0, 0), (0, 1), (1, 0), (1, 2), (1, 1), (0, 2)], Order(CudaPlacement.Frequency));
        Assert.Equal([(0, 0), (1, 0), (0, 1), (1, 2), (1, 1), (0, 2)], Order(CudaPlacement.Balanced));
        Assert.Equal((1, 0), Order(CudaPlacement.Frequency, [1024, 256])[0]);
        Assert.Equal(Order(CudaPlacement.Frequency), Order(CudaPlacement.Adaptive));
        Assert.Equal(Order(CudaPlacement.RoundRobin), CudaPlacementPlanner.Order(
            new CudaOptions(Placement: CudaPlacement.Adaptive), layers, 3));
        var calibrated = new CudaOptions(Placement: CudaPlacement.Balanced, Calibration: trace);
        Assert.Throws<InvalidDataException>(() => CudaPlacementPlanner.Order(calibrated, [0, 1], 3));
        var uniform = trace with { Counts = [[1, 1, 1], [1, 1, 1]] };
        foreach (var policy in new[] { CudaPlacement.Balanced, CudaPlacement.Frequency })
            Assert.Equal(Order(CudaPlacement.RoundRobin), CudaPlacementPlanner.Order(
                new CudaOptions(Placement: policy, Calibration: uniform), layers, 3));
    }

    [Theory]
    [InlineData(true, 3840)]
    [InlineData(false, 12288)]
    public void PreviewAlignsEachMatrixAndMeasuresHeldOutCoverage(bool packed, long expertBytes)
    {
        MoeFixture.Write(Model);
        using var file = new Gguf(Model);
        var config = new ModelConfig(file);
        var plan = LayerPlan.Create(1);
        var trace = RoutingTrace.Create(file, config, plan) with { Counts = [[2, 1, 3]] };
        var test = trace with { Counts = [[3, 3, 0]] };
        CudaPlacementPreview Preview(long cap, CudaPlacement policy = CudaPlacement.Frequency) =>
            CudaPlacementPreview.Create(file, config, plan, new CpuOptions(packed: packed),
                new CudaOptions(WeightLimit: cap, Placement: policy, Calibration: trace));
        var full = Preview(1 << 20);
        Assert.Equal(3 * expertBytes, full.ExpertBytes);
        var cap = full.SharedBytes + expertBytes;
        Assert.Empty(Preview(cap - 1).Resident);
        var one = Preview(cap);
        Assert.Equal((0, 2), Assert.Single(one.Resident));
        Assert.Equal(3, one.Covered(trace));
        Assert.Equal(0, one.Covered(test));
        Assert.Equal(3, Preview(cap, CudaPlacement.RoundRobin).Covered(test));
    }

    [Fact]
    public void AdaptiveScoresWeightRequestsEquallyAndDiscardAbortedWork()
    {
        var tracking = new AdaptiveRouting([2], 3);
        tracking.Observe(2, 0, [new ExpertChoice(2, 1)]);
        Assert.Null(tracking.EndRequest(completed: false));
        Assert.Null(tracking.EndRequest());
        for (var i = 0; i < 10; i++)
            tracking.Observe(2, i, [new ExpertChoice(0, 1)]);
        var first = tracking.EndRequest()!;
        tracking.Observe(2, 0, [new ExpertChoice(1, 1)]);
        var second = tracking.EndRequest()!;
        Assert.Equal([1_000_000L, 0, 0], first.Counts.Single());
        Assert.Equal([500_000L, 500_000, 0], second.Counts.Single());
        var next = new AdaptiveRouting([2], 3, second);
        next.Observe(2, 0, [new ExpertChoice(1, 1)]);
        Assert.Equal([250_000L, 750_000, 0], next.EndRequest()!.Counts.Single());
        Assert.Throws<InvalidDataException>(() => second.Save(Routes));
    }

    [Fact]
    public void PlacementCliRequiresCalibrationOnlyWhereUseful()
    {
        Assert.Equal(CudaPlacement.RoundRobin, Options.Parse(["run", "m", "--cuda"]).Cuda!.Placement);
        var cuda = Options.Parse(["bench", "m", "--tasks", "tasks", "--cuda-graphs", "--profile",
            "--cuda-routes", Routes, "--cuda-placement", "balanced", "--cuda-mib", "12"]).Cuda!;
        Assert.True(cuda.Graphs);
        Assert.Equal(12L << 20, cuda.WeightLimit);
        Assert.Equal(CudaPlacement.Balanced, cuda.Placement);
        Assert.Equal(CudaPlacement.Adaptive, Options.Parse(["serve", "m", "--cuda-placement", "adaptive"]).Cuda!.Placement);
        Assert.Throws<ArgumentException>(() => Options.Parse(["plan", "m", "--cuda-placement", "unknown"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "m", "--cuda-placement", "frequency"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["plan", "m", "--cuda-routes", Routes]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["plan", "m", "--eval-routes", Routes]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", "m", "--save-routes", Routes]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "m", "--remote", "z", "--cuda-graphs"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "m", "--metal-output", "--cuda-graphs"]));
    }
}
