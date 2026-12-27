namespace Switchyard.Tests;

public class PlanTests
{
    [Fact]
    public void BenchmarkDefaultsToQwenWithoutChangingRunOrExplicitModels()
    {
        Assert.Null(Options.Parse(["bench"]).Model);
        Assert.Null(Options.Parse(["bench", "--skip-layers", "2"]).Model);
        Assert.Equal("Qwen3-0.6B-Q8_0", ModelLibrary.ChooseBenchmark(["another", "Qwen3-0.6B-Q8_0"]));
        Assert.Equal("another", ModelLibrary.ChooseBenchmark(["another"]));
        Assert.Equal("another", Options.Parse(["bench", "another"]).Model);
        Assert.Null(Options.Parse(["run"]).Model);
    }

    [Fact]
    public void SkipRetainsOriginalLayerIds()
    {
        var plan = LayerPlan.Create(6, skip: "1,3");
        Assert.Equal([0, 2, 4, 5], plan.Layers);
        Assert.Equal(4, plan.Steps);
    }

    [Fact]
    public void LoopUsesInclusiveIdsAndTotalPasses()
    {
        var plan = LayerPlan.Create(6, loop: "2-3", iterations: 3);
        Assert.Equal(6, plan.Layers.Length);
        Assert.Equal(10, plan.Steps);
    }

    [Theory]
    [InlineData("0,1,2", null, null)]
    [InlineData("0,0", null, null)]
    [InlineData("0", "1-2", null)]
    [InlineData("-1", null, null)]
    [InlineData(null, "2-1", null)]
    [InlineData(null, "0-3", null)]
    [InlineData(null, "0-1", 1)]
    [InlineData(null, null, 3)]
    public void InvalidSchedule(string? skip, string? loop, int? iterations) =>
        Assert.Throws<ArgumentException>(() => LayerPlan.Create(3, skip, loop, iterations));

    [Theory]
    [InlineData("run")]
    [InlineData("serve")]
    public void LayerExperimentsAreIsolatedFromServing(string command)
    {
        Assert.Throws<ArgumentException>(() => Options.Parse([command, "model", "--skip-layers", "0"]));
        Assert.Throws<ArgumentException>(() => Options.Parse([command, "model", "--loop-layers", "0-2"]));
    }

    [Fact]
    public void OneShotAndInteractiveOptions()
    {
        var args = Options.Parse(["run", "model", "--max-tokens", "4", "--", "--prompt"]);
        Assert.Equal("model", args.Model);
        Assert.Equal("--prompt", args.Prompt);
        Assert.Equal(4, args.Limit);
        Assert.Null(Options.Parse(["run", "model"]).Prompt);
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--max-tokens", "0"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--port", "1"]));
    }

    [Fact]
    public void NamedServiceRootsAreExplicit()
    {
        var directory = Directory.CreateTempSubdirectory();
        try
        {
            var remotes = new Remotes(directory.FullName);
            remotes.Configure(["add", "my-server", "https://host.example/service"]);
            remotes.Configure(["add", "desktop.local", "ssh+http://worker@desktop.local:8080"]);
            var saved = new Remotes(directory.FullName);
            Assert.Equal("ssh+http://worker@desktop.local:8080/", saved.Resolve("desktop.local").AbsoluteUri);
            foreach (var invalid in new[] { "ssh+http://name:password@host:8080", "ssh+http://-option:8080",
                         "ssh+http://user@host:8080/path", "ssh+http://host", "ssh+http://host:8080?x=1" })
                Assert.Throws<ArgumentException>(() => saved.Resolve(invalid));
            Assert.Equal("https://host.example/service/v1/models", new Uri(saved.Resolve("my-server"), "v1/models").AbsoluteUri);
            Assert.Throws<ArgumentException>(() => saved.Resolve("https://user:pass@host.example"));
            saved.Configure(["remove", "my-server"]);
            Assert.Throws<ArgumentException>(() => saved.Resolve("my-server"));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }
}
