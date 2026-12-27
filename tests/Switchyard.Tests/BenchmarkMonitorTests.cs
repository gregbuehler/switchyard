using System.Net;
using System.Net.Http.Json;

namespace Switchyard.Tests;

public class BenchmarkMonitorTests
{
    [Fact]
    public async Task MonitorShowsProgressWithoutServingInference()
    {
        using var monitor = new BenchmarkMonitor("example", 0);
        using var client = new HttpClient { BaseAddress = new Uri(monitor.Address) };
        Assert.True(IPAddress.IsLoopback(IPAddress.Parse(client.BaseAddress.Host)));
        using var inference = await client.PostAsJsonAsync("v1/chat/completions", new { });
        Assert.Equal(HttpStatusCode.NotFound, inference.StatusCode);
        monitor.Load("test-mix");
        monitor.Step("sensitivity 3/4");
        var snapshot = await client.GetFromJsonAsync<ServiceStatus>("switchyard/v1/status");
        Assert.Equal("test-mix", snapshot!.Model);
        Assert.Equal("benchmark", snapshot.Phase);
        Assert.Equal("sensitivity 3/4", snapshot.Benchmark);
        monitor.Step("run 1/2");
        monitor.Prefill(14);
        snapshot = await client.GetFromJsonAsync<ServiceStatus>("switchyard/v1/status");
        Assert.Equal("prefill", snapshot!.Phase);
        Assert.Equal(14, snapshot.PromptTokens);
    }

    [Fact]
    public void BenchmarkMonitoringIsOptIn()
    {
        var options = Options.Parse(["bench", "file", "--expert-sweep", "samples.json",
            "--expert-map", "map.json", "--monitor", "--port", "0"]);
        Assert.True(options.Monitor);
        Assert.Equal(0, options.Port);
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "file", "--port", "1234"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["plan", "file", "--monitor"]));
    }
}
