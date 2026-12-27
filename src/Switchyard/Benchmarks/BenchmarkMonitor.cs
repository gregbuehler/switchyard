using Microsoft.AspNetCore.Builder;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;

namespace Switchyard;

// Only the status route is published. A benchmark owns its inference slot
// and never admits a second request into the measured model.
internal sealed class BenchmarkMonitor : IDisposable
{
    private readonly WebApplication app;
    private readonly ActivitySnapshot activity;
    private volatile string step = "opening model";
    private volatile TransformerModel? loaded;
    private volatile string name;

    public BenchmarkMonitor(string model, int port)
    {
        name = model;
        activity = new ActivitySnapshot(model, 0);
        var builder = Service.Loopback(port);
        builder.Services.AddHostedService(_ => activity);
        builder.Services.AddSingleton<IHostLifetime, BenchmarkLifetime>();
        app = builder.Build();
        app.MapGet("/switchyard/v1/status", Read);
        try
        {
            app.StartAsync().GetAwaiter().GetResult();
            Console.Error.WriteLine($"Monitoring benchmark at {Address}");
        }
        catch
        {
            app.DisposeAsync().AsTask().GetAwaiter().GetResult();
            throw;
        }
    }

    // Leave console signals to the CLI. Kestrel never owns the benchmark lifetime.
    private sealed class BenchmarkLifetime : IHostLifetime
    {
        public Task WaitForStartAsync(CancellationToken token) => Task.CompletedTask;
        public Task StopAsync(CancellationToken token) => Task.CompletedTask;
    }

    public string Address => app.Urls.Single();
    public void Step(string description) => step = description;
    public void Load(string target)
    {
        name = target;
        step = "loading weights";
    }
    public void Attach(TransformerModel model) => loaded = model;

    public void Prefill(int tokens)
    {
        activity.End();
        activity.TryBegin();
        activity.Prefill(tokens);
    }

    public void Decoded(TransformerModel.Session session) =>
        activity.Decoded(session.CompletionTokens, session.CachedTokens);

    private ServiceStatus Read()
    {
        var model = loaded;
        var status = activity.Read();
        return status with
        {
            Model = name,
            ContextLength = model?.ContextLength ?? 0,
            Phase = status.Phase == "idle" ? "benchmark" : status.Phase,
            CpuSettings = model?.Cpu.ToString(),
            Cuda = model?.Cuda?.Stats,
            Benchmark = step
        };
    }

    public void Dispose()
    {
        try { app.StopAsync().GetAwaiter().GetResult(); }
        finally { app.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
    }
}
