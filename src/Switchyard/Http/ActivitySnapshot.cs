using System.Diagnostics;
using Microsoft.Extensions.Hosting;

namespace Switchyard;

internal sealed record ServiceStatus(Guid InstanceId, string Model, int ContextLength, string Phase,
    int PromptTokens, int CompletionTokens, double? FirstTokenMs, double? DecodeTokensPerSecond,
    long ResidentBytes, double? CpuPercent, DateTimeOffset SampledAt, int CachedTokens = 0,
    PromptCacheStats? PromptCache = null, CudaStats? Cuda = null, string? Benchmark = null, string? CpuSettings = null,
    int QueueCapacity = 0, int Queued = 0);

// The sampler reads process counters independently of request and observer frequency.
internal sealed class ActivitySnapshot(string model, int context) : BackgroundService
{
    private readonly Lock gate = new();
    private readonly Guid instance = Guid.NewGuid();
    private string phase = "idle";
    private int prompt, generated, cached;
    private long start, first, last, resident;
    private double? cpu;
    private DateTimeOffset sampledAt;

    public bool TryBegin()
    {
        lock (gate)
        {
            if (phase != "idle")
                return false;
            start = Stopwatch.GetTimestamp();
            first = last = 0;
            prompt = generated = cached = 0;
            phase = "tokenizing";
            return true;
        }
    }

    public void Prefill(int tokens)
    {
        lock (gate)
        {
            phase = "prefill";
            prompt = tokens;
        }
    }

    public void Decoded(int tokens, int cachedTokens = 0)
    {
        lock (gate)
        {
            phase = "decode";
            generated = tokens;
            cached = cachedTokens;
            last = Stopwatch.GetTimestamp();
            if (tokens == 1)
                first = last;
        }
    }

    public void End()
    {
        lock (gate)
            phase = "idle";
    }

    public ServiceStatus Read()
    {
        lock (gate)
            return new(instance, model, context, phase, prompt, generated,
                first > 0 ? Stopwatch.GetElapsedTime(start, first).TotalMilliseconds : null,
                last > first ? (generated - 1) / Stopwatch.GetElapsedTime(first, last).TotalSeconds : null,
                resident, cpu, sampledAt, cached);
    }

    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        using var process = Process.GetCurrentProcess();
        using var timer = new PeriodicTimer(TimeSpan.FromSeconds(1));
        var previousCpu = process.TotalProcessorTime;
        var previousTime = Stopwatch.GetTimestamp();
        do
        {
            process.Refresh();
            var currentCpu = process.TotalProcessorTime;
            var currentTime = Stopwatch.GetTimestamp();
            var elapsed = Stopwatch.GetElapsedTime(previousTime, currentTime);
            var bytes = process.WorkingSet64;
            lock (gate)
            {
                if (sampledAt != default)
                    cpu = (currentCpu - previousCpu).TotalSeconds / elapsed.TotalSeconds / Environment.ProcessorCount * 100;
                sampledAt = DateTimeOffset.UtcNow;
                resident = bytes;
            }
            previousCpu = currentCpu;
            previousTime = currentTime;
        } while (await timer.WaitForNextTickAsync(stoppingToken));
    }
}
