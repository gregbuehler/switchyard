using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Switchyard;

internal sealed class RemoteClient(Uri root) : IDisposable
{
    private readonly HttpClient client = root.Scheme == "ssh+http"
        ? SshStream.Connect(root) : new HttpClient { BaseAddress = root };

    public async Task<string[]> Models()
    {
        var models = await client.GetFromJsonAsync<JsonElement>("v1/models");
        if (models.ValueKind != JsonValueKind.Object || !models.TryGetProperty("data", out var data) ||
            data.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException("Expected a service model list.");
        return data.EnumerateArray().Select(item =>
            item.ValueKind == JsonValueKind.Object && item.TryGetProperty("id", out var id) && id.ValueKind == JsonValueKind.String
                ? id.GetString()! : throw new InvalidDataException("Expected a model ID.")).ToArray();
    }

    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web)
    {
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };

    public async Task<(int Tokens, int? Thinking, int? Cached, string Reason)> Complete(string model,
        IReadOnlyList<ChatMessage> messages, int? limit, SamplingOptions sampling, Reasoning reasoning,
        Action<string> write, CancellationToken cancellation, string? cacheKey = null)
    {
        using var request = new HttpRequestMessage(HttpMethod.Post, "v1/chat/completions")
        {
            Content = JsonContent.Create(new
            {
                model,
                messages,
                temperature = sampling.Temperature,
                top_p = sampling.TopP,
                top_k = sampling.TopK,
                min_p = sampling.MinP,
                repetition_penalty = sampling.RepetitionPenalty == 1 ? (double?)null : sampling.RepetitionPenalty,
                seed = sampling.Seed,
                rng = sampling.Rng,
                prompt_cache_key = cacheKey,
                enable_thinking = reasoning.Enabled,
                reasoning_effort = reasoning.Effort,
                max_completion_tokens = limit,
                stream = true,
                stream_options = new { include_usage = true }
            }, options: Json)
        };
        using var response = await client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellation);
        if (!response.IsSuccessStatusCode)
        {
            var error = await response.Content.ReadAsStringAsync(cancellation);
            throw new HttpRequestException($"HTTP {(int)response.StatusCode} {error}");
        }

        using var stream = new StreamReader(await response.Content.ReadAsStreamAsync(cancellation));
        int? tokens = null;
        int? cached = null;
        int? reasoningCount = null;
        string? finishReason = null;
        while (await stream.ReadLineAsync(cancellation) is { } line)
        {
            if (!line.StartsWith("data:", StringComparison.Ordinal))
                continue;
            var data = line[5..].Trim();
            if (data == "[DONE]")
            {
                if (finishReason == null || tokens == null)
                    break;
                return (tokens.Value, reasoningCount, cached, finishReason);
            }
            using var document = JsonDocument.Parse(data);
            var chunk = document.RootElement;
            if (chunk.ValueKind != JsonValueKind.Object)
                throw new InvalidDataException("Invalid completion stream.");
            if (chunk.TryGetProperty("error", out var error))
                throw new HttpRequestException(error.ToString());
            if (chunk.TryGetProperty("usage", out var usage) && usage.ValueKind == JsonValueKind.Object &&
                usage.TryGetProperty("completion_tokens", out var count) && count.ValueKind == JsonValueKind.Number)
            {
                tokens = count.GetInt32();
                if (usage.TryGetProperty("prompt_tokens_details", out var prompt) && prompt.ValueKind == JsonValueKind.Object &&
                    prompt.TryGetProperty("cached_tokens", out var hits) && hits.ValueKind == JsonValueKind.Number)
                    cached = hits.GetInt32();
                if (usage.TryGetProperty("completion_tokens_details", out var details) && details.ValueKind == JsonValueKind.Object &&
                    details.TryGetProperty("reasoning_tokens", out var value) && value.ValueKind == JsonValueKind.Number)
                    reasoningCount = value.GetInt32();
            }
            if (!chunk.TryGetProperty("choices", out var choices) || choices.ValueKind != JsonValueKind.Array)
                throw new InvalidDataException("Missing choices in completion stream.");
            foreach (var choice in choices.EnumerateArray())
            {
                if (choice.ValueKind != JsonValueKind.Object || !choice.TryGetProperty("delta", out var delta) ||
                    delta.ValueKind != JsonValueKind.Object)
                    throw new InvalidDataException("Missing delta in completion stream.");
                if (delta.TryGetProperty("content", out var text) && text.ValueKind == JsonValueKind.String)
                    write(text.GetString()!);
                if (choice.TryGetProperty("finish_reason", out var reason) && reason.ValueKind == JsonValueKind.String)
                    finishReason = reason.GetString();
            }
        }
        throw new HttpRequestException("Incomplete completion stream.");
    }

    public async Task Monitor(bool live, bool json)
    {
        using var cancel = new CancellationTokenSource();
        void Interrupt(object? _, ConsoleCancelEventArgs e)
        {
            e.Cancel = true;
            cancel.Cancel();
        }
        Console.CancelKeyPress += Interrupt;
        try
        {
            var delay = 1;
            do
            {
                HttpResponseMessage snapshot;
                try
                {
                    using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancel.Token);
                    timeout.CancelAfter(TimeSpan.FromSeconds(10));
                    snapshot = await client.GetAsync("switchyard/v1/status", timeout.Token);
                    delay = 1;
                }
                catch (Exception error) when (live && !cancel.IsCancellationRequested &&
                    error is HttpRequestException or OperationCanceledException)
                {
                    if (delay == 1)
                        Console.Error.WriteLine($"Waiting for {root} to respond. Ctrl+C to exit.");
                    await Task.Delay(TimeSpan.FromSeconds(delay), cancel.Token);
                    delay = Math.Min(5, delay * 2);
                    continue;
                }
                using var response = snapshot;
                if (response.StatusCode == System.Net.HttpStatusCode.NotFound)
                    throw new HttpRequestException("Monitoring unavailable. Start the service with --monitor.");
                response.EnsureSuccessStatusCode();
                var status = await response.Content.ReadFromJsonAsync<ServiceStatus>(cancel.Token)
                    ?? throw new InvalidDataException("Expected a service snapshot.");
                if (json)
                    Console.WriteLine(JsonSerializer.Serialize(status, JsonSerializerOptions.Web));
                else
                {
                    if (live && !Console.IsOutputRedirected)
                        Console.Clear();
                    var cpu = status.CpuPercent?.ToString("F1") ?? "—";
                    var speed = status.DecodeTokensPerSecond?.ToString("F1") ?? "—";
                    var first = status.FirstTokenMs?.ToString("F0") ?? "—";
                    var label = status.Phase == "idle" ? "Last" : "Current";
                    Console.WriteLine($"Switchyard   {root}   {status.Phase}");
                    if (status.Benchmark != null)
                        Console.WriteLine($"Benchmark    {status.Benchmark}");
                    if (status.ContextLength == 0)
                        Console.WriteLine(status.Model);
                    else
                        Console.WriteLine($"{status.Model}   {(status.Cuda == null ? "CPU" : "CPU + CUDA")} · {status.ContextLength} token context");
                    Console.WriteLine($"CPU  {cpu}%     RAM  {status.ResidentBytes / 1048576.0:F1} MiB");
                    if (status.QueueCapacity > 0)
                        Console.WriteLine($"Queue     {status.Queued}/{status.QueueCapacity} waiting");
                    if (status.CpuSettings != null)
                        Console.WriteLine($"Settings  {status.CpuSettings}");
                    if (status.PromptCache is { } cache)
                        Console.WriteLine($"KV cache  {cache.Tokens}/{cache.Capacity} tokens · {cache.Entries}/{cache.MaxEntries} entries · {cache.KvBytes / 1048576.0:F1} MiB · {cache.Hits} hits · {cache.Misses} misses · {cache.Evictions} evictions");
                    if (status.PromptCache is { Continuations: true } responses)
                        Console.WriteLine($"Cached answers  {responses.ContinuationTokens} generated positions stored cumulatively");
                    if (status.Cuda is { } gpu)
                    {
                        var cap = gpu.Budget is long bytes ? $"/{bytes / 1048576.0:F1}" : "";
                        var placement = gpu.Placement == null ? "" : $" · {gpu.Placement}";
                        Console.WriteLine($"CUDA  {gpu.Device} · {gpu.WeightBytes / 1048576.0:F1}{cap} MiB weights{placement}");
                        if (gpu.KvBytes > 0)
                            Console.WriteLine($"GPU attention  {gpu.KvBytes / 1048576.0:F1} MiB KV · {gpu.AttentionTokens} token/layer pairs");
                        if (gpu.TensorPrefillTokens > 0)
                            Console.WriteLine($"Tensor Core prefill  {gpu.TensorPrefillTokens} token/layer pairs");
                        if (gpu.MoePrefillBatch > 0)
                        {
                            var range = gpu.MoePrefillMinimum > gpu.MoePrefillBatch ? "inactive" :
                                $"{gpu.MoePrefillMinimum}–{gpu.MoePrefillBatch} tokens";
                            Console.WriteLine($"MoE prefill  {gpu.MoePrecision} {range} · {gpu.MoePrefillTokens} processed · {gpu.MoePrefillBytes / 1048576.0:F1} MiB uploaded · {gpu.MoeCalibrationMs:F0} ms calibration");
                        }
                        var total = gpu.DeviceAssignments + gpu.HostAssignments;
                        var share = total > 0 ? $" · {100.0 * gpu.DeviceAssignments / total:F1}% of assignments on GPU" : "";
                        Console.WriteLine($"GPU   {gpu.Experts} resident experts · {gpu.Launches} launches{share}");
                        if (gpu.KvExperts)
                            Console.WriteLine($"KV experts  {gpu.KvExpertBytes / 1048576.0:F1} MiB borrowed · {gpu.StreamedExperts} uploads · {gpu.PrefillReused} hits");
                        if (gpu.PrefillBytes > 0)
                        {
                            var mode = gpu.AdaptivePrefill ? $"adaptive · {gpu.PrefillReused} reused · {gpu.PrefillSkipped} skipped" : "fixed";
                            Console.WriteLine($"Prefill   {gpu.PrefillBytes / 1048576.0:F1} MiB slots · {gpu.StreamedExperts} uploads ({gpu.StreamedBytes / 1048576.0:F1} MiB) · {mode}");
                        }
                        if (gpu.Placement == "prefetch")
                            Console.WriteLine($"Prefetch  {gpu.PrefetchHits}/{gpu.PrefetchEvaluated} next-token hits · {gpu.PrefetchBytes / 1048576.0:F1} MiB uploaded · {gpu.PrefetchSkipped} skipped");
                    }
                    if (status.Phase != "benchmark")
                        Console.WriteLine($"{label}   {status.PromptTokens} prompt ({status.CachedTokens} cached) · {status.CompletionTokens} generated · {speed} tok/s · first token {first} ms");
                }
                if (!live)
                    return;
                await Task.Delay(1000, cancel.Token);
            } while (true);
        }
        catch (OperationCanceledException) when (cancel.IsCancellationRequested) { }
        finally
        {
            Console.CancelKeyPress -= Interrupt;
        }
    }

    public void Dispose() => client.Dispose();
}
