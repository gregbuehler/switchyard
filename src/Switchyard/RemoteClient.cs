using System.Net.Http.Json;
using System.Text.Json;

namespace Switchyard;

internal sealed class RemoteClient(Uri root) : IDisposable
{
    private readonly HttpClient client = new() { BaseAddress = root };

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

    public async Task<int> Complete(string model, string prompt, int? limit, TextWriter output, CancellationToken cancellation)
    {
        using var request = new HttpRequestMessage(HttpMethod.Post, "v1/chat/completions")
        {
            Content = JsonContent.Create(new
            {
                model,
                messages = new[] { new { role = "user", content = prompt } },
                temperature = 0,
                max_completion_tokens = limit,
                stream = true,
                stream_options = new { include_usage = true }
            })
        };
        using var response = await client.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellation);
        if (!response.IsSuccessStatusCode)
        {
            var error = await response.Content.ReadAsStringAsync(cancellation);
            throw new HttpRequestException($"HTTP {(int)response.StatusCode} {error}");
        }

        using var stream = new StreamReader(await response.Content.ReadAsStreamAsync(cancellation));
        int? tokens = null;
        var finished = false;
        while (await stream.ReadLineAsync(cancellation) is { } line)
        {
            if (!line.StartsWith("data:", StringComparison.Ordinal))
                continue;
            var data = line[5..].Trim();
            if (data == "[DONE]")
            {
                if (!finished || tokens == null)
                    break;
                return tokens.Value;
            }
            using var document = JsonDocument.Parse(data);
            var chunk = document.RootElement;
            if (chunk.ValueKind != JsonValueKind.Object)
                throw new InvalidDataException("Invalid completion stream.");
            if (chunk.TryGetProperty("error", out var error))
                throw new HttpRequestException(error.ToString());
            if (chunk.TryGetProperty("usage", out var usage) && usage.ValueKind == JsonValueKind.Object &&
                usage.TryGetProperty("completion_tokens", out var count) && count.ValueKind == JsonValueKind.Number)
                tokens = count.GetInt32();
            if (!chunk.TryGetProperty("choices", out var choices) || choices.ValueKind != JsonValueKind.Array)
                throw new InvalidDataException("Missing choices in completion stream.");
            foreach (var choice in choices.EnumerateArray())
            {
                if (choice.ValueKind != JsonValueKind.Object || !choice.TryGetProperty("delta", out var delta) ||
                    delta.ValueKind != JsonValueKind.Object)
                    throw new InvalidDataException("Missing delta in completion stream.");
                if (delta.TryGetProperty("content", out var text) && text.ValueKind == JsonValueKind.String)
                    output.Write(text.GetString());
                if (choice.TryGetProperty("finish_reason", out var reason) && reason.ValueKind == JsonValueKind.String)
                    finished = true;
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
            do
            {
                using var response = await client.GetAsync("switchyard/v1/status", cancel.Token);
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
                    Console.WriteLine($"{status.Model}   CPU · greedy · {status.ContextLength} token context");
                    Console.WriteLine($"CPU  {cpu}%     RAM  {status.ResidentBytes / 1048576.0:F1} MiB");
                    Console.WriteLine($"{label}   {status.PromptTokens} prompt · {status.CompletionTokens} generated · {speed} tok/s · first token {first} ms");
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
