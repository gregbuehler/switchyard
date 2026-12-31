using System.Net;
using System.Text;
using System.Threading.RateLimiting;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;

namespace Switchyard;

internal static class Service
{
    public static async Task Run(TransformerModel model, string id, int port, bool monitor, int promptCacheTokens = 0,
        int promptCacheEntries = 16, bool cacheContinuations = false, int queueSize = 0)
    {
        if (promptCacheTokens > 0)
        {
            var capacity = TransformerModel.PromptCacheCapacity(promptCacheTokens, model.ContextLength, promptCacheEntries);
            Console.Error.WriteLine($"Prompt cache · {promptCacheEntries} entries · {capacity} tokens · up to {checked(model.KvBytesPerToken * capacity) / 1048576.0:F2} MiB additional KV");
        }
        if (cacheContinuations && promptCacheTokens > 0)
            Console.Error.WriteLine(!model.CanCacheAnswers
                ? "This template changes assistant history. Only prompt tokens are cached."
                : "Prompt caching includes completed direct answers.");
        // Exercise the loaded weights before publishing the endpoint.
        var warmup = model.CreateSession("a", 1);
        warmup.Prefill(default);
        warmup.Decode(default);

        await using var app = Create(model, id, port, monitor, promptCacheTokens, promptCacheEntries, cacheContinuations, queueSize);
        await app.StartAsync();
        Console.Error.WriteLine($"Serving {id} at {app.Urls.Single()}");
        await app.WaitForShutdownAsync();
    }

    internal static WebApplicationBuilder Loopback(int port)
    {
        var builder = WebApplication.CreateSlimBuilder(new WebApplicationOptions
        {
            ContentRootPath = AppContext.BaseDirectory
        });
        builder.Logging.ClearProviders();
        builder.WebHost.ConfigureKestrel(server =>
        {
            server.Listen(IPAddress.Loopback, port);
            server.Limits.MaxRequestBodySize = 1024 * 1024;
        });
        return builder;
    }

    public static WebApplication Create(TransformerModel model, string id, int port, bool monitor, int promptCacheTokens = 0,
        int promptCacheEntries = 16, bool cacheContinuations = false, int queueSize = 0)
    {
        var builder = Loopback(port);
        var cache = model.CreatePromptCache(promptCacheTokens, promptCacheEntries, cacheContinuations);
        var activity = new ActivitySnapshot(id, model.ContextLength);
        if (monitor)
            builder.Services.AddHostedService(_ => activity);
        // One mutable execution engine. Queue asynchronously before allocating any request KV.
        var slots = new ConcurrencyLimiter(new ConcurrencyLimiterOptions
        {
            PermitLimit = 1,
            QueueLimit = queueSize,
            QueueProcessingOrder = QueueProcessingOrder.OldestFirst
        });
        var app = builder.Build();
        app.Lifetime.ApplicationStopped.Register(slots.Dispose);
        if (monitor)
            app.MapGet("/switchyard/v1/status", () => activity.Read() with
            {
                CpuSettings = model.Cpu.ToString(),
                QueueCapacity = queueSize,
                Queued = (int)(slots.GetStatistics()?.CurrentQueuedCount ?? 0),
                PromptCache = cache?.Stats,
                Cuda = model.Cuda?.Stats
            });

        void Asset(string path, string name, string type)
        {
            app.MapGet(path, (HttpResponse response) =>
            {
                response.Headers.ContentSecurityPolicy = "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'";
                response.Headers.CacheControl = "no-store";
                return Results.Stream(typeof(Service).Assembly.GetManifestResourceStream($"Switchyard.Web.{name}")!, type);
            });
        }

        Asset("/", "index.html", "text/html; charset=utf-8");
        Asset("/chat.css", "chat.css", "text/css");
        Asset("/chat.js", "chat.js", "text/javascript");
        Asset("/rail.svg", "rail.svg", "image/svg+xml");
        Asset("/switch.svg", "switch.svg", "image/svg+xml");
        app.MapGet("/chat/config", () => new { id, model.SupportsChat, model.ContextLength });

        var created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        app.MapGet("/v1/models", () => new
        {
            @object = "list",
            data = new[] { new { id, @object = "model", created, owned_by = "switchyard" } }
        });
        app.MapPost("/v1/chat/completions", async (HttpContext http) =>
        {
            var cancellation = http.RequestAborted;
            try
            {
                if (!http.Request.HasJsonContentType())
                    throw new RequestError("Use application/json.");
                var request = await ChatRequest.Read(http.Request.Body, cancellation);
                using var lease = await slots.AcquireAsync(1, cancellation);
                cancellation.ThrowIfCancellationRequested();
                if (!lease.IsAcquired || !activity.TryBegin())
                    throw new RequestError("Generation slot is busy.", "server_busy", status: 429);
                try
                {
                    var session = request.Prepare(id, model, cancellation);
                    await Complete(http.Response, id, session, request, activity, cache, cancellation);
                }
                finally
                {
                    activity.End();
                }
            }
            catch (Exception) when (cancellation.IsCancellationRequested) { }
            catch (Exception ex)
            {
                var failure = ex switch
                {
                    RequestError e => e,
                    JsonException e => new RequestError("Invalid JSON or unsupported field.", param: e.Path),
                    BadHttpRequestException e => new RequestError("Invalid request body.", status: e.StatusCode),
                    _ => new RequestError("Generation failed.", "server_error", status: 500)
                };
                if (failure.Status == 500)
                    Console.Error.WriteLine($"Generation failed ({ex.GetType().Name}).");
                var error = new
                {
                    error = new
                    {
                        message = failure.Message,
                        code = failure.Code,
                        param = failure.Param,
                        type = failure.Status == 500 ? "server_error" : "invalid_request_error"
                    }
                };
                if (!http.Response.HasStarted)
                {
                    http.Response.StatusCode = failure.Status;
                    await http.Response.WriteAsJsonAsync(error, cancellation);
                }
                else
                {
                    await SendEvent(http.Response, error, cancellation);
                }
            }
        });
        return app;
    }

    private static async Task Complete(HttpResponse response, string model, TransformerModel.Session session,
        ChatRequest request, ActivitySnapshot activity, TransformerModel.PromptCache? cache, CancellationToken cancellation)
    {
        var id = $"chatcmpl-{Guid.NewGuid():N}";
        var created = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        var stream = request.Stream == true;
        var includeUsage = request.StreamOptions?.IncludeUsage == true;
        var content = stream ? null : new StringBuilder();

        Task Chunk(object delta, string? reason = null)
        {
            var choices = new[] { new { index = 0, delta, finish_reason = reason, logprobs = (object?)null } };
            object body = includeUsage
                ? new { id, created, model, @object = "chat.completion.chunk", choices, usage = (object?)null }
                : new { id, created, model, @object = "chat.completion.chunk", choices };
            return SendEvent(response, body, cancellation);
        }

        if (stream)
        {
            response.ContentType = "text/event-stream";
            response.Headers.CacheControl = "no-cache";
            await Chunk(new { role = "assistant" });
        }

        activity.Prefill(session.PromptTokens);
        session.Prefill(cancellation, request.CachePrompt == false ? null : cache, request.PromptCacheKey);
        while (session.FinishReason == null)
        {
            var (_, text) = session.Decode(cancellation);
            activity.Decoded(session.CompletionTokens, session.CachedTokens);
            if (!stream)
                content!.Append(text);
            else if (text.Length != 0)
                await Chunk(new { content = text });
        }

        var usage = new Dictionary<string, object>
        {
            ["prompt_tokens"] = session.PromptTokens,
            ["completion_tokens"] = session.CompletionTokens,
            ["total_tokens"] = session.PromptTokens + session.CompletionTokens
        };
        if (cache != null)
            usage["prompt_tokens_details"] = new { cached_tokens = session.CachedTokens };
        if (session.Turn is { } turn)
            usage["completion_tokens_details"] = new { reasoning_tokens = turn.ThinkingTokens };
        if (!stream)
        {
            var text = content!.ToString();
            object message = session.ToolCalls.Length == 0
                ? new { role = "assistant", content = text }
                : new
                {
                    role = "assistant",
                    content = text.Length > 0 ? text : null,
                    tool_calls = session.ToolCalls.Select(call => new
                    {
                        id = call.Id,
                        type = "function",
                        function = new { name = call.Name, arguments = call.Arguments }
                    })
                };
            var choices = new[] { new { index = 0, message, finish_reason = session.FinishReason, logprobs = (object?)null } };
            await response.WriteAsJsonAsync(new { id, created, model, @object = "chat.completion", choices, usage }, cancellation);
            return;
        }

        if (session.ToolCalls.Length > 0)
        {
            var calls = session.ToolCalls.Select((call, index) => new
            {
                index,
                id = call.Id,
                type = "function",
                function = new { name = call.Name, arguments = call.Arguments }
            });
            await Chunk(new { tool_calls = calls });
        }
        await Chunk(new { }, session.FinishReason);
        if (includeUsage)
            await SendEvent(response, new { id, created, model, @object = "chat.completion.chunk", choices = Array.Empty<object>(), usage }, cancellation);
        await response.WriteAsync("data: [DONE]\n\n", cancellation);
    }

    private static async Task SendEvent(HttpResponse response, object value, CancellationToken cancellation)
    {
        await response.WriteAsync($"data: {JsonSerializer.Serialize(value)}\n\n", cancellation);
        await response.Body.FlushAsync(cancellation);
    }
}
