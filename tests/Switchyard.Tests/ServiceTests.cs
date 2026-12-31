using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;

namespace Switchyard.Tests;

public sealed class ServiceTests : IAsyncLifetime
{
    private const string Endpoint = "v1/chat/completions";
    private readonly TransformerModel model = TestModel.Load();
    private readonly WebApplication app;
    private readonly HttpClient client = new();

    public ServiceTests() => app = Service.Create(model, "fixture", 0, monitor: true, promptCacheTokens: 16);

    public async Task InitializeAsync()
    {
        await app.StartAsync();
        client.BaseAddress = new Uri(app.Urls.Single());
    }

    public async Task DisposeAsync()
    {
        client.Dispose();
        await app.StopAsync();
        await app.DisposeAsync();
        model.Dispose();
    }

    [Theory]
    [InlineData("/", "text/html")]
    [InlineData("/chat.js", "text/javascript")]
    [InlineData("/chat.css", "text/css")]
    [InlineData("/rail.svg", "image/svg+xml")]
    [InlineData("/switch.svg", "image/svg+xml")]
    public async Task BrowserAssetsAreEmbedded(string path, string type)
    {
        using var response = await client.GetAsync(path);
        response.EnsureSuccessStatusCode();
        Assert.Equal(type, response.Content.Headers.ContentType?.MediaType);
        Assert.NotEmpty(await response.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task BrowserUsesLoadedModelWithoutMonitoring()
    {
        await using var host = Service.Create(model, "browser", 0, monitor: false);
        await host.StartAsync();
        using var browser = new HttpClient { BaseAddress = new Uri(host.Urls.Single()) };
        var config = await browser.GetFromJsonAsync<JsonElement>("chat/config");
        Assert.Equal("browser", config.GetProperty("id").GetString());
        Assert.Equal(model.SupportsChat, config.GetProperty("supportsChat").GetBoolean());
        Assert.Equal(model.ContextLength, config.GetProperty("contextLength").GetInt32());
    }

    [Fact]
    public async Task DiscoveryJsonAndRemoteStreamingAgree()
    {
        using var remote = new RemoteClient(client.BaseAddress!);
        Assert.Equal(["fixture"], await remote.Models());

        var response = await client.PostAsJsonAsync(Endpoint, new
        {
            model = "fixture",
            messages = new[] { new { role = "user", content = "C" } },
            max_tokens = 3,
            temperature = 0
        });
        var result = await response.EnsureSuccessStatusCode().Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("chat.completion", result.GetProperty("object").GetString());
        var choice = result.GetProperty("choices")[0];
        Assert.Equal("CCC", choice.GetProperty("message").GetProperty("content").GetString());
        Assert.Equal("length", choice.GetProperty("finish_reason").GetString());
        Assert.Equal(5, result.GetProperty("usage").GetProperty("total_tokens").GetInt32());

        var writer = new StringWriter();
        var streamed = await remote.Complete("fixture", [new ChatMessage("user", "C")], 3,
            new SamplingOptions(Temperature: 1, TopK: 1, Seed: 7), default, writer.Write, default);
        Assert.Equal(3, streamed.Tokens);
        Assert.Equal(2, streamed.Cached);
        Assert.Null(streamed.Thinking);
        Assert.Equal("length", streamed.Reason);
        Assert.Equal("CCC", writer.ToString());
        var status = await client.GetFromJsonAsync<ServiceStatus>("switchyard/v1/status");
        Assert.Equal("idle", status!.Phase);
        Assert.Equal(model.Cpu.ToString(), status.CpuSettings);
        Assert.Equal(3, status.CompletionTokens);
        Assert.Equal(2, status.CachedTokens);
    }

    [Fact]
    public async Task CacheKeyAndBypassControlReuseAcrossRequests()
    {
        async Task<int> Cached(string key, bool enabled = true)
        {
            using var response = await client.PostAsJsonAsync(Endpoint, new
            {
                model = "fixture",
                messages = new[] { new { role = "user", content = "C" } },
                max_tokens = 3,
                prompt_cache_key = key,
                cache_prompt = enabled
            });
            var json = await response.EnsureSuccessStatusCode().Content.ReadFromJsonAsync<JsonElement>();
            var usage = json.GetProperty("usage");
            Assert.Equal(2, usage.GetProperty("prompt_tokens").GetInt32());
            Assert.Equal(5, usage.GetProperty("total_tokens").GetInt32());
            return usage.GetProperty("prompt_tokens_details").GetProperty("cached_tokens").GetInt32();
        }

        Assert.Equal(0, await Cached("first"));
        Assert.Equal(2, await Cached("first"));
        Assert.Equal(0, await Cached("first", false));
        Assert.Equal(0, await Cached("second", false));
        Assert.Equal(2, await Cached("first"));
        Assert.Equal(0, await Cached("second"));
        Assert.Equal(2, await Cached("first"));
        Assert.Equal(2, await Cached("second"));
        var status = await client.GetFromJsonAsync<ServiceStatus>("switchyard/v1/status");
        Assert.Equal(new PromptCacheStats(16, 16, 2, 4, 4 * model.KvBytesPerToken, 4, 2, 0, 4),
            status!.PromptCache);
    }

    [Fact]
    public async Task ClientCannotEnableCacheOnDefaultHost()
    {
        await using var host = Service.Create(model, "fixture", 0, monitor: false);
        await host.StartAsync();
        using var http = new HttpClient { BaseAddress = new Uri(host.Urls.Single()) };
        using var response = await http.PostAsJsonAsync(Endpoint, new
        {
            model = "fixture",
            messages = new[] { new { role = "user", content = "C" } },
            max_tokens = 1,
            cache_prompt = true
        });
        var json = await response.EnsureSuccessStatusCode().Content.ReadFromJsonAsync<JsonElement>();
        Assert.False(json.GetProperty("usage").TryGetProperty("prompt_tokens_details", out _));
        await host.StopAsync();
    }

    [Fact]
    public async Task EventFramingAndStop()
    {
        var response = await client.PostAsJsonAsync(Endpoint, new
        {
            model = "fixture",
            stream = true,
            stream_options = new { include_usage = true },
            messages = new[] { new { role = "user", content = new[] { new { type = "text", text = "" } } } },
            stop = new[] { "B" }
        });
        Assert.Equal("text/event-stream", response.Content.Headers.ContentType!.MediaType);
        var data = (await response.Content.ReadAsStringAsync()).Split("\n\n");
        Assert.Equal(6, data.Length);
        Assert.Equal("data: [DONE]", data[^2]);
        Assert.Empty(data[^1]);
        var chunks = data[..^2].Select(line =>
        {
            Assert.StartsWith("data: ", line);
            return JsonSerializer.Deserialize<JsonElement>(line[6..]);
        }).ToArray();
        Assert.Single(chunks.Select(c => c.GetProperty("id").GetString()).Distinct());
        Assert.All(chunks, c => Assert.Equal("chat.completion.chunk", c.GetProperty("object").GetString()));
        Assert.Equal("assistant", chunks[0].GetProperty("choices")[0].GetProperty("delta").GetProperty("role").GetString());
        Assert.Equal("A", chunks[1].GetProperty("choices")[0].GetProperty("delta").GetProperty("content").GetString());
        Assert.Equal("stop", chunks[2].GetProperty("choices")[0].GetProperty("finish_reason").GetString());
        Assert.Empty(chunks[3].GetProperty("choices").EnumerateArray());
        Assert.Equal(2, chunks[3].GetProperty("usage").GetProperty("completion_tokens").GetInt32());
    }

    [Theory]
    [InlineData("{", 400, "invalid_request")]
    [InlineData("""{"model":"fixture","messages":[{"role":"user","content":"A"}],"rng":"bad"}""", 400, "invalid_request")]
    [InlineData("""{"model":"absent"}""", 404, "model_not_found")]
    [InlineData("""{"model":"fixture","messages":[]}""", 400, "invalid_request")]
    [InlineData("""{"model":"fixture","messages":[{"role":"user","content":"A"}],"stream":true,"max_tokens":127}""", 400, "context_length_exceeded")]
    [InlineData("""{"model":"fixture","max_tokens":2,"max_completion_tokens":2}""", 400, "invalid_request")]
    [InlineData("""{"model":"fixture","n":2}""", 400, "unsupported_option")]
    [InlineData("""{"model":"fixture","enable_thinking":true,"messages":[{"role":"user","content":"hi"}]}""", 400, "unsupported_option")]
    [InlineData("""{"model":"fixture","stream":true,"temperature":3,"messages":[{"role":"user","content":"hi"}]}""", 400, "invalid_request")]
    [InlineData("""{"model":"fixture","top_p":0,"messages":[{"role":"user","content":"hi"}]}""", 400, "invalid_request")]
    [InlineData("""{"model":"fixture","messages":[null]}""", 400, "invalid_request")]
    [InlineData("""{"model":"fixture","tools":[{"type":"function"}]}""", 400, "unsupported_tools")]
    [InlineData("""{"model":"fixture","messages":[{"role":"tool","tool_call_id":"id"}]}""", 400, "unsupported_tools")]
    [InlineData("""{"model":"fixture","experts":6}""", 400, "invalid_request")]
    public async Task StructuredErrorBeforeStreaming(string json, int status, string code)
    {
        using var response = await client.PostAsync(Endpoint, new StringContent(json, Encoding.UTF8, "application/json"));
        Assert.Equal((HttpStatusCode)status, response.StatusCode);
        Assert.Equal("application/json", response.Content.Headers.ContentType!.MediaType);
        var result = await response.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal(code, result.GetProperty("error").GetProperty("code").GetString());
    }
}
