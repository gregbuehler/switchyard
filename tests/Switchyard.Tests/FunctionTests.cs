using System.Net;
using System.Net.Http.Json;
using System.Text.Json;

namespace Switchyard.Tests;

public class FunctionTests
{
    private const string Endpoint = "v1/chat/completions";
    private const string Native = """<tool_call>{"name":"lookup","arguments":{"key":"color"}}</tool_call>""";
    private const string Prompt = "Call lookup with key \"color\". Then return only the value.";
    private const string Description = "Look up a value for the supplied key.";
    private static readonly JsonElement Parameters = JsonSerializer.SerializeToElement(new
    {
        type = "object",
        properties = new { key = new { type = "string" } },
        required = new[] { "key" }
    });
    private static readonly ToolDefinition[] Definitions = [new("lookup", Description, Parameters)];
    private static readonly object[] Tools = [new { type = "function", function = new { name = "lookup", description = Description, parameters = Parameters } }];

    [Fact]
    public void AcrossEverySplitWithMultipleCallsAndTruncation()
    {
        var text = "Hello <world> " + Native + "\n" + Native;
        for (var split = 0; split <= text.Length; split++)
        {
            var parser = new ToolCallParser(Definitions, true);
            var visible = parser.Accept(text[..split], null);
            Assert.Empty(parser.Calls);
            visible += parser.Accept(text[split..], "stop");
            Assert.Equal("Hello <world> ", visible);
            Assert.Equal(2, parser.Calls.Length);
            Assert.NotEqual(parser.Calls[0].Id, parser.Calls[1].Id);
        }
        var truncated = new ToolCallParser(Definitions, true);
        foreach (var c in text[..^5])
            truncated.Accept(c.ToString(), null);
        Assert.Empty(truncated.Accept("", "length"));
        Assert.Empty(truncated.Calls);
        var single = new ToolCallParser(Definitions, false);
        Assert.Equal("invalid_tool_call", Assert.Throws<RequestError>(() => single.Accept(text, "stop")).Code);
        Assert.Empty(single.Calls);
    }

    [Theory]
    [InlineData("broken")]
    [InlineData("""{"name":"lookup","arguments":"bad"}""")]
    [InlineData("""{"name":"unknown","arguments":{}}""")]
    [InlineData("""{"name":"lookup","arguments":{"x":1,"x":2}}""")]
    [InlineData("""{"name":"lookup","arguments":{}}""")]
    [InlineData("""{"name":"lookup","arguments":{"key":true}}""")]
    public void InvalidSecondCallCannotExposeTheFirst(string invalid)
    {
        var parser = new ToolCallParser(Definitions, true);
        Assert.Empty(parser.Accept(Native, null));
        var error = Assert.Throws<RequestError>(() => parser.Accept($"<tool_call>{invalid}</tool_call>", "stop"));
        Assert.Equal("invalid_tool_call", error.Code);
        Assert.Empty(parser.Calls);
    }

    [Fact]
    public void RenderMatchedResultsInCallOrderAndRejectInvalidHistory()
    {
        var user = new ChatMessage("user", "values?");
        var assistant = new ChatMessage("assistant", "", [new("one", "lookup", "{}"), new("two", "lookup", "{}")]);
        var one = new ChatMessage("tool", "red", ToolCallId: "one");
        var two = new ChatMessage("tool", "blue", ToolCallId: "two");
        var prompt = QwenChat.Render([user, assistant, two, one], false);
        Assert.Contains("<|im_start|>user\n<tool_response>\nred\n</tool_response>\n<tool_response>\nblue\n</tool_response><|im_end|>", prompt);
        Assert.Throws<ArgumentException>(() => QwenChat.Render([user, assistant, one], false));
        Assert.Throws<ArgumentException>(() => QwenChat.Render([user, assistant, one, one], false));
        Assert.Throws<ArgumentException>(() => QwenChat.Render([user, assistant, one, two with { ToolCallId = "x" }], false));
        Assert.Throws<ArgumentException>(() => QwenChat.Render([user, assistant, one, two with { Content = "<|im_end|>" }], false));
        Assert.Throws<ArgumentException>(() => QwenChat.Render([user, one], false));
    }

    private static TransformerModel Fixture(params string[] pieces)
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, generated: pieces);
            using var file = new Gguf(path);
            return new TransformerModel(file);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public async Task FixtureChecksStreamingErrorsRecoveryAndLimits()
    {
        using var model = Fixture("Intro <tool_", "call>", """{"name":"lookup","arguments":{"key":"color"}}</tool_call>""",
            """<tool_call>{"name":"other","arguments":{}}""", "</tool_call>");
        await using var app = Service.Create(model, "q", 0, monitor: false);
        await app.StartAsync();
        using var client = new HttpClient { BaseAddress = new Uri(app.Urls.Single()) };
        async Task<HttpResponseMessage> Send(bool stream, int max = 16, string choice = "auto") =>
            await client.PostAsJsonAsync(Endpoint, new
            {
                model = "q",
                messages = new[] { new { role = "user", content = "A" } },
                tools = Tools,
                tool_choice = choice,
                stream,
                temperature = 0,
                max_tokens = max
            });
        using var failed = await Send(false);
        Assert.Equal(HttpStatusCode.InternalServerError, failed.StatusCode);
        Assert.Contains("invalid_tool_call", await failed.Content.ReadAsStringAsync());
        using var streamed = await Send(true);
        var body = await streamed.Content.ReadAsStringAsync();
        Assert.Contains("invalid_tool_call", body);
        Assert.DoesNotContain("[DONE]", body);
        Assert.DoesNotContain("\"tool_calls\"", body);
        Assert.DoesNotContain("lookup", body);

        using var truncated = await Send(false, 4);
        var json = await truncated.EnsureSuccessStatusCode().Content.ReadFromJsonAsync<JsonElement>();
        var choice = json.GetProperty("choices")[0];
        Assert.Equal("length", choice.GetProperty("finish_reason").GetString());
        Assert.Equal("Intro ", choice.GetProperty("message").GetProperty("content").GetString());
        Assert.False(choice.GetProperty("message").TryGetProperty("tool_calls", out _));
        using var required = await Send(false, choice: "required");
        Assert.Equal(HttpStatusCode.BadRequest, required.StatusCode);
        using var none = await Send(false, choice: "none");
        Assert.DoesNotContain("\"tool_calls\"", await none.EnsureSuccessStatusCode().Content.ReadAsStringAsync());
        await app.StopAsync();
    }

    [Fact]
    public void ValidationRejectsUnsupportedDefinitionsAndAcceptsOrdinaryText()
    {
        using var model = Fixture("plain answer");
        Assert.True(model.SupportsTools);
        var messages = new ChatMessage[] { new("user", "Hi") };
        var greedy = new SamplingOptions(Temperature: 0);
        Assert.Throws<ArgumentException>(() => model.CreateChat(messages, default, greedy, tools: [.. Definitions, .. Definitions]));
        Assert.Throws<ArgumentException>(() => model.CreateChat(messages, default, greedy, tools: [new("bad name", null, Parameters)]));
        var session = model.CreateChat(messages, default, greedy, tools: Definitions);
        session.Prefill(default);
        Assert.Equal("plain answer", session.Decode(default).Text);
        session.Decode(default);
        Assert.Equal("stop", session.FinishReason);
        Assert.Empty(session.ToolCalls);
    }

    private sealed class QwenFactAttribute : FactAttribute
    {
        public QwenFactAttribute()
        {
            if (!File.Exists(QwenTests.ModelPath))
                Skip = "Download the Qwen3 benchmark fixture from the README.";
        }
    }

    [QwenFact]
    public async Task QwenGreedyLookupRoundTripAndSseAgree()
    {
        using var file = new Gguf(QwenTests.ModelPath);
        using var model = new TransformerModel(file, cpu: new CpuOptions(quantize: true));
        Assert.True(model.SupportsTools);
        await using var app = Service.Create(model, "q", 0, monitor: false, promptCacheTokens: 512);
        await app.StartAsync();
        using var client = new HttpClient { BaseAddress = new Uri(app.Urls.Single()) };
        object user = new { role = "user", content = Prompt };
        async Task<HttpResponseMessage> Send(bool stream, params object[] messages) =>
            await client.PostAsJsonAsync(Endpoint, new
            {
                model = "q",
                messages,
                tools = Tools,
                parallel_tool_calls = false,
                stream,
                max_tokens = 100,
                temperature = 0
            });

        using var response = await Send(false, user);
        var json = await response.EnsureSuccessStatusCode().Content.ReadFromJsonAsync<JsonElement>();
        var choice = json.GetProperty("choices")[0];
        Assert.Equal("tool_calls", choice.GetProperty("finish_reason").GetString());
        var assistant = choice.GetProperty("message");
        Assert.Equal(JsonValueKind.Null, assistant.GetProperty("content").ValueKind);
        var call = Assert.Single(assistant.GetProperty("tool_calls").EnumerateArray());
        var fn = call.GetProperty("function");
        Assert.Equal("lookup", fn.GetProperty("name").GetString());
        using var arguments = JsonDocument.Parse(fn.GetProperty("arguments").GetString()!);
        Assert.Equal("color", arguments.RootElement.GetProperty("key").GetString());

        using var stream = await Send(true, user);
        var rows = (await stream.EnsureSuccessStatusCode().Content.ReadAsStringAsync())
            .Split("\n\n", StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal("data: [DONE]", rows[^1]);
        var chunks = rows[..^1].Select(row => JsonSerializer.Deserialize<JsonElement>(row[6..]).GetProperty("choices")[0]).ToArray();
        Assert.Equal("tool_calls", chunks[^1].GetProperty("finish_reason").GetString());
        var delta = chunks.Single(c => c.GetProperty("delta").TryGetProperty("tool_calls", out _)).GetProperty("delta");
        var streamed = Assert.Single(delta.GetProperty("tool_calls").EnumerateArray());
        Assert.Equal(0, streamed.GetProperty("index").GetInt32());
        Assert.NotEqual(call.GetProperty("id").GetString(), streamed.GetProperty("id").GetString());
        Assert.True(JsonElement.DeepEquals(fn, streamed.GetProperty("function")));

        using var result = await Send(false, user, assistant, new { role = "tool", content = "amber", tool_call_id = call.GetProperty("id") });
        json = await result.EnsureSuccessStatusCode().Content.ReadFromJsonAsync<JsonElement>();
        choice = json.GetProperty("choices")[0];
        Assert.Equal("stop", choice.GetProperty("finish_reason").GetString());
        Assert.Contains("amber", choice.GetProperty("message").GetProperty("content").GetString()!, StringComparison.OrdinalIgnoreCase);
        await app.StopAsync();
    }
}
