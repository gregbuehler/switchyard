using System.Net;
using System.Net.Http.Json;
using System.Text;
using System.Text.Json;

namespace Switchyard.Tests;

public class OutputSchemaTests
{
    private const string Object = """
        {"type":"object","properties":{
          "value":{"type":"integer","enum":[1,11]},
          "nested":{"type":"array","minItems":1,"maxItems":2,"items":{"type":"boolean"}},
          "label":{"type":"string","const":"C# \"test\""}
        },"required":["label","nested","value"],"additionalProperties":false}
        """;
    private static readonly ChatMessage[] Conversation = [new("user", "A")];

    private static OutputSchema Compile(string schema) =>
        OutputSchema.Compile(JsonSerializer.Deserialize<JsonElement>(schema));

    private static TransformerModel Fixture()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, generated: ["<invalid>"]);
            using var file = new Gguf(path);
            return new TransformerModel(file, cpu: new(threads: 1));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData("""{"type":"integer"}""", 2)]
    [InlineData("""{"type":"number"}""", 9)]
    [InlineData("""{"type":"string"}""", 12)]
    [InlineData("""{"type":"string","enum":["é","A","AB","<|im_end|>"]}""", 14)]
    [InlineData("""{"type":"boolean"}""", 5)]
    [InlineData("""{"type":"null"}""", 5)]
    [InlineData("""{"type":"array","minItems":2,"maxItems":3,"items":{"type":"integer"}}""", 6)]
    [InlineData("""{"type":"array","maxItems":2,"items":{"type":"boolean"}}""", 3)]
    [InlineData(Object, 120)]
    public void SampledPathsCloseWithinBudget(string schema, int budget)
    {
        using var model = Fixture();
        var shape = Compile(schema);
        for (var seed = 0; seed < 12; seed++)
        {
            var session = model.CreateChat(Conversation, default, new(Temperature: 1, TopK: 0, Seed: seed),
                budget, schema: shape);
            session.Prefill(default);
            var result = new StringBuilder();
            while (session.FinishReason == null)
                result.Append(session.Decode(default).Text);
            Assert.Equal("stop", session.FinishReason);
            Assert.InRange(session.CompletionTokens, 2, budget);
            using var json = JsonDocument.Parse(result.ToString());
            Assert.True(ToolArguments.Validate(JsonSerializer.Deserialize<JsonElement>(schema), json.RootElement));
        }
    }

    [Theory]
    [InlineData("{}")]
    [InlineData("""{"type":"string","pattern":"a"}""")]
    [InlineData("""{"type":"object","properties":{},"required":[]}""")]
    [InlineData("""{"type":"object","properties":{"a":{"type":"null"}},"required":[],"additionalProperties":false}""")]
    [InlineData("""{"type":"object","properties":{},"required":["a"],"additionalProperties":false}""")]
    [InlineData("""{"type":"string","enum":[1]}""")]
    [InlineData("""{"type":"integer","enum":[]}""")]
    [InlineData("""{"type":"array","maxItems":32,"items":{"type":"array","maxItems":32,"items":{"type":"array","maxItems":32,"items":{"type":"integer"}}}}""")]
    [InlineData("""{"type":"array","minItems":4,"maxItems":2,"items":{"type":"number"}}""")]
    [InlineData("""{"type":"integer","type":"integer"}""")]
    public void UnsupportedSchemasFailExplicitly(string schema) =>
        Assert.Equal("response_format", Assert.Throws<ArgumentException>(() => Compile(schema)).ParamName);

    [Fact]
    public void BoundsCountEncodedBytes()
    {
        var multibyte = new string('é', 17000);
        var schema = "{\"type\":\"string\",\"description\":\"" + multibyte + "\"}";
        Assert.Equal("response_format", Assert.Throws<ArgumentException>(() => Compile(schema)).ParamName);
    }

    [Fact]
    public void DirectOnlyWithBudgetForEos()
    {
        using var model = Fixture();
        var shape = Compile(Object);
        Assert.Throws<ArgumentException>(() => model.CreateChat(Conversation, default, new(), 4, schema: shape));
        Assert.Throws<ArgumentException>(() => model.CreateChat(Conversation, new(true), new(), schema: shape));
        Assert.Throws<ArgumentException>(() => model.CreateChat(Conversation, default, new(), stops: ["a"], schema: shape));
        Assert.Throws<ArgumentException>(() => model.CreateChat(Conversation, default, new(), format: "time", schema: shape));
        Assert.Throws<ArgumentException>(() => model.CreateChat(Conversation, default, new(),
            tools: [new("foo", null, default)], schema: shape));
    }

    [Fact]
    public async Task JsonAndSseReturnTheSameConstrainedTextAndCountForcedTokens()
    {
        using var model = Fixture();
        await using var app = Service.Create(model, "q", 0, monitor: false, promptCacheTokens: 256);
        await app.StartAsync();
        using var client = new HttpClient { BaseAddress = new Uri(app.Urls.Single()) };
        var schema = JsonSerializer.Deserialize<JsonElement>(Object);
        Task<HttpResponseMessage> Send(bool stream, int limit) => client.PostAsJsonAsync("v1/chat/completions", new
        {
            model = "q",
            messages = Conversation,
            stream,
            temperature = 0,
            max_tokens = limit,
            response_format = new { type = "json_schema", json_schema = new { name = "answer", schema, strict = true } }
        });
        using var rejected = await Send(true, 3);
        Assert.Equal(HttpStatusCode.BadRequest, rejected.StatusCode);
        Assert.Contains("response_format", await rejected.Content.ReadAsStringAsync());

        using var response = await Send(false, 128);
        var json = await response.EnsureSuccessStatusCode().Content.ReadFromJsonAsync<JsonElement>();
        var answer = json.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString()!;
        Assert.True(ToolArguments.Validate(schema, JsonSerializer.Deserialize<JsonElement>(answer)));
        Assert.Equal(answer.Length + 1, json.GetProperty("usage").GetProperty("completion_tokens").GetInt32());

        using var sse = await Send(true, 128);
        var body = await sse.EnsureSuccessStatusCode().Content.ReadAsStringAsync();
        var chunks = body.Split('\n').Where(l => l.StartsWith("data: {", StringComparison.Ordinal))
            .Select(l => JsonSerializer.Deserialize<JsonElement>(l[6..]).GetProperty("choices")[0]).ToArray();
        Assert.Equal(answer, string.Concat(chunks.Select(c => c.GetProperty("delta").TryGetProperty("content", out var v)
            ? v.GetString() : "")));
        Assert.Equal("stop", chunks[^1].GetProperty("finish_reason").GetString());
        Assert.EndsWith("data: [DONE]\n\n", body);
        await app.StopAsync();
    }
}
