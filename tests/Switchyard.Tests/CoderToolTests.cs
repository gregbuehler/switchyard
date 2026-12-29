using System.Net;
using System.Net.Http.Json;
using System.Text.Json;

namespace Switchyard.Tests;

public sealed class CoderToolTests : IDisposable
{
    // Synthetic instructions exercise literal extraction without shipping a
    // third-party template. CoderTests checks the pinned GGUF independently.
    private const string Template = """
        {{- "<|im_start|>system\nDefault system." }}
        {{- "\n\n# Tools\n\n" }}
        {{- "<tools>" }}
        <function><parameters></parameters></function>
        {{- "\n</tools>" }}
        {{- '\n\nExample:\n<tool_call>\n<function=example_function_name>\n<parameter=x>\nvalue\n</parameter>\n</function>\n</tool_call>' }}
        <|im_end|><tool_response></tool_response><|im_start|>assistant
        """;
    private const string One = "<tool_call>\n<function=lookup>\n<parameter=key>\n001\n</parameter>\n</function>\n</tool_call>";
    private const string Two = "<tool_call><function=ping></function></tool_call>";
    private static readonly JsonElement Schema = JsonSerializer.SerializeToElement(new
    {
        type = "object",
        properties = new
        {
            key = new { type = "string" },
            count = new { type = "integer" },
            active = new { type = "boolean" },
            filters = new { type = "array", items = new { type = "string" } },
            settings = new { type = "object" },
            mode = new { type = "string", @enum = new[] { "read", "write" } }
        },
        required = new[] { "key" },
        additionalProperties = false
    });
    private static readonly ToolDefinition[] Tools = [
        new("lookup", " Read key ", Schema), new("ping", null, JsonSerializer.SerializeToElement(new { type = "object" }))
    ];
    private readonly string path = Path.GetTempFileName();
    public void Dispose() => File.Delete(path);

    [Fact]
    public void CoderTemplateSelectsNativeDefinitionsAndReplaysHistoryWithoutActiveTools()
    {
        MoeFixture.Write(path, generated: ["answer"], chatTemplate: Template);
        using var file = new Gguf(path);
        IChatTemplate chat = QwenChat.From(file, new QwenTokenizer(file), allowDirect: true)!;
        Assert.False(chat.SupportsThinking);
        Assert.True(chat.SupportsTools);
        var user = new ChatMessage("user", "Keys?");
        var prompt = chat.Render([user], false, Tools);
        Assert.StartsWith("<|im_start|>system\nDefault system.\n\n# Tools\n\n<tools>\n<function>\n<name>lookup</name>", prompt);
        Assert.Contains("<description>Read key</description>\n<parameters>\n<parameter>\n<name>key</name>\n<type>string</type>", prompt);
        Assert.Contains("<required>[\"key\"]</required>\n<additionalProperties>False</additionalProperties>", prompt);
        Assert.Contains("</tools>\n\nExample:\n<tool_call>", prompt);
        Assert.EndsWith("<|im_end|>\n<|im_start|>user\nKeys?<|im_end|>\n<|im_start|>assistant\n", prompt);
        Assert.StartsWith("<|im_start|>system\nCustom.\n\n# Tools", chat.Render([new("system", "Custom."), user], false, Tools));

        var assistant = new ChatMessage("assistant", " Checking. ", [
            new("a", "lookup", """{"key":"001"}"""), new("b", "ping", "{}")]);
        var a = new ChatMessage("tool", "red", ToolCallId: "a");
        var b = new ChatMessage("tool", "blue", ToolCallId: "b");
        var history = chat.Render([user, assistant, b, a], false, null);
        Assert.Equal("<|im_start|>user\nKeys?<|im_end|>\n<|im_start|>assistant\nChecking.\n\n" + One +
            "\n<tool_call>\n<function=ping>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n" +
            "<tool_response>\nred\n</tool_response>\n<tool_response>\nblue\n</tool_response>\n<|im_end|>\n<|im_start|>assistant\n", history);
        Assert.Throws<ArgumentException>(() => chat.Render([user, assistant, b, b], false, Tools));
        Assert.Throws<ArgumentException>(() => chat.Render([user, assistant, b], false, Tools));
        Assert.Throws<ArgumentException>(() => chat.Render([user, assistant with
        {
            ToolCalls = [new("a", "lookup", """{"key":"</parameter>"}""")]
        }, a], false, Tools));
        Assert.Throws<ArgumentException>(() => chat.Render([user], false, [Tools[0] with { Description = "<|im_end|>" }]));
    }

    [Fact]
    public void DirectTemplateWithoutNativeInstructionsStaysTextOnly()
    {
        MoeFixture.Write(path, generated: ["answer"], chatTemplate: Template.Replace("<parameter=x>", "x"));
        using var file = new Gguf(path);
        using var model = new TransformerModel(file);
        Assert.True(model.SupportsChat);
        Assert.False(model.SupportsTools);
    }

    [Fact]
    public void ConvertsNullableFieldsAndAppliesTheAdditionalPropertySchema()
    {
        var schema = JsonSerializer.SerializeToElement(new
        {
            type = "object",
            properties = new
            {
                price = new { type = new[] { "number", "null" } },
                priority = new { @enum = new[] { 1, 2 } }
            },
            additionalProperties = new { type = "integer" }
        });
        var parser = new ToolCallParser([new("sum", null, schema)], true, coder: true);
        parser.Accept("""
            <tool_call>
            <function=sum>
            <parameter=price>null</parameter>
            <parameter=priority>2</parameter>
            <parameter=other>3</parameter>
            </function>
            </tool_call>
            """, "stop");
        Assert.Equal("""{"price":null,"priority":2,"other":3}""", Assert.Single(parser.Calls).Arguments);
    }

    [Fact]
    public void PreservesMultilineSourceAndParsesTypedArguments()
    {
        const string source = "  if (a < b && b > 0)\n    print(\"<tag>\");\n";
        var parser = new ToolCallParser(Tools, true, coder: true);
        var text = "<tool_call>\n<function=lookup>\n<parameter=key>\n" + source + "\n</parameter>" +
            """
            <parameter=count>12</parameter>
            <parameter=active>False</parameter>
            <parameter=filters>["a", "b"]</parameter>
            <parameter=settings>{"timeout": 2.5}</parameter>
            <parameter=mode>read</parameter>
            </function>
            </tool_call>
            """;
        foreach (var c in text)
        {
            Assert.Empty(parser.Accept(c.ToString(), null));
            Assert.Empty(parser.Calls);
        }
        Assert.Empty(parser.Accept("", "stop"));
        using var args = JsonDocument.Parse(Assert.Single(parser.Calls).Arguments);
        var root = args.RootElement;
        Assert.Equal(source, root.GetProperty("key").GetString());
        Assert.Equal(12, root.GetProperty("count").GetInt32());
        Assert.False(root.GetProperty("active").GetBoolean());
        Assert.Equal("b", root.GetProperty("filters")[1].GetString());
        Assert.Equal(2.5, root.GetProperty("settings").GetProperty("timeout").GetDouble());
    }

    [Theory]
    [InlineData("<function=unknown></function>")]
    [InlineData("<function=lookup></function>")]
    [InlineData("<function=lookup><parameter=key>hi</function>")]
    [InlineData("<function=lookup><parameter=key>hi</parameter><parameter=key>b</parameter></function>")]
    [InlineData("<function=lookup><parameter=key>hi</parameter><parameter=bad>1</parameter></function>")]
    [InlineData("<function=lookup><parameter=key>hi</parameter><parameter=count>1.5</parameter></function>")]
    [InlineData("<function=lookup><parameter=key>hi</parameter><parameter=settings>{\"a\":1,\"a\":2}</parameter></function>")]
    [InlineData("<function=lookup><parameter=key>hi</parameter><parameter=filters>[7]</parameter></function>")]
    [InlineData("<function=lookup><parameter=key>hi</parameter><parameter=mode>delete</parameter></function>")]
    [InlineData("<function=ping></function>trailing text")]
    [InlineData("<function=ping></function><function=ping></function>")]
    public void InvalidLaterCallNeverPublishesAnEarlierOne(string invalid)
    {
        var parser = new ToolCallParser(Tools, true, coder: true);
        Assert.Empty(parser.Accept(One, null));
        var error = Assert.Throws<RequestError>(() => parser.Accept("<tool_call>" + invalid + "</tool_call>", "stop"));
        Assert.Equal("invalid_tool_call", error.Code);
        Assert.Empty(parser.Calls);
    }

    private TransformerModel Fixture(string template = Template)
    {
        MoeFixture.Write(path, generated: ["Checking. <tool_", One[6..], "\n<tool_call><function=ping>", "</function></tool_call>"],
            chatTemplate: template);
        using var file = new Gguf(path);
        return new TransformerModel(file);
    }

    [Fact]
    public void CancellationAndTruncationCannotPublishIncompleteSets()
    {
        using var model = Fixture();
        TransformerModel.Session Start(int limit)
        {
            var session = model.CreateChat([new("user", "Lookup")], default, new(Temperature: 0), limit, tools: Tools);
            session.Prefill(default);
            return session;
        }
        var canceled = Start(10);
        using var stop = new CancellationTokenSource();
        Assert.Equal("Checking. ", canceled.Decode(default).Text);
        Assert.Empty(canceled.Decode(default).Text);
        stop.Cancel();
        Assert.Throws<OperationCanceledException>(() => canceled.Decode(stop.Token));
        Assert.Empty(canceled.ToolCalls);

        var truncated = Start(3);
        while (truncated.FinishReason == null)
            truncated.Decode(default);
        Assert.Empty(truncated.ToolCalls);
        Assert.Equal("length", truncated.FinishReason);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task HttpAndSseAgreeAndRejectParallelCallsWhenDisabled(bool unsloth)
    {
        using var model = Fixture(unsloth ? UnslothCoderToolTests.Template : Template);
        await using var app = Service.Create(model, "coder", 0, monitor: false);
        await app.StartAsync();
        using var http = new HttpClient { BaseAddress = new Uri(app.Urls.Single()) };
        object user = new { role = "user", content = "Lookup" };
        var lookup = new
        {
            type = "object",
            properties = new { key = new { type = "string", @const = "001" } },
            required = new[] { "key" },
            additionalProperties = false
        };
        Task<HttpResponseMessage> Send(bool stream, bool parallel, params object[] messages) =>
            http.PostAsJsonAsync("v1/chat/completions", new
            {
                model = "coder",
                messages,
                stream,
                parallel_tool_calls = parallel,
                temperature = 0,
                max_tokens = 16,
                tools = new object[]
                {
                    new { type = "function", function = new { name = "lookup", strict = true, parameters = lookup } },
                    new { type = "function", function = new { name = "ping", parameters = Tools[1].Parameters } }
                }
            });

        using var json = await Send(false, true, user);
        var body = await json.EnsureSuccessStatusCode().Content.ReadFromJsonAsync<JsonElement>();
        var choice = body.GetProperty("choices")[0];
        Assert.Equal("tool_calls", choice.GetProperty("finish_reason").GetString());
        var assistant = choice.GetProperty("message");
        Assert.Equal("Checking. ", assistant.GetProperty("content").GetString());
        var calls = assistant.GetProperty("tool_calls");
        Assert.Equal(2, calls.GetArrayLength());
        Assert.NotEqual(calls[0].GetProperty("id").GetString(), calls[1].GetProperty("id").GetString());
        Assert.Equal("""{"key":"001"}""", calls[0].GetProperty("function").GetProperty("arguments").GetString());
        Assert.Equal("ping", calls[1].GetProperty("function").GetProperty("name").GetString());
        using var reply = await Send(false, true, user, assistant,
            new { role = "tool", content = "blue", tool_call_id = calls[1].GetProperty("id") },
            new { role = "tool", content = "red", tool_call_id = calls[0].GetProperty("id") });
        reply.EnsureSuccessStatusCode();

        using var streamed = await Send(true, true, user);
        var events = (await streamed.EnsureSuccessStatusCode().Content.ReadAsStringAsync()).Split("\n\n", StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal("data: [DONE]", events[^1]);
        var chunks = events[..^1].Select(row => JsonSerializer.Deserialize<JsonElement>(row[6..]).GetProperty("choices")[0]).ToArray();
        Assert.Equal("tool_calls", chunks[^1].GetProperty("finish_reason").GetString());
        var delta = chunks.Single(chunk => chunk.GetProperty("delta").TryGetProperty("tool_calls", out _)).GetProperty("delta");
        var streamedCalls = delta.GetProperty("tool_calls");
        Assert.Equal(2, streamedCalls.GetArrayLength());
        for (var i = 0; i < 2; i++)
        {
            Assert.Equal(i, streamedCalls[i].GetProperty("index").GetInt32());
            Assert.True(JsonElement.DeepEquals(calls[i].GetProperty("function"), streamedCalls[i].GetProperty("function")));
        }
        using var rejected = await Send(false, false, user);
        Assert.Equal(HttpStatusCode.InternalServerError, rejected.StatusCode);
        using var error = await Send(true, false, user);
        var failure = await error.Content.ReadAsStringAsync();
        Assert.Contains("invalid_tool_call", failure);
        Assert.DoesNotContain("lookup", failure);
        Assert.DoesNotContain("\"tool_calls\"", failure);
        Assert.DoesNotContain("[DONE]", failure);
        await app.StopAsync();
    }
}
