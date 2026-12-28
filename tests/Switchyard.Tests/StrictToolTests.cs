using System.Net;
using System.Net.Http.Json;
using System.Text.Json;

namespace Switchyard.Tests;

public sealed class StrictToolTests : IDisposable
{
    private readonly string path = Path.GetTempFileName();
    public void Dispose() => File.Delete(path);

    [Theory]
    [InlineData("120e-1", true)]
    [InlineData("-12.00", true)]
    [InlineData("12.300e+1", true)]
    [InlineData("123456789123456789123456789123456789123456789", true)]
    [InlineData("0.1e999999999999999999999999", true)]
    [InlineData("-0.000e-999999999999999999999999", true)]
    [InlineData("1.00000000000000000000000000000001", false)]
    [InlineData("1.2300e1", false)]
    [InlineData("1e-100", false)]
    [InlineData("-20e-999999999999999999999999", false)]
    public void IntegerValidationIsExactAcrossDecimalAndExponentForms(string value, bool valid)
    {
        var number = JsonElement.Parse(value);
        Assert.Equal(valid, ToolArguments.Validate(JsonElement.Parse("""{"type":"integer"}"""), number));
    }

    [Theory]
    [InlineData("123e12", "123000000000000", true)]
    [InlineData("123e999999999999999999999999", "123e999999999999999999999998", false)]
    [InlineData("123e999999999999999999999999", "123e999999999999999999999999", true)]
    [InlineData("9007199254740992", "9007199254740993", false)]
    public void NumericConstantsDoNotLosePrecision(string expected, string actual, bool matches)
    {
        var schema = JsonElement.Parse($$"""{"type":"integer","const":{{expected}}}""");
        _ = OutputSchema.Compile(schema);
        Assert.Equal(matches, ToolArguments.Validate(schema, JsonElement.Parse(actual)));
        var choices = JsonElement.Parse($$"""{"type":"integer","enum":[{{expected}}]}""");
        _ = OutputSchema.Compile(choices);
        Assert.Equal(matches, ToolArguments.Validate(choices, JsonElement.Parse(actual)));
    }

    private static object Rows(int min = 1, int max = 2) => new
    {
        type = "object",
        properties = new
        {
            rows = new
            {
                type = "array",
                minItems = min,
                maxItems = max,
                items = new
                {
                    type = "object",
                    properties = new { n = new { type = "integer" }, tag = new { type = "string", @const = "ok" } },
                    required = new[] { "n", "tag" },
                    additionalProperties = false
                }
            }
        },
        required = new[] { "rows" },
        additionalProperties = false
    };

    [Theory]
    [InlineData("""{"rows":[{"n":12.00,"tag":"ok"}]}""", true)]
    [InlineData("""{"rows":[{"n":1,"tag":"ok"},{"n":2,"tag":"ok"}]}""", true)]
    [InlineData("""{"rows":[]}""", false)]
    [InlineData("""{"rows":[{"n":1,"tag":"ok"},{"n":2,"tag":"ok"},{"n":3,"tag":"ok"}]}""", false)]
    [InlineData("""{"rows":[{"n":1e-999,"tag":"ok"}]}""", false)]
    [InlineData("""{"rows":[{"n":1,"tag":"bad"}]}""", false)]
    [InlineData("""{"rows":[{"n":1}]}""", false)]
    [InlineData("""{"rows":[{"n":1,"tag":"ok","extra":1}]}""", false)]
    public void ChecksEveryNestedRowAndBothBounds(string arguments, bool valid)
    {
        var schema = JsonSerializer.SerializeToElement(Rows());
        _ = OutputSchema.Compile(schema);
        Assert.Equal(valid, ToolArguments.Validate(schema, JsonElement.Parse(arguments)));
    }

    [Fact]
    public async Task StrictSchemasRejectUnsupportedDefinitionsBeforeStreamingAndValidateEveryCall()
    {
        const string first = """<tool_call>{"name":"sum","arguments":{"rows":[{"n":1,"tag":"ok"}]}}</tool_call>""";
        const string second = """<tool_call>{"name":"sum","arguments":{"rows":[{"n":2,"tag":"ok"},{"n":3,"tag":"ok"}]}}</tool_call>""";
        MoeFixture.Write(path, generated: [first, second]);
        using var file = new Gguf(path);
        using var model = new TransformerModel(file);
        await using var app = Service.Create(model, "q", 0, monitor: false);
        await app.StartAsync();
        using var client = new HttpClient { BaseAddress = new Uri(app.Urls.Single()) };
        Task<HttpResponseMessage> Send(object parameters, bool stream) =>
            client.PostAsJsonAsync("v1/chat/completions", new
            {
                model = "q",
                messages = new[] { new { role = "user", content = "Add" } },
                tools = new[] { new { type = "function", function = new { name = "sum", parameters, strict = true } } },
                stream,
                temperature = 0,
                max_tokens = 16
            });

        object[] unsupported = [
            new { type = "integer" },
            new { type = "object", properties = new { } },
            new { type = "object", properties = new { }, required = Array.Empty<string>(), additionalProperties = true },
            new { type = "object", properties = new { optional = new { type = "string" } },
                required = Array.Empty<string>(), additionalProperties = false },
            new { type = "object", properties = new { label = new { type = "string", pattern = "^x" } },
                required = new[] { "label" }, additionalProperties = false },
            new { type = "object", properties = new { n = new { type = "number", minimum = 0 } },
                required = new[] { "n" }, additionalProperties = false },
            Rows(min: 3),
            Rows(max: 33)
        ];
        foreach (var schema in unsupported)
        {
            using var invalid = await Send(schema, true);
            Assert.Equal(HttpStatusCode.BadRequest, invalid.StatusCode);
            var error = (await invalid.Content.ReadFromJsonAsync<JsonElement>()).GetProperty("error");
            Assert.Equal("tools", error.GetProperty("param").GetString());
            Assert.Equal("unsupported_option", error.GetProperty("code").GetString());
        }
        using var success = await Send(Rows(), false);
        var body = await success.EnsureSuccessStatusCode().Content.ReadFromJsonAsync<JsonElement>();
        var choice = body.GetProperty("choices")[0];
        Assert.Equal("tool_calls", choice.GetProperty("finish_reason").GetString());
        Assert.Equal(2, choice.GetProperty("message").GetProperty("tool_calls").GetArrayLength());

        using var rejected = await Send(Rows(max: 1), false);
        Assert.Equal(HttpStatusCode.InternalServerError, rejected.StatusCode);
        using var stream = await Send(Rows(max: 1), true);
        var events = await stream.Content.ReadAsStringAsync();
        Assert.Contains("invalid_tool_call", events);
        Assert.DoesNotContain("\"tool_calls\"", events);
        Assert.DoesNotContain("sum", events);
        Assert.DoesNotContain("[DONE]", events);
        await app.StopAsync();
    }
}
