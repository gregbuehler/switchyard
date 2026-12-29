using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace Switchyard.Tests;

public sealed class UnslothCoderToolTests
{
    // Synthetic structural markers. Full instructions stay in the model.
    internal const string Template = """
        {% macro render_item_list(items, tag) %}
        {{- "<|im_start|>system\nDefault." }}
        {{- "\n\nYou have access to the following functions:\n\n" }}
        {{- "<tools>" }}
        <function><parameters>
        {{- render_item_list(param_fields.enum, 'enum') }}
        {{- render_item_list(tool.parameters.required, 'required') }}
        </parameters></function>
        {{- "\n</tools>" }}
        {{- '\n\nUse <tool_call><function=test><parameter=x>1</parameter></function></tool_call>' }}
        {{ args_value | string }}
        <|im_end|><tool_response></tool_response><|im_start|>assistant
        """;

    private static readonly ToolDefinition[] Tools = [
        new("lookup", " Look up ", JsonSerializer.SerializeToElement(new
        {
            type = "object",
            properties = new
            {
                key = new { type = new[] { "string", "null" }, description = " key ", @enum = new[] { "red", "blue" } },
                count = new { type = "integer", @enum = new[] { 2, 3 } },
                options = new { type = "object", required = new[] { "value" }, properties = new { value = new { type = "boolean" } } },
                paths = new { type = "array", items = new { type = "string" }, maxItems = 3 }
            },
            required = new[] { "key", "options" },
            additionalProperties = false
        })),
        new("ping", null, JsonSerializer.SerializeToElement(new { type = "object", properties = new { }, required = Array.Empty<string>() }))
    ];

    private static readonly ChatMessage[] Messages = [
        new("user", "hello"),
        new("assistant", " Intro  ", [
            new("1", "lookup", """{"key":"red","count":2,"options":{"value":false},"paths":["a'b","β\n2"]}"""),
            new("2", "ping", "{}")]),
        new("tool", "one", ToolCallId: "1"),
        new("tool", "two", ToolCallId: "2")
    ];

    [Fact]
    public void NativeListsAndHistoryUseTheirOwnRenderingRules()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, generated: ["answer"], chatTemplate: Template);
            using var file = new Gguf(path);
            IChatTemplate chat = QwenChat.From(file, new QwenTokenizer(file), allowDirect: true)!;
            Assert.True(chat.SupportsTools);
            Assert.False(chat.SupportsThinking);
            var text = chat.Render(Messages, false, Tools);
            Assert.StartsWith("<|im_start|>system\nDefault.\n\nYou have access to the following functions:\n\n<tools>", text);
            Assert.Contains("<type>['string', 'null']</type>\n<description>key</description>\n<enum>[`red`, `blue`]</enum>", text);
            Assert.Contains("<enum>[2, 3]</enum>", text);
            Assert.Contains("<properties>{\"value\": {\"type\": \"boolean\"}}</properties>\n<required>[`value`]</required>", text);
            Assert.Contains("<required>[`key`, `options`]</required>\n</parameters>", text);
            Assert.Contains("<name>ping</name>\n<description></description>\n<parameters>\n</parameters>", text);
            Assert.DoesNotContain("additionalProperties", text);
            Assert.Contains("<parameter=options>\n{'value': False}\n</parameter>", text);
            Assert.Contains("<parameter=paths>\n[\"a'b\", 'β\\n2']\n</parameter>", text);
            Assert.DoesNotContain("<tools>", chat.Render(Messages, false, null));
            Assert.Throws<ArgumentException>(() => chat.Render(Messages, false, [
                new("ping", null, JsonSerializer.SerializeToElement(new { required = new[] { "</tool_call>" } }))]));
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void SimilarHeaderWithoutTheKnownMacroDoesNotEnableTools()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, generated: ["answer"], chatTemplate: Template.Replace("render_item_list", "unknown"));
            using var file = new Gguf(path);
            Assert.Null(CoderTools.From(file));
        }
        finally { File.Delete(path); }
    }

    private static readonly string? ModelPath = Environment.GetEnvironmentVariable("SWITCHYARD_UNSLOTH_CODER_GGUF");

    private sealed class UnslothFactAttribute : FactAttribute
    {
        public UnslothFactAttribute()
        {
            if (ModelPath == null)
                Skip = "Point SWITCHYARD_UNSLOTH_CODER_GGUF at the pinned Unsloth Coder GGUF to check prompt parity.";
        }
    }

    [UnslothFact]
    public void PinnedUnslothPromptsMatchIndependentJinja()
    {
        using var file = new Gguf(ModelPath!);
        IChatTemplate chat = QwenChat.From(file, new QwenTokenizer(file), allowDirect: true)!;
        static string Hash(string text) => Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));
        // b17cb02dd882d5b6ab62fc777ad2995f19668350 UD-Q4_K_XL. Jinja
        // trim_blocks, lstrip_blocks, add_generation_prompt, Transformers' tojson.
        Assert.Equal("87710339d25b4e789c1d723f93c91ee861a86d305bb3d20a845536f251d6ea8a", Hash(file.Get<string>("tokenizer.chat_template")));
        Assert.Equal("c036715d77dc774b840bf421fb484f63b243811cce2d7167aa9af72b9c8b9df7", Hash(chat.Render(Messages, false, Tools)));
        Assert.Equal("703baf3fc22d6f924a7e3f4d5225b56b6b69399548ab36867355a76cead4007f",
            Hash(chat.Render([new("system", "Custom."), .. Messages], false, Tools)));
        Assert.Equal("e9baeb88005a8f8045ecc4b90877e0f870b1ac73ea8699b6ea822a66d9a3079b", Hash(chat.Render(Messages, false, null)));
        Assert.Equal("38452b9ab8328fb95ddef0162f3089cdf11e3301aab6f1c8fe8e3dfd43426b3b", Hash(chat.Render(Messages[..1], false, null)));
    }
}
