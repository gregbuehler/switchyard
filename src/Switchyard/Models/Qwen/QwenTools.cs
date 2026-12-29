using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Switchyard;

// Read the fixed instructions around the tool definitions from the GGUF.
// Never execute the template as code. Only Coder supplies a fallback system role.
internal sealed record QwenTools(string Before, string After, string? DefaultSystem = null, bool Unsloth = false)
{
    public bool Coder => DefaultSystem != null;
    private static readonly JsonSerializerOptions Json = new() { DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull };

    public static QwenTools? From(Gguf file)
    {
        var template = file.Get("tokenizer.chat_template", "");
        if (!template.Contains("<tool_response>", StringComparison.Ordinal) ||
            !template.Contains("tool | tojson", StringComparison.Ordinal))
            return null;
        string? before = null, after = null;
        foreach (var line in template.Split('\n'))
        {
            var text = line.Trim();
            if (!text.StartsWith("{{- \"", StringComparison.Ordinal) || !text.EndsWith("\" }}", StringComparison.Ordinal))
                continue;
            try
            {
                if (text.Contains("# Tools", StringComparison.Ordinal) && text.Contains("<tools>", StringComparison.Ordinal))
                    before = JsonSerializer.Deserialize<string>(text[4..^3]);
                if (text.Contains("</tools>", StringComparison.Ordinal) && text.Contains("</tool_call>", StringComparison.Ordinal))
                    after = JsonSerializer.Deserialize<string>(text[4..^3]);
            }
            catch (JsonException)
            {
                return null;
            }
        }
        return before != null && after != null ? new(before, after) : null;
    }

    public void Render(StringBuilder prompt, IReadOnlyList<ToolDefinition> tools)
    {
        prompt.Append(Before);
        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (var tool in tools)
        {
            if (!ToolDefinition.ValidName(tool.Name) || !names.Add(tool.Name) || tool.Parameters.ValueKind != JsonValueKind.Object)
                throw new ArgumentException("Expected unique function names and JSON Schema objects.", "tools");
            if (Coder)
            {
                CoderTools.Definition(prompt, tool, Unsloth);
                continue;
            }
            var function = new { name = tool.Name, description = tool.Description, parameters = tool.Parameters };
            prompt.Append('\n').Append(JsonSerializer.Serialize(new { type = "function", function }, Json));
        }
        prompt.Append(After);
    }

    public static void History(StringBuilder prompt, ToolCall[] calls, IReadOnlyList<ChatMessage> messages,
        ref int index, HashSet<string> ids, bool hasText, QwenTools? template)
    {
        var coder = template?.Coder == true;
        if (calls.Length == 0)
            throw new ArgumentException("Expected assistant function calls.", "messages");
        if (hasText && coder)
            prompt.Append('\n');
        foreach (var call in calls)
        {
            if (!ToolDefinition.ValidName(call.Name) || string.IsNullOrWhiteSpace(call.Id) || !ids.Add(call.Id))
                throw new ArgumentException("Expected a function name and unique call ID.", "messages");
            try
            {
                using var args = JsonDocument.Parse(call.Arguments, new JsonDocumentOptions { AllowDuplicateProperties = false });
                if (args.RootElement.ValueKind != JsonValueKind.Object)
                    throw new JsonException();
                if (hasText)
                    prompt.Append('\n');
                if (coder)
                    CoderTools.History(prompt, call.Name, args.RootElement, template!.Unsloth);
                else
                    prompt.Append("<tool_call>\n{\"name\": \"").Append(call.Name)
                        .Append("\", \"arguments\": ").Append(JsonSerializer.Serialize(args.RootElement)).Append("}\n</tool_call>");
                hasText = true;
            }
            catch (JsonException)
            {
                throw new ArgumentException("Expected function arguments to encode one JSON object.", "messages");
            }
        }

        var results = new Dictionary<string, string>(StringComparer.Ordinal);
        for (var i = 0; i < calls.Length; i++)
        {
            if (++index >= messages.Count || messages[index] is not { Role: "tool", ToolCalls: null, ToolCallId: { } id } result ||
                !results.TryAdd(id, result.Content))
                throw new ArgumentException("Expected one tool result per assistant call.", "messages");
        }
        prompt.Append("<|im_end|>\n<|im_start|>user");
        foreach (var call in calls)
        {
            if (!results.TryGetValue(call.Id, out var text))
                throw new ArgumentException("Unmatched tool result ID.", "messages");
            QwenChat.CheckContent(text);
            if (text.Contains("<tool_response>") || text.Contains("</tool_response>"))
                throw new ArgumentException("Tool results cannot include response delimiters.", "messages");
            prompt.Append("\n<tool_response>\n").Append(text).Append("\n</tool_response>");
        }
        if (coder)
            prompt.Append('\n');
    }
}

// Allow ordinary content to stream until the first native marker. All calls
// are validated together, so no partial or later-invalid set can be executed.
internal sealed class ToolCallParser(IReadOnlyList<ToolDefinition> tools, bool parallel, bool coder = false)
{
    private const string Start = "<tool_call>";
    private const string End = "</tool_call>";
    private string pending = "";
    private StringBuilder? body;
    public ToolCall[] Calls { get; private set; } = [];

    // A streaming error may follow visible content. Never include a raw
    // argument, model-generated name or partial call in the error event.
    internal static RequestError Invalid(string reason) =>
        new($"Invalid function call from model. {reason}", "invalid_tool_call", status: 500);

    public string Accept(string text, string? finish)
    {
        if (body == null)
        {
            text = pending + text;
            pending = "";
            var index = text.IndexOf(Start, StringComparison.Ordinal);
            if (index < 0)
            {
                for (var k = Math.Min(text.Length, Start.Length - 1); k > 0; k--)
                {
                    if (!Start.AsSpan().StartsWith(text.AsSpan(^k..), StringComparison.Ordinal))
                        continue;
                    if (finish == "stop")
                        return text;
                    pending = text[^k..];
                    return text[..^k];
                }
                return text;
            }
            body = new StringBuilder();
            body.Append(text.AsSpan(index));
            text = text[..index];
        }
        else
        {
            body.Append(text);
            text = "";
        }
        if (finish == null)
            return text;

        try
        {
            Calls = Parse(body.ToString(), finish == "length");
        }
        catch (JsonException)
        {
            throw Invalid("Expected valid JSON argument values.");
        }
        return text;
    }

    private ToolCall[] Parse(ReadOnlySpan<char> rest, bool limited)
    {
        var calls = new List<ToolCall>();
        while (!rest.IsEmpty)
        {
            if (limited && Start.AsSpan().StartsWith(rest, StringComparison.Ordinal))
                return [];
            if (!rest.StartsWith(Start, StringComparison.Ordinal))
                throw Invalid("Unexpected text after a function call.");
            rest = rest[Start.Length..];
            var end = rest.IndexOf(End, StringComparison.Ordinal);
            if (limited && end < 0)
                return [];
            if (end < 0)
                throw Invalid("The call ended without a closing tag.");
            if (!parallel && calls.Count > 0)
                throw Invalid("Multiple calls are disabled for this request.");
            var (tool, args) = coder ? CoderTools.Parse(rest[..end], tools) : ParseJson(rest[..end]);
            if (!ToolArguments.Validate(tool.Parameters, args))
                throw Invalid("Arguments did not match the function schema.");
            calls.Add(new ToolCall("call_" + Guid.NewGuid().ToString("N"), tool.Name, args.GetRawText()));
            rest = rest[(end + End.Length)..].TrimStart();
        }
        return calls.ToArray();
    }

    private (ToolDefinition, JsonElement) ParseJson(ReadOnlySpan<char> text)
    {
        using var doc = JsonDocument.Parse(text.ToString(), new JsonDocumentOptions { AllowDuplicateProperties = false });
        var value = doc.RootElement;
        if (value.ValueKind != JsonValueKind.Object ||
            !value.TryGetProperty("name", out var name) || name.ValueKind != JsonValueKind.String ||
            !value.TryGetProperty("arguments", out var args) || args.ValueKind != JsonValueKind.Object)
            throw new JsonException();
        var tool = tools.FirstOrDefault(t => t.Name == name.GetString()) ?? throw Invalid("Unknown function name.");
        return (tool, args.Clone());
    }
}
