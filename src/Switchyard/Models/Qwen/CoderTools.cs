using System.Buffers;
using System.Globalization;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;

namespace Switchyard;

// Qwen3-Coder uses unquoted <function=name> and <parameter=name> delimiters.
// Values in this model protocol may contain source code, bare
// ampersands, markup and line breaks, so never pass them to an XML reader.
internal static class CoderTools
{
    private static readonly SearchValues<string> Delimiters = SearchValues.Create(
        ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<tool_call>", "</tool_call>",
         "<function=", "</function>", "<parameter=", "</parameter>", "<tool_response>", "</tool_response>"],
        StringComparison.Ordinal);

    private static readonly JsonSerializerOptions Json = new() { Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping };

    public static QwenTools? From(Gguf file)
    {
        var template = file.Get("tokenizer.chat_template", "");
        if (!template.Contains("<tool_response>") || !template.Contains("<tools>") ||
            !template.Contains("</tools>") || !template.Contains("<parameters>"))
            return null;

        // Unsloth's Coder template changes both the instructions and the
        // rendering rules. Check the specific macro uses, not a model name.
        const string unslothHeader = "\n\nYou have access to the following functions:\n\n";
        var unsloth = template.Contains("macro render_item_list(") &&
            template.Contains("render_item_list(param_fields.enum, 'enum')") &&
            template.Contains("render_item_list(tool.parameters.required, 'required')") &&
            template.Contains("args_value | string");
        const string prefix = "<|im_start|>system\n";
        string? system = null, header = null, instructions = null;
        foreach (var line in template.Split('\n'))
        {
            var text = line.Trim();
            if (!text.StartsWith("{{- ", StringComparison.Ordinal) || !text.EndsWith(" }}", StringComparison.Ordinal))
                continue;
            var literal = text[4..^3];
            if (literal.Length < 2 || literal[0] is not ('"' or '\'') || literal[^1] != literal[0])
                continue;
            if (!literal.Contains("<|im_start|>system") && !literal.Contains("# Tools") &&
                !(unsloth && literal.Contains("following functions:")) &&
                !literal.Contains("<function="))
                continue;
            // The supported Coder template uses both quote styles and escaped
            // newlines. Recognize only standalone string literals.
            if (literal[0] == '\'')
                literal = "\"" + literal[1..^1].Replace("\\'", "'").Replace("\"", "\\\"") + "\"";
            try
            {
                var value = JsonSerializer.Deserialize<string>(literal)!;
                if (value.StartsWith(prefix, StringComparison.Ordinal))
                    system = value[prefix.Length..];
                else if (unsloth ? value == unslothHeader : value.Contains("# Tools"))
                    header = value;
                else if (value.Contains("<tool_call>") && value.Contains("<parameter=") && value.Contains("</tool_call>"))
                    instructions = value;
            }
            catch (JsonException)
            {
                return null;
            }
        }
        return system != null && header != null && instructions != null
            ? new QwenTools(header + "<tools>", "\n</tools>" + instructions + "<|im_end|>\n", system, unsloth)
            : null;
    }

    public static void Definition(StringBuilder prompt, ToolDefinition tool, bool unsloth)
    {
        prompt.Append("\n<function>\n<name>").Append(tool.Name).Append("</name>");
        if (unsloth || tool.Description != null)
            Field(prompt, "description", tool.Description?.Trim() ?? "");
        prompt.Append("\n<parameters>");
        if (tool.Parameters.TryGetProperty("properties", out var properties))
        {
            if (properties.ValueKind != JsonValueKind.Object)
                throw new ArgumentException("Expected an object of function properties.", "tools");
            foreach (var property in properties.EnumerateObject())
            {
                var schema = property.Value;
                if (schema.ValueKind != JsonValueKind.Object || !ValidKey(property.Name))
                    throw new ArgumentException("Expected named function parameter schemas.", "tools");
                prompt.Append("\n<parameter>");
                Field(prompt, "name", property.Name);
                if (schema.TryGetProperty("type", out var type))
                {
                    // Both templates use Python's string representation for type unions.
                    if (type.ValueKind == JsonValueKind.String)
                        Field(prompt, "type", type.GetString()!);
                    else if (type.ValueKind == JsonValueKind.Array && type.EnumerateArray().All(t => t.ValueKind == JsonValueKind.String))
                        Field(prompt, "type", PythonRepr(type));
                    else
                        throw new ArgumentException("Expected a string or list of parameter types.", "tools");
                }
                if (schema.TryGetProperty("description", out var description) && description.ValueKind == JsonValueKind.String)
                    Field(prompt, "description", description.GetString()!.Trim());
                if (unsloth)
                    ItemList(prompt, schema, "enum");
                foreach (var extra in schema.EnumerateObject())
                {
                    if (extra.Name is "type" or "description" ||
                        (unsloth ? extra.Name is "enum" or "required" : extra.Name == "name"))
                        continue;
                    Field(prompt, extra.Name, unsloth && extra.Value.ValueKind == JsonValueKind.Array
                        ? PythonRepr(extra.Value) : Value(extra.Value));
                }
                if (unsloth)
                    ItemList(prompt, schema, "required");
                prompt.Append("\n</parameter>");
            }
        }
        if (unsloth)
            ItemList(prompt, tool.Parameters, "required");
        else
            foreach (var field in tool.Parameters.EnumerateObject())
                if (field.Name is not ("type" or "properties"))
                    Field(prompt, field.Name, Value(field.Value));
        prompt.Append("\n</parameters>\n</function>");
    }

    private static void ItemList(StringBuilder prompt, JsonElement schema, string name)
    {
        if (!schema.TryGetProperty(name, out var list))
            return;
        if (list.ValueKind != JsonValueKind.Array)
            throw new ArgumentException($"Expected an array for {name}.", "tools");
        if (list.GetArrayLength() > 0)
            Field(prompt, name, "[" + string.Join(", ", list.EnumerateArray().Select(item =>
                item.ValueKind == JsonValueKind.String ? "`" + item.GetString() + "`" : PythonRepr(item))) + "]");
    }

    private static bool ValidKey(string name) =>
        !string.IsNullOrWhiteSpace(name) && name.AsSpan().IndexOfAny("<>\r\n") < 0;

    private static void Field(StringBuilder prompt, string name, string value)
    {
        if (!ValidKey(name) || value.AsSpan().ContainsAny(Delimiters) ||
            value.Contains("</tools>") || value.Contains("</parameters>") || value.Contains($"</{name}>"))
            throw new ArgumentException("Invalid name or reserved Coder delimiter in function definition.", "tools");
        prompt.Append("\n<").Append(name).Append('>').Append(value).Append("</").Append(name).Append('>');
    }

    public static void History(StringBuilder prompt, string name, JsonElement arguments, bool unsloth)
    {
        prompt.Append("<tool_call>\n<function=").Append(name).Append(">\n");
        foreach (var arg in arguments.EnumerateObject())
        {
            var value = unsloth && arg.Value.ValueKind != JsonValueKind.String ? PythonRepr(arg.Value) : Value(arg.Value);
            if (!ValidKey(arg.Name) || value.AsSpan().ContainsAny(Delimiters))
                throw new ArgumentException("Invalid name or reserved Coder delimiter in function history.", "messages");
            prompt.Append("<parameter=").Append(arg.Name).Append(">\n").Append(value).Append("\n</parameter>\n");
        }
        prompt.Append("</function>\n</tool_call>");
    }

    // Unsloth applies Jinja's |string to past arguments, including nested
    // lists and dictionaries. This is output formatting only. Never evaluate
    // a Python literal when parsing a generated call or a client request.
    private static string PythonRepr(JsonElement value) => value.ValueKind switch
    {
        JsonValueKind.Array => "[" + string.Join(", ", value.EnumerateArray().Select(PythonRepr)) + "]",
        JsonValueKind.Object => "{" + string.Join(", ", value.EnumerateObject().Select(
            item => PythonString(item.Name) + ": " + PythonRepr(item.Value))) + "}",
        JsonValueKind.String => PythonString(value.GetString()!),
        _ => Value(value)
    };

    private static string PythonString(string value)
    {
        var quote = value.Contains('\'') && !value.Contains('"') ? '"' : '\'';
        var text = new StringBuilder().Append(quote);
        foreach (var rune in value.EnumerateRunes())
        {
            var c = rune.Value;
            if (c == quote || c == '\\')
                text.Append('\\').Append((char)c);
            else if (c is '\n' or '\r' or '\t')
                text.Append(c == '\n' ? "\\n" : c == '\r' ? "\\r" : "\\t");
            else if (c != ' ' && Rune.GetUnicodeCategory(rune) is UnicodeCategory.Control or UnicodeCategory.Format or
                UnicodeCategory.LineSeparator or UnicodeCategory.ParagraphSeparator or UnicodeCategory.SpaceSeparator or
                UnicodeCategory.PrivateUse or UnicodeCategory.OtherNotAssigned)
                text.Append(c <= 255 ? $"\\x{c:x2}" : c <= 65535 ? $"\\u{c:x4}" : $"\\U{c:x8}");
            else
                text.Append(rune);
        }
        return text.Append(quote).ToString();
    }

    // Match the native template's scalar string conversion and its JSON
    // formatting for arrays and objects, including spaces between entries.
    private static string Value(JsonElement value) => value.ValueKind switch
    {
        JsonValueKind.String => value.GetString()!,
        JsonValueKind.True => "True",
        JsonValueKind.False => "False",
        JsonValueKind.Null => "None",
        _ => JsonValue(value)
    };

    private static string JsonValue(JsonElement value) => value.ValueKind switch
    {
        JsonValueKind.Array => "[" + string.Join(", ", value.EnumerateArray().Select(JsonValue)) + "]",
        JsonValueKind.Object => "{" + string.Join(", ", value.EnumerateObject().Select(
            item => JsonSerializer.Serialize(item.Name, Json) + ": " + JsonValue(item.Value))) + "}",
        _ => JsonSerializer.Serialize(value, Json)
    };

    public static (ToolDefinition, JsonElement) Parse(ReadOnlySpan<char> content, IReadOnlyList<ToolDefinition> tools)
    {
        var rest = content.Trim();
        var name = ReadName(ref rest, "<function=");
        var tool = tools.FirstOrDefault(t => t.Name == name) ?? throw ToolCallParser.Invalid("Unknown function name.");
        var arguments = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
        tool.Parameters.TryGetProperty("properties", out var properties);
        tool.Parameters.TryGetProperty("additionalProperties", out var additional);
        rest = rest.TrimStart();
        while (!rest.SequenceEqual("</function>"))
        {
            var key = ReadName(ref rest, "<parameter=");
            var end = rest.IndexOf("</parameter>", StringComparison.Ordinal);
            if (end < 0)
                throw ToolCallParser.Invalid("Missing Coder parameter closing tag.");
            var text = rest[..end];
            if (text.ContainsAny(Delimiters))
                throw ToolCallParser.Invalid("Reserved Coder delimiter inside a parameter.");
            // Remove exactly the two framing line breaks, never the
            // indentation or trailing whitespace of code supplied as a string.
            if (text.StartsWith("\r\n")) text = text[2..];
            else if (text.StartsWith("\n")) text = text[1..];
            if (text.EndsWith("\r\n")) text = text[..^2];
            else if (text.EndsWith("\n")) text = text[..^1];
            var schema = properties.ValueKind == JsonValueKind.Object && properties.TryGetProperty(key, out var property)
                ? property : additional;
            if (!arguments.TryAdd(key, Argument(text, schema)))
                throw ToolCallParser.Invalid("A parameter appeared more than once.");
            rest = rest[(end + "</parameter>".Length)..].TrimStart();
        }
        return (tool, JsonSerializer.SerializeToElement(arguments));
    }

    private static string ReadName(ref ReadOnlySpan<char> rest, string prefix)
    {
        if (!rest.StartsWith(prefix, StringComparison.Ordinal))
            throw ToolCallParser.Invalid("Expected Coder function or parameter tags.");
        var end = rest.IndexOf('>');
        if (end < prefix.Length)
            throw ToolCallParser.Invalid("Incomplete Coder tag.");
        var name = rest[prefix.Length..end].ToString();
        if (!ValidKey(name))
            throw ToolCallParser.Invalid("Invalid name in a Coder tag.");
        rest = rest[(end + 1)..];
        return name;
    }

    private static JsonElement Argument(ReadOnlySpan<char> text, JsonElement schema)
    {
        // A numeric-looking filename and a string containing JSON are still
        // strings. Parse structured values only if the schema asks for them.
        if (schema.ValueKind != JsonValueKind.Object)
            return JsonSerializer.SerializeToElement(text.ToString());
        if (!schema.TryGetProperty("type", out var type))
        {
            var literal = JsonSerializer.SerializeToElement(text.ToString());
            if (ToolArguments.Validate(schema, literal))
                return literal;
        }
        else if ((type.ValueKind == JsonValueKind.String && type.ValueEquals("string")) ||
            (type.ValueKind == JsonValueKind.Array && type.EnumerateArray().Any(t => t.ValueKind == JsonValueKind.String && t.ValueEquals("string"))))
            return JsonSerializer.SerializeToElement(text.ToString());
        var json = text.Trim() switch
        {
            "True" => "true",
            "False" => "false",
            "None" => "null",
            _ => text.ToString()
        };
        using var doc = JsonDocument.Parse(json, new JsonDocumentOptions { AllowDuplicateProperties = false });
        return doc.RootElement.Clone();
    }
}
