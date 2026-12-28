using System.Text;
using System.Text.Json;

namespace Switchyard;

// A closed subset with one deterministic property order. Compile structural
// constraints before touching the model. A session binds literals to its own
// vocabulary, so one schema can be reused with different byte-level BPEs.
internal sealed class OutputSchema
{
    private readonly JsonElement root;
    private OutputSchema(JsonElement root) => this.root = root;

    internal static ArgumentException Invalid(string detail) => new(detail, "response_format");

    internal static OutputSchema Compile(JsonElement schema)
    {
        if (schema.ValueKind == JsonValueKind.Undefined)
            throw Invalid("Missing schema.");
        if (Encoding.UTF8.GetByteCount(schema.GetRawText()) > 32768)
            throw Invalid("Schema exceeds 32 KiB.");
        int budget = 4096;
        Validate(schema, 0, ref budget);
        return new OutputSchema(schema.Clone());
    }

    private static void Validate(JsonElement field, int depth, ref int budget)
    {
        if (depth > 12 || --budget < 0)
            throw Invalid("Schema expansion exceeds the limit.");
        if (field.ValueKind != JsonValueKind.Object || !field.TryGetProperty("type", out var kind) ||
            kind.ValueKind != JsonValueKind.String)
            throw Invalid("Each schema node needs a single type.");
        var type = kind.GetString();
        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (var p in field.EnumerateObject())
        {
            if (!names.Add(p.Name))
                throw Invalid("Duplicate schema keyword.");
            if (p.Name is "type" or "description" or "title" ||
                type == "object" && p.Name is "properties" or "required" or "additionalProperties" ||
                type == "array" && p.Name is "items" or "minItems" or "maxItems" ||
                type is not ("array" or "object") && p.Name is "enum" or "const")
                continue;
            throw Invalid($"Unsupported schema keyword '{p.Name}'.");
        }

        if (type == "object")
        {
            if (!field.TryGetProperty("properties", out var properties) || properties.ValueKind != JsonValueKind.Object ||
                !field.TryGetProperty("additionalProperties", out var extra) || extra.ValueKind != JsonValueKind.False ||
                !field.TryGetProperty("required", out var required) || required.ValueKind != JsonValueKind.Array)
                throw Invalid("Objects need properties, required and additionalProperties=false.");
            var keys = new HashSet<string>(StringComparer.Ordinal);
            foreach (var key in required.EnumerateArray())
                if (key.ValueKind != JsonValueKind.String || !keys.Add(key.GetString()!))
                    throw Invalid("Expected unique names in required.");
            foreach (var p in properties.EnumerateObject())
            {
                if (!keys.Remove(p.Name))
                    throw Invalid("Every property must be unique and required.");
                Validate(p.Value, depth + 1, ref budget);
            }
            if (keys.Count > 0)
                throw Invalid("Missing required property definition.");
        }
        else if (type == "array")
        {
            if (!field.TryGetProperty("items", out var items) || !Bound(field, "maxItems", out var max) ||
                max is < 1 or > 32 || !Bound(field, "minItems", out var min) || min < 0 || min > max)
                throw Invalid("Arrays require items and maxItems between 1 and 32, with optional minItems.");
            int start = budget;
            Validate(items, depth + 1, ref budget);
            budget = start - (start - budget) * max;
            if (budget < 0)
                throw Invalid("Schema expansion exceeds the limit.");
        }
        else
        {
            if (type is not ("string" or "integer" or "number" or "boolean" or "null"))
                throw Invalid("Unsupported schema type.");
            if (field.TryGetProperty("enum", out var values))
            {
                if (field.TryGetProperty("const", out _) || values.ValueKind != JsonValueKind.Array ||
                    values.GetArrayLength() is < 1 or > 128 || !values.EnumerateArray().All(v => ToolArguments.Matches(kind, v)))
                    throw Invalid("Use a nonempty typed enum of at most 128 values or a constant.");
            }
            else if (field.TryGetProperty("const", out var literal) && !ToolArguments.Matches(kind, literal))
                throw Invalid("Constant does not match the declared type.");
        }
    }

    private static bool Bound(JsonElement field, string key, out int value)
    {
        value = 0;
        return !field.TryGetProperty(key, out var bound) ||
            bound.ValueKind == JsonValueKind.Number && bound.TryGetInt32(out value);
    }

    public OutputGrammar Bind(ITokenizer tokenizer, int limit) =>
        new(root, tokenizer.Json ?? throw Invalid("This tokenizer cannot constrain JSON."), limit);
}

internal sealed record JsonVocabulary(int Eos, Func<string, List<int>> Encode, Lazy<bool[]> StringPieces);
