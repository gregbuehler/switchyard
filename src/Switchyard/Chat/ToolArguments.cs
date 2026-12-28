using System.Globalization;
using System.Numerics;
using System.Text.Json;

namespace Switchyard;

// Strict tools are checked against OutputSchema's supported subset at admission.
// Non-strict tools may supply additional, unrecognized schema annotations.
internal static class ToolArguments
{
    public static bool Validate(JsonElement schema, JsonElement value)
    {
        if (schema.ValueKind != JsonValueKind.Object)
            return schema.ValueKind == JsonValueKind.True;
        if (schema.TryGetProperty("type", out var type) && !(type.ValueKind == JsonValueKind.Array
            ? type.EnumerateArray().Any(t => Matches(t, value)) : Matches(type, value)))
            return false;
        if (schema.TryGetProperty("enum", out var choices) && (choices.ValueKind != JsonValueKind.Array ||
            !choices.EnumerateArray().Any(e => Equal(e, value))))
            return false;
        if (schema.TryGetProperty("const", out var constant) && !Equal(constant, value))
            return false;
        if (value.ValueKind == JsonValueKind.Array)
        {
            var count = value.GetArrayLength();
            if (schema.TryGetProperty("minItems", out var min) &&
                (min.ValueKind != JsonValueKind.Number || !min.TryGetInt32(out var lower) || lower < 0 || count < lower))
                return false;
            if (schema.TryGetProperty("maxItems", out var max) &&
                (max.ValueKind != JsonValueKind.Number || !max.TryGetInt32(out var upper) || count > upper))
                return false;
            return !schema.TryGetProperty("items", out var items) ||
                value.EnumerateArray().All(item => Validate(items, item));
        }
        if (value.ValueKind != JsonValueKind.Object)
            return true;
        if (schema.TryGetProperty("required", out var required) && (required.ValueKind != JsonValueKind.Array ||
            required.EnumerateArray().Any(r => r.ValueKind != JsonValueKind.String || !value.TryGetProperty(r.GetString()!, out _))))
            return false;

        schema.TryGetProperty("properties", out var properties);
        schema.TryGetProperty("additionalProperties", out var extra);
        foreach (var property in value.EnumerateObject())
        {
            if (properties.ValueKind == JsonValueKind.Object && properties.TryGetProperty(property.Name, out var field))
            {
                if (!Validate(field, property.Value))
                    return false;
            }
            else if (extra.ValueKind != JsonValueKind.Undefined && !Validate(extra, property.Value))
                return false;
        }
        return true;
    }

    internal static bool Matches(JsonElement type, JsonElement value) => type.ValueKind == JsonValueKind.String &&
        type.GetString() switch
        {
            "object" => value.ValueKind == JsonValueKind.Object,
            "array" => value.ValueKind == JsonValueKind.Array,
            "string" => value.ValueKind == JsonValueKind.String,
            "boolean" => value.ValueKind is JsonValueKind.True or JsonValueKind.False,
            "number" => value.ValueKind == JsonValueKind.Number,
            "integer" => value.ValueKind == JsonValueKind.Number &&
                (value.TryGetInt64(out _) || Number(value).Exponent.Sign >= 0),
            "null" => value.ValueKind == JsonValueKind.Null,
            _ => false
        };

    private static bool Equal(JsonElement left, JsonElement right)
    {
        if (left.ValueKind == JsonValueKind.Number && right.ValueKind == JsonValueKind.Number)
            return Number(left) == Number(right);
        try
        {
            return JsonElement.DeepEquals(left, right);
        }
        catch (ArgumentOutOfRangeException)
        {
            // Only non-strict schemas permit composite enum/const values.
            // DeepEquals can reject a nested number with a very large exponent.
            return false;
        }
    }

    // Normalize to significant digits and a power of ten without expanding
    // the power or rounding away fractional digits. 120e-1 and 12.00 both
    // become ("12", 0). Only the exponent itself needs arbitrary precision.
    private static (string Digits, BigInteger Exponent) Number(JsonElement value)
    {
        var text = value.GetRawText();
        var e = text.AsSpan().IndexOfAny('e', 'E');
        var mantissa = e < 0 ? text : text[..e];
        var dot = mantissa.IndexOf('.');
        var places = dot < 0 ? 0 : mantissa.Length - dot - 1;
        var digits = mantissa.Replace(".", "").TrimStart('-', '0');
        if (digits.Length == 0)
            return ("0", BigInteger.Zero);
        var significant = digits.TrimEnd('0');
        var exponent = e < 0 ? BigInteger.Zero :
            BigInteger.Parse(text.AsSpan(e + 1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture);
        return (text[0] == '-' ? "-" + significant : significant, exponent + (digits.Length - significant.Length) - places);
    }
}
