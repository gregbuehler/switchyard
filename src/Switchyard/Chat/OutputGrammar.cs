using System.Text.Json;

namespace Switchyard;

// Build backwards from EOS. Each edge knows the shortest valid suffix, so
// sampling can never exhaust the output allowance inside a structured value.
internal sealed class OutputGrammar
{
    private sealed class State
    {
        public readonly Dictionary<int, State> Next = [];
        public int Minimum = int.MaxValue;
        public bool StringBody;

        public void Link(int id, State suffix)
        {
            Next.Add(id, suffix);
            Minimum = Math.Min(Minimum, checked(1 + suffix.Minimum));
        }

        public void Include(State exit)
        {
            foreach (var (id, target) in exit.Next)
                Link(id, target);
        }
    }

    private readonly JsonVocabulary vocabulary;
    private State current;
    private int nodes;
    private readonly Dictionary<string, List<int>> encodings = new(StringComparer.Ordinal);

    public OutputGrammar(JsonElement root, JsonVocabulary vocabulary, int limit)
    {
        this.vocabulary = vocabulary;
        var stop = NewState();
        stop.Link(vocabulary.Eos, new State { Minimum = 0 });
        current = Build(root, stop);
        if (current.Minimum > limit)
            throw OutputSchema.Invalid($"Structured output requires at least {current.Minimum} tokens.");
    }

    private State NewState() => ++nodes <= 8192 ? new State() :
        throw OutputSchema.Invalid("Schema expands to too many token states.");

    private List<int> Encode(string text)
    {
        if (!encodings.TryGetValue(text, out var ids))
            encodings.Add(text, ids = vocabulary.Encode(text));
        return ids;
    }

    private State Literal(string text, State next)
    {
        var ids = Encode(text);
        for (var i = ids.Count - 1; i >= 0; i--)
        {
            var before = NewState();
            before.Link(ids[i], next);
            next = before;
        }
        return next;
    }

    private State Alternatives(IEnumerable<string> values, State exit)
    {
        // Insert shorter alternatives first so a terminal can also be a prefix,
        // e.g. the number 1 in [1, 10]. Merge the exit's delimiters at a leaf.
        var start = NewState();
        foreach (var ids in values.Select(Encode).OrderBy(ids => ids.Count))
        {
            var node = start;
            for (var i = 0; i < ids.Count; i++)
            {
                node.Minimum = Math.Min(node.Minimum, ids.Count - i + exit.Minimum);
                if (!node.Next.TryGetValue(ids[i], out var child))
                    node.Next.Add(ids[i], child = NewState());
                node = child;
            }
            if (node.Next.Count == 0)
                node.Include(exit);
        }
        return start;
    }

    private State Number(State exit, bool fraction)
    {
        State Digits(State suffix, bool repeat, State? zero = null)
        {
            var state = NewState();
            if (repeat)
                state.Include(suffix);
            for (var d = 0; d < 10; d++)
                state.Link(Encode(((char)('0' + d)).ToString()).Single(),
                    repeat ? state : d == 0 && zero != null ? zero : suffix);
            return state;
        }

        var after = NewState();
        after.Include(exit);
        if (fraction)
            after.Include(Literal(".", Digits(Digits(exit, true), false)));
        var unsigned = Digits(Digits(after, true), false, after);
        var start = NewState();
        start.Include(unsigned);
        start.Include(Literal("-", unsigned));
        return start;
    }

    private State Build(JsonElement schema, State exit)
    {
        if (schema.TryGetProperty("const", out var constant))
            return Literal(JsonSerializer.Serialize(constant), exit);
        if (schema.TryGetProperty("enum", out var choices))
            return Alternatives(choices.EnumerateArray().Select(x => JsonSerializer.Serialize(x)), exit);

        switch (schema.GetProperty("type").GetString())
        {
            case "object":
                var next = Literal("}", exit);
                var fields = schema.GetProperty("properties").EnumerateObject().ToArray();
                for (var i = fields.Length - 1; i >= 0; i--)
                {
                    next = Build(fields[i].Value, next);
                    next = Literal((i == 0 ? "{" : ",") + JsonSerializer.Serialize(fields[i].Name) + ":", next);
                }
                return fields.Length == 0 ? Literal("{", next) : next;
            case "array":
                var min = schema.TryGetProperty("minItems", out var lower) ? lower.GetInt32() : 0;
                var end = Literal("]", exit);
                var tail = end;
                for (var i = schema.GetProperty("maxItems").GetInt32() - 1; i >= 0; i--)
                {
                    tail = Build(schema.GetProperty("items"), tail);
                    if (i > 0)
                        tail = Literal(",", tail);
                    if (i >= min)
                        tail.Include(end);
                }
                return Literal("[", tail);
            case "string":
                var body = Literal("\"", exit);
                body.StringBody = true;
                return Literal("\"", body);
            case "integer": return Number(exit, false);
            case "number": return Number(exit, true);
            case "boolean": return Alternatives(["true", "false"], exit);
            case "null": return Literal("null", exit);
            default: throw OutputSchema.Invalid("Unsupported schema type.");
        }
    }

    public bool TryForce(int remaining, out int token)
    {
        token = -1;
        if (current.StringBody && remaining > current.Minimum)
            return false;
        foreach (var (id, next) in current.Next)
        {
            if (next.Minimum >= remaining)
                continue;
            if (token >= 0)
                return false;
            token = id;
        }
        return token >= 0;
    }

    public void Mask(Span<float> logits, int remaining)
    {
        var pieces = current.StringBody && remaining > current.Minimum ? vocabulary.StringPieces.Value : null;
        var finite = false;
        for (var id = 0; id < logits.Length; id++)
        {
            if (float.IsFinite(logits[id]) && (pieces?[id] == true ||
                current.Next.TryGetValue(id, out var next) && next.Minimum < remaining))
                finite = true;
            else
                logits[id] = float.NegativeInfinity;
        }
        if (!finite)
            throw new InvalidDataException("No finite logits for JSON output.");
    }

    public void Advance(int token)
    {
        if (current.Next.TryGetValue(token, out var next))
            current = next;
        else if (!current.StringBody || !vocabulary.StringPieces.Value[token])
            throw new InvalidDataException("Token violates the output grammar.");
    }
}
