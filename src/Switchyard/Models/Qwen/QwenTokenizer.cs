using System.Buffers;
using System.Text;
using System.Text.RegularExpressions;

namespace Switchyard;

// Byte-level BPE for the qwen2 pre-tokenizer used by Qwen3 GGUFs.
internal sealed partial class QwenTokenizer : ITokenizer
{
    private readonly byte[][] pieces;
    private readonly int[] bytes = new int[256];
    private readonly Dictionary<(int, int), (int Rank, int Id)> merges = new();
    private readonly Dictionary<string, int> added = new(StringComparer.Ordinal);
    private readonly SearchValues<string> markers;
    private readonly int bos;
    private readonly int eos;
    private readonly int endOfText;
    private readonly bool addBos;
    private readonly int longest;

    public QwenTokenizer(Gguf file)
    {
        var tokens = file.Get<string[]>("tokenizer.ggml.tokens");
        var types = file.Get<int[]>("tokenizer.ggml.token_type");
        var rules = file.Get<string[]>("tokenizer.ggml.merges");
        eos = checked((int)file.Get<uint>("tokenizer.ggml.eos_token_id"));
        addBos = file.Get("tokenizer.ggml.add_bos_token", false);
        // Some exporters omit the unused BOS ID when automatic insertion is off.
        bos = addBos ? checked((int)file.Get<uint>("tokenizer.ggml.bos_token_id")) : -1;
        if (types.Length != tokens.Length || bos >= tokens.Length || eos >= tokens.Length)
            throw new InvalidDataException("Invalid Qwen3 vocabulary.");

        // GPT-2 maps non-printing bytes to code points starting at U+0100.
        var alphabet = new Dictionary<char, byte>();
        var extra = 256;
        for (var b = 0; b < 256; b++)
        {
            var symbol = b is >= 33 and <= 126 or >= 161 and <= 172 or >= 174 ? b : extra++;
            alphabet.Add((char)symbol, (byte)b);
        }

        var ids = new Dictionary<string, int>(StringComparer.Ordinal);
        pieces = new byte[tokens.Length][];
        for (var i = 0; i < tokens.Length; i++)
        {
            var token = tokens[i];
            if (types[i] == 1)
            {
                ids.Add(token, i);
                pieces[i] = new byte[token.Length];
                for (var j = 0; j < token.Length; j++)
                {
                    if (!alphabet.TryGetValue(token[j], out pieces[i][j]))
                        throw new InvalidDataException($"Invalid Qwen3 token {i}.");
                }
            }
            else
            {
                if (types[i] is 3 or 4 && token.Length != 0)
                    added.Add(token, i);
                pieces[i] = types[i] == 5 ? [] : Encoding.UTF8.GetBytes(token);
            }
            longest = Math.Max(longest, pieces[i].Length);
        }
        endOfText = added.GetValueOrDefault("<|endoftext|>", -1);
        Numbers = new NumericVocabulary(bytes, eos, endOfText);
        markers = SearchValues.Create(added.Keys.ToArray(), StringComparison.Ordinal);
        foreach (var (symbol, b) in alphabet)
            if (!ids.TryGetValue(symbol.ToString(), out bytes[b]))
                throw new InvalidDataException("Incomplete Qwen3 byte alphabet.");

        for (var rank = 0; rank < rules.Length; rank++)
        {
            var rule = rules[rank];
            var space = rule.IndexOf(' ');
            if (space <= 0 || !ids.TryGetValue(rule[..space], out var left)
                || !ids.TryGetValue(rule[(space + 1)..], out var right)
                || !ids.TryGetValue(rule.Remove(space, 1), out var merged))
                throw new InvalidDataException($"Invalid BPE merge {rank}.");
            merges.TryAdd((left, right), (rank, merged));
        }
    }

    public NumericVocabulary Numbers { get; }
    public int Count => pieces.Length;
    public int ThinkingEnd => added.GetValueOrDefault("</think>", -1);
    public bool HasRoleMarkers => added.ContainsKey("<|im_start|>") && added.ContainsKey("<|im_end|>");
    public bool HasChatMarkers => HasRoleMarkers && ThinkingEnd >= 0 && added.ContainsKey("<think>");

    public int[] ThinkingSuffix()
    {
        var tokens = new List<int>();
        EncodeText("\nI should give the final answer now.\n", tokens, default);
        tokens.Add(ThinkingEnd);
        return tokens.ToArray();
    }
    public bool IsEnd(int token) => token == eos || token == endOfText;
    public bool CanFit(string text, int context) => text.Length <= (long)context * longest;
    public ITokenDecoder CreateDecoder() => new TextDecoder(this);

    public List<int> Encode(string text, CancellationToken cancellation = default)
    {
        var result = new List<int>();
        if (addBos)
            result.Add(bos);
        var input = text.Normalize(NormalizationForm.FormC).AsSpan();
        while (!input.IsEmpty)
        {
            cancellation.ThrowIfCancellationRequested();
            var index = input.IndexOfAny(markers);
            if (index < 0)
            {
                EncodeText(input, result, cancellation);
                break;
            }
            EncodeText(input[..index], result, cancellation);
            input = input[index..];
            foreach (var (marker, id) in added)
            {
                if (!input.StartsWith(marker, StringComparison.Ordinal))
                    continue;
                result.Add(id);
                input = input[marker.Length..];
                break;
            }
        }
        return result;
    }

    [GeneratedRegex(@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", RegexOptions.CultureInvariant)]
    private static partial Regex Split();

    private void EncodeText(ReadOnlySpan<char> input, List<int> result, CancellationToken cancellation)
    {
        // Regex matches UTF-16 units. Give each supplementary rune one category
        // representative and map match boundaries back to the original text.
        var patternInput = input;
        int[]? offsets = null;
        if (input.IndexOfAnyInRange('\uD800', '\uDFFF') >= 0)
        {
            offsets = new int[input.Length + 1];
            var proxy = new char[input.Length];
            var i = 0;
            foreach (var rune in input.EnumerateRunes())
            {
                proxy[i] = rune.IsBmp ? (char)rune.Value :
                    Rune.IsLetter(rune) ? 'a' : Rune.IsNumber(rune) ? '0' : '!';
                offsets[i + 1] = offsets[i] + rune.Utf16SequenceLength;
                i++;
            }
            patternInput = proxy.AsSpan(0, i);
        }

        Span<byte> small = stackalloc byte[256];
        foreach (var match in Split().EnumerateMatches(patternInput))
        {
            cancellation.ThrowIfCancellationRequested();
            var start = match.Index;
            var end = start + match.Length;
            var word = offsets == null ? input[start..end] : input[offsets[start]..offsets[end]];
            var length = Encoding.UTF8.GetByteCount(word);
            var buffer = length <= small.Length ? small[..length] : new byte[length];
            Encoding.UTF8.GetBytes(word, buffer);
            Merge(buffer, result, cancellation);
        }
    }

    private void Merge(ReadOnlySpan<byte> input, List<int> result, CancellationToken cancellation)
    {
        // Keep indices stable while combining pairs. Ties go to the leftmost pair.
        var symbols = new (int Id, int Prev, int Next)[input.Length];
        var queue = new PriorityQueue<(int Left, int Right, int Id), (int Rank, int Offset)>();
        void Offer(int left)
        {
            if (left < 0)
                return;
            var right = symbols[left].Next;
            if (right < symbols.Length && merges.TryGetValue((symbols[left].Id, symbols[right].Id), out var merge))
                queue.Enqueue((left, right, merge.Id), (merge.Rank, left));
        }

        for (var i = input.Length - 1; i >= 0; i--)
        {
            symbols[i] = (bytes[input[i]], i - 1, i + 1);
            Offer(i);
        }
        while (queue.TryDequeue(out var pair, out var priority))
        {
            cancellation.ThrowIfCancellationRequested();
            ref var left = ref symbols[pair.Left];
            ref var right = ref symbols[pair.Right];
            if (left.Next != pair.Right || !merges.TryGetValue((left.Id, right.Id), out var current)
                || current.Rank != priority.Rank)
                continue;
            left.Id = pair.Id;
            left.Next = right.Next;
            right.Next = -1;
            if (left.Next < symbols.Length)
                symbols[left.Next].Prev = pair.Left;
            Offer(left.Prev);
            Offer(pair.Left);
        }
        for (var i = 0; i < symbols.Length; i = symbols[i].Next)
            result.Add(symbols[i].Id);
    }

    private sealed class TextDecoder(QwenTokenizer tokenizer) : ITokenDecoder
    {
        private readonly Decoder utf8 = Encoding.UTF8.GetDecoder();
        private readonly char[] buffer = new char[tokenizer.longest + 2];

        public string Append(int token, bool final)
        {
            ReadOnlySpan<byte> data = tokenizer.IsEnd(token) ? [] : tokenizer.pieces[token];
            var length = utf8.GetChars(data, buffer, final);
            return new string(buffer, 0, length);
        }
    }
}
