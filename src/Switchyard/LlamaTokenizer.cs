using System.Globalization;
using System.Text;

namespace Switchyard;

internal sealed class LlamaTokenizer
{
    private const char Space = '▁';
    private const int NormalToken = 1;
    private const int ByteToken = 6;

    private readonly string[] pieces;
    private readonly float[] scores;
    private readonly int[] types;
    private readonly Dictionary<string, int> ids = new(StringComparer.Ordinal);
    private readonly Dictionary<byte, int> byteIds = new();
    private readonly bool addBos;
    private readonly bool addSpacePrefix;
    private readonly int bos;

    public LlamaTokenizer(Gguf model)
    {
        if (model.Get<string>("tokenizer.ggml.model") != "llama")
            throw new NotSupportedException("Expected a Llama SentencePiece vocabulary.");

        pieces = model.Get<string[]>("tokenizer.ggml.tokens");
        scores = model.Get<float[]>("tokenizer.ggml.scores");
        types = model.Get<int[]>("tokenizer.ggml.token_type");
        bos = checked((int)model.Get<uint>("tokenizer.ggml.bos_token_id"));
        Eos = checked((int)model.Get<uint>("tokenizer.ggml.eos_token_id"));
        addBos = model.Get("tokenizer.ggml.add_bos_token", true);
        addSpacePrefix = model.Get("tokenizer.ggml.add_space_prefix", true);

        if (scores.Length != Count || types.Length != Count || bos >= Count || Eos >= Count)
            throw new InvalidDataException("Invalid Llama vocabulary.");

        for (var i = 0; i < Count; i++)
        {
            if (types[i] == NormalToken)
                ids.TryAdd(pieces[i], i);
            else if (types[i] == ByteToken)
                byteIds.Add(ParseByte(pieces[i]), i);
        }

        if (byteIds.Count != 256)
            throw new NotSupportedException("Expected a complete byte-fallback vocabulary.");
    }

    public int Count => pieces.Length;
    public int Eos { get; }

    public List<int> Encode(string text)
    {
        var result = new List<int>();
        if (addBos)
            result.Add(bos);
        if (text.Length == 0)
            return result;

        var normalized = (addSpacePrefix ? Space + text : text).Replace(' ', Space);
        var symbols = new List<string>();
        foreach (var rune in normalized.EnumerateRunes())
            symbols.Add(rune.ToString());

        while (true)
        {
            var best = -1;
            var bestScore = float.NegativeInfinity;
            string? merged = null;
            for (var i = 0; i + 1 < symbols.Count; i++)
            {
                var pair = symbols[i] + symbols[i + 1];
                if (ids.TryGetValue(pair, out var id) && scores[id] > bestScore)
                {
                    best = i;
                    bestScore = scores[id];
                    merged = pair;
                }
            }

            if (best < 0)
                break;
            symbols[best] = merged!;
            symbols.RemoveAt(best + 1);
        }

        foreach (var symbol in symbols)
        {
            if (ids.TryGetValue(symbol, out var id))
                result.Add(id);
            else
                foreach (var value in Encoding.UTF8.GetBytes(symbol))
                    result.Add(byteIds[value]);
        }

        return result;
    }

    public string Decode(IEnumerable<int> tokens)
    {
        using var bytes = new MemoryStream();
        foreach (var token in tokens)
        {
            if (types[token] == ByteToken)
                bytes.WriteByte(ParseByte(pieces[token]));
            else if (types[token] == NormalToken)
                bytes.Write(Encoding.UTF8.GetBytes(pieces[token].Replace(Space, ' ')));
        }

        return Encoding.UTF8.GetString(bytes.GetBuffer().AsSpan(0, checked((int)bytes.Length)));
    }

    private static byte ParseByte(string piece)
    {
        if (piece.Length != 6 || !piece.StartsWith("<0x", StringComparison.Ordinal) || piece[5] != '>')
            throw new InvalidDataException($"Invalid fallback token: {piece}.");
        return byte.Parse(piece.AsSpan(3, 2), NumberStyles.HexNumber, CultureInfo.InvariantCulture);
    }
}
