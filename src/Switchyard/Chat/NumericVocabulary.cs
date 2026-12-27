namespace Switchyard;

// Opt in only for tokenizers with individual ASCII digit tokens. No
// assumption that adjacent digits occupy adjacent vocabulary IDs.
internal sealed class NumericVocabulary(int[] bytes, int eos, int endOfText = -1)
{
    internal static bool SupportsFormat(string format) => format is "integer" or "time";

    internal void MaskFormat(Span<float> logits, string format, int length, int previous)
    {
        const string digits = "0123456789";
        string allowed;
        var stop = false;
        if (format == "integer")
        {
            allowed = length == 0 ? "-0123456789" : digits;
            stop = length > 0 && previous != bytes['-'];
        }
        else if (format == "time")
        {
            allowed = length switch
            {
                0 => "012",
                1 when previous == bytes['2'] => "0123",
                1 or 4 => digits,
                2 => ":",
                3 => "012345",
                5 => "",
                _ => throw new InvalidOperationException("Invalid clock position.")
            };
            stop = length == 5;
        }
        else
            throw new ArgumentException("Use integer or time for the answer format.");

        Span<int> ids = stackalloc int[13];
        Span<float> scores = stackalloc float[13];
        var count = 0;
        foreach (var c in allowed)
            ids[count++] = bytes[c];
        if (stop)
        {
            ids[count++] = eos;
            if (endOfText >= 0 && endOfText != eos)
                ids[count++] = endOfText;
        }
        var finite = false;
        for (var i = 0; i < count; i++)
        {
            var score = logits[ids[i]];
            finite |= float.IsFinite(score);
            scores[i] = float.IsFinite(score) ? score : float.NegativeInfinity;
        }
        if (!finite)
            throw new InvalidDataException("No finite logits for the requested answer format.");
        logits.Fill(float.NegativeInfinity);
        for (var i = 0; i < count; i++)
            logits[ids[i]] = scores[i];
    }
}
