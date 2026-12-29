using System.Text.RegularExpressions;

namespace Switchyard;

internal sealed partial class QwenTokenizer(Gguf file, bool combiningMarks = false)
    : BytePairTokenizer(file, combiningMarks ? SplitWithMarks() : Split(), "<|endoftext|>", normalize: true)
{
    public int ThinkingEnd => Added.GetValueOrDefault("</think>", -1);
    public bool HasRoleMarkers => Added.ContainsKey("<|im_start|>") && Added.ContainsKey("<|im_end|>");
    public bool HasChatMarkers => HasRoleMarkers && ThinkingEnd >= 0 && Added.ContainsKey("<think>");

    public int[] ThinkingSuffix()
    {
        var tokens = new List<int>();
        EncodeText("\nI should give the final answer now.\n", tokens, default);
        tokens.Add(ThinkingEnd);
        return tokens.ToArray();
    }

    [GeneratedRegex(@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", RegexOptions.CultureInvariant)]
    private static partial Regex Split();

    [GeneratedRegex(@"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+", RegexOptions.CultureInvariant)]
    private static partial Regex SplitWithMarks();
}
