namespace Switchyard;

internal static class QwenArchitecture
{
    private static readonly AttentionLayout Attention = new(RotaryLayout.SplitHalf, true, HeadDimensions.Explicit);

    public static ModelArchitecture Dense { get; } = new("qwen3", Attention, FeedForwardKind.Dense, Profile(false));
    public static ModelArchitecture Mixture { get; } = new("qwen3moe", Attention, FeedForwardKind.Routed, Profile(true));

    private static TextProfile Profile(bool allowDirect) => new("gpt2", "qwen2", file =>
    {
        var tokenizer = new QwenTokenizer(file);
        return new ModelText(tokenizer, QwenChat.From(file, tokenizer, allowDirect));
    });
}
