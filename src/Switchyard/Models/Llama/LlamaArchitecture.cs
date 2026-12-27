namespace Switchyard;

internal static class LlamaArchitecture
{
    public static ModelArchitecture Dense { get; } = new("llama",
        new(RotaryLayout.Adjacent, false, HeadDimensions.InferFromWidth),
        FeedForwardKind.Dense, new("llama", null, file => new ModelText(new LlamaTokenizer(file))));
}
