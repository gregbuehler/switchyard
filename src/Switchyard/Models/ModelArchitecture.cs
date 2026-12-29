using System.Collections.Frozen;

namespace Switchyard;

internal enum RotaryLayout { Adjacent, SplitHalf }
internal enum FeedForwardKind { Dense, Routed }
internal enum HeadDimensions { InferFromWidth, Explicit }

internal sealed record TransformerScales(float Embedding = 1, float Residual = 1, float Logits = 1, float? Attention = null);

internal sealed record AttentionLayout(RotaryLayout Rotary, bool NormalizeHeads, HeadDimensions Dimensions);

// Tokenization and conversation protocols are independent of tensor geometry.
// Validate metadata in plan without constructing the vocabulary or loading weights.
internal sealed record TextProfile(string Tokenizer, string? PreTokenizer, Func<Gguf, ModelText> Create)
{
    public void Validate(Gguf file)
    {
        var model = file.Get<string>("tokenizer.ggml.model");
        var pre = file.Get("tokenizer.ggml.pre", "");
        if (model != Tokenizer || PreTokenizer != null && pre != PreTokenizer)
            throw new NotSupportedException($"Unsupported tokenizer '{model}' (pre-tokenizer '{pre}') for {file.ArchitectureId}.");
    }
}

internal sealed record ModelArchitecture(string Id, AttentionLayout Attention, FeedForwardKind FeedForward, TextProfile Text)
{
    public bool PerExpertWidth { get; init; }
    public bool Hybrid { get; init; }
    public Func<Gguf, TransformerScales> ReadScales { get; init; } = _ => new();

    // A family using different GGUF names can supply its own binding. The
    // resulting projections are shared by the planner, loader and CUDA.
    public Func<ModelConfig, int, LayerTensors> BindLayer { get; init; } = LayerTensors.Standard;
}

// Scope registrations to a loader. Tests and experimental models can use
// independent catalogs without changing the process-wide set of supported IDs.
internal sealed class ModelCatalog(params ModelArchitecture[] entries)
{
    private readonly FrozenDictionary<string, ModelArchitecture> architectures =
        entries.ToFrozenDictionary(a => a.Id, StringComparer.Ordinal);

    public static ModelCatalog BuiltIn { get; } = new(
        LlamaArchitecture.Dense, QwenArchitecture.Dense, QwenArchitecture.Mixture, GraniteArchitecture.Mixture,
        Qwen35Architecture.Mixture);

    public ModelArchitecture Resolve(string id) => architectures.TryGetValue(id, out var architecture)
        ? architecture
        : throw new NotSupportedException($"Unsupported GGUF architecture '{id}'. Registered architectures: {string.Join(", ", architectures.Keys.Order(StringComparer.Ordinal))}.");
}
