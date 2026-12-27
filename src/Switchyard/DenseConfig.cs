namespace Switchyard;

// The loader and the metadata-only planner must agree on all projection shapes.
internal sealed class DenseConfig
{
    public bool IsQwen3 { get; }
    public int Depth { get; }
    public int Context { get; }
    public int Width { get; }
    public int Hidden { get; }
    public int Heads { get; }
    public int KvHeads { get; }
    public int HeadWidth { get; }
    public int QueryWidth { get; }
    public int KvWidth { get; }
    public float Epsilon { get; }
    public float RopeBase { get; }

    public DenseConfig(Gguf file)
    {
        var arch = file.Get<string>("general.architecture");
        if (arch is not ("llama" or "qwen3") || file.Get($"{arch}.expert_count", 0u) != 0)
            throw new NotSupportedException("This runner supports dense Llama and Qwen3 models.");
        if (file.TensorTypes.Any(t => t is not (0 or 8)))
            throw new NotSupportedException("This runner supports F32 and Q8_0 tensors.");

        IsQwen3 = arch == "qwen3";
        if (IsQwen3
            ? file.Get<string>("tokenizer.ggml.model") != "gpt2" || file.Get<string>("tokenizer.ggml.pre") != "qwen2"
            : file.Get<string>("tokenizer.ggml.model") != "llama")
            throw new NotSupportedException($"Unsupported tokenizer for {arch}.");

        int Dimension(string field, int? fallback = null)
        {
            var key = $"{arch}.{field}";
            var value = fallback.HasValue ? file.Get(key, (uint)fallback.Value) : file.Get<uint>(key);
            return value > 0 ? checked((int)value) : throw new InvalidDataException($"Invalid model dimension: {key}.");
        }

        Depth = Dimension("block_count");
        if (Depth > file.TensorCount)
            throw new InvalidDataException("Layer count exceeds the GGUF tensor count.");
        Context = Dimension("context_length");
        Width = Dimension("embedding_length");
        Hidden = Dimension("feed_forward_length");
        Heads = Dimension("attention.head_count");
        KvHeads = Dimension("attention.head_count_kv", Heads);
        HeadWidth = Dimension("attention.key_length", !IsQwen3 && Width % Heads == 0 ? Width / Heads : null);
        var valueWidth = Dimension("attention.value_length", IsQwen3 ? null : HeadWidth);
        Epsilon = file.Get<float>($"{arch}.attention.layer_norm_rms_epsilon");
        RopeBase = file.Get($"{arch}.rope.freq_base", 10000f);
        if (Heads % KvHeads != 0 || HeadWidth % 2 != 0 || valueWidth != HeadWidth ||
            Dimension("rope.dimension_count", HeadWidth) != HeadWidth ||
            file.Get($"{arch}.rope.scaling.type", "none") != "none" ||
            !float.IsFinite(Epsilon) || Epsilon <= 0 || !float.IsFinite(RopeBase) || RopeBase <= 0)
            throw new NotSupportedException($"Unsupported {arch} attention or RoPE configuration.");

        QueryWidth = checked(Heads * HeadWidth);
        KvWidth = checked(KvHeads * HeadWidth);
    }
}
