namespace Switchyard;

// The loader and the metadata-only planner must agree on all projection shapes.
internal sealed record ModelConfig
{
    public ModelArchitecture Architecture { get; }
    public MatrixSpec Embedding { get; }
    public MatrixSpec Output { get; }
    public VectorSpec OutputNorm { get; }
    public bool TiedOutput => Output == Embedding;
    public LayerTensors Layer(int id) => Architecture.BindLayer(this, id);

    public int Depth { get; }
    public int Context { get; }
    public int Width { get; }
    public int Hidden { get; }
    public int ExpertCount { get; }
    public int ExpertsUsed { get; }
    public int Heads { get; }
    public int KvHeads { get; }
    public int HeadWidth { get; }
    public int QueryWidth { get; }
    public int KvWidth { get; }
    public TransformerScales Scales { get; }
    public float Epsilon { get; }
    public float RopeBase { get; }

    public ModelConfig(Gguf file)
    {
        var arch = file.ArchitectureId;
        Architecture = file.Catalog.Resolve(arch);
        if (Architecture.FeedForward == FeedForwardKind.Dense && file.Get($"{arch}.expert_count", 0u) != 0)
            throw new NotSupportedException($"The '{arch}' implementation requires dense feed-forward layers.");
        if (file.TensorTypes.Any(t => !Gguf.IsSupportedType(t)))
            throw new NotSupportedException("This runner supports F32, Q8_0, Q3_K, Q4_K, Q5_K and Q6_K tensors.");

        Architecture.Text.Validate(file);
        Scales = Architecture.ReadScales(file);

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
        if (Architecture.FeedForward == FeedForwardKind.Routed)
        {
            ExpertCount = Dimension("expert_count");
            ExpertsUsed = Dimension("expert_used_count");
            if (ExpertsUsed > ExpertCount)
                throw new InvalidDataException("Active expert count exceeds the number of experts.");
            if (file.Get($"{arch}.expert_shared_count", 0u) != 0 ||
                !file.Get($"{arch}.expert_weights_norm", true))
                throw new NotSupportedException("Expected normalized top-k routing without shared experts.");
            // Older exports specify only the active width across all selected experts.
            var hidden = Dimension("feed_forward_length");
            Hidden = Dimension("expert_feed_forward_length", Architecture.PerExpertWidth ? hidden :
                hidden % ExpertsUsed == 0 ? hidden / ExpertsUsed : null);
        }
        else
            Hidden = Dimension("feed_forward_length");
        Heads = Dimension("attention.head_count");
        KvHeads = Dimension("attention.head_count_kv", Heads);
        var infer = Architecture.Attention.Dimensions == HeadDimensions.InferFromWidth;
        HeadWidth = Dimension("attention.key_length", infer && Width % Heads == 0 ? Width / Heads : null);
        var valueWidth = Dimension("attention.value_length", infer ? HeadWidth : null);
        Epsilon = file.Get<float>($"{arch}.attention.layer_norm_rms_epsilon");
        RopeBase = file.Get($"{arch}.rope.freq_base", 10000f);
        if (Heads % KvHeads != 0 || HeadWidth % 2 != 0 || valueWidth != HeadWidth ||
            Dimension("rope.dimension_count", HeadWidth) != HeadWidth ||
            file.Get($"{arch}.rope.scaling.type", "none") != "none" ||
            !float.IsFinite(Epsilon) || Epsilon <= 0 || !float.IsFinite(RopeBase) || RopeBase <= 0)
            throw new NotSupportedException($"Unsupported {arch} attention or RoPE configuration.");

        QueryWidth = checked(Heads * HeadWidth);
        KvWidth = checked(KvHeads * HeadWidth);

        var vocabulary = file.Get<string[]>("tokenizer.ggml.tokens").Length;
        Embedding = new("token_embd.weight", Width, vocabulary);
        Output = file.HasTensor("output.weight") ? new("output.weight", Width, vocabulary) : Embedding;
        OutputNorm = new("output_norm.weight", Width);
    }

    // Validate every selected shape before allocating weights. Embeddings
    // count as a packed product only when tied to the output projection.
    public long WeightBytes(Gguf file, LayerPlan plan, CpuOptions cpu)
    {
        var hasPackedProduct = false;
        long Product(MatrixSpec tensor, Gguf source)
        {
            var bytes = tensor.Bytes(source, cpu.Packed);
            hasPackedProduct |= tensor.IsPacked(source, cpu);
            return bytes;
        }

        checked
        {
            var total = OutputNorm.Bytes(file) + Product(Output, file);
            if (!TiedOutput)
                total += Embedding.Bytes(file, cpu.Packed);
            foreach (var id in plan.Layers)
            {
                var layer = Layer(id);
                total += layer.AttentionNorm.Bytes(file) + layer.FeedForwardNorm.Bytes(file);
                total += Product(layer.Query, file) + Product(layer.Key, file) +
                    Product(layer.Value, file) + Product(layer.Output, file);
                total += (layer.QueryNorm?.Bytes(file) ?? 0) + (layer.KeyNorm?.Bytes(file) ?? 0);
                if (layer.Router is { } router)
                    total += router.Bytes(file, false);
                var source = file.ExpertSource(id);
                var ff = layer.FeedForward;
                total += Product(ff.Gate, source) + Product(ff.Up, source) + Product(ff.Down, source);
            }
            if (cpu.Quantize && !hasPackedProduct)
                throw new ArgumentException("Q8 activations require at least one packed projection.");
            return total;
        }
    }

    public long ExpertBytes(Gguf file, LayerPlan plan, CpuOptions cpu) =>
        ExpertCount == 0 ? 0 : plan.Layers.Sum(i => Layer(i).FeedForward.Bytes(file.ExpertSource(i), cpu.Packed));
}
