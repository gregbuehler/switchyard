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
    public int MtpDepth { get; }
    public bool Hybrid => Architecture.Hybrid;
    public int AttentionInterval { get; }
    public int SsmKernel { get; }
    public int SsmState { get; }
    public int SsmGroups { get; }
    public int SsmRank { get; }
    public int SsmInner { get; }
    public int SharedWidth { get; }
    public int RotaryWidth { get; }
    // NEXTN heads after the trunk always use full attention.
    public bool IsRecurrent(int id) => Hybrid && id < Depth && (id + 1) % AttentionInterval != 0;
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
        file.ValidateTypes();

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
        if (Hybrid)
        {
            MtpDepth = checked((int)file.Get($"{arch}.nextn_predict_layers", 0u));
            if (MtpDepth >= Depth)
                throw new InvalidDataException("Prediction layers must follow a nonempty decoder.");
            Depth -= MtpDepth;
            AttentionInterval = Dimension("full_attention_interval");
            SsmKernel = Dimension("ssm.conv_kernel");
            SsmState = Dimension("ssm.state_size");
            SsmGroups = Dimension("ssm.group_count");
            SsmRank = Dimension("ssm.time_step_rank");
            SsmInner = Dimension("ssm.inner_size");
            SharedWidth = Dimension("expert_shared_feed_forward_length");
        }
        Context = Dimension("context_length");
        Width = Dimension("embedding_length");
        if (Architecture.FeedForward == FeedForwardKind.Routed)
        {
            ExpertCount = Dimension("expert_count");
            ExpertsUsed = Dimension("expert_used_count");
            if (ExpertsUsed > ExpertCount)
                throw new InvalidDataException("Active expert count exceeds the number of experts.");
            uint sharedCount = Hybrid ? 1u : 0u;
            if (file.Get($"{arch}.expert_shared_count", sharedCount) != sharedCount ||
                !file.Get($"{arch}.expert_weights_norm", true))
                throw new NotSupportedException($"Expected normalized top-k routing and {sharedCount} shared experts.");
            if (Hybrid)
                Hidden = Dimension("expert_feed_forward_length");
            else
            {
                // Older exports specify only the active width across all selected experts.
                var hidden = Dimension("feed_forward_length");
                Hidden = Dimension("expert_feed_forward_length", Architecture.PerExpertWidth ? hidden :
                    hidden % ExpertsUsed == 0 ? hidden / ExpertsUsed : null);
            }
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
        RotaryWidth = Dimension("rope.dimension_count", HeadWidth);
        if (Heads % KvHeads != 0 || HeadWidth % 2 != 0 || valueWidth != HeadWidth ||
            RotaryWidth % 2 != 0 || RotaryWidth > HeadWidth || !Hybrid && RotaryWidth != HeadWidth ||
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

    private IEnumerable<int> SelectedLayers(LayerPlan plan, bool includePrediction)
    {
        if (!includePrediction)
            return plan.Layers;
        if (!Hybrid || MtpDepth != 1)
            throw new NotSupportedException("Expected a hybrid decoder with one prediction layer.");
        return plan.Layers.Append(Depth);
    }

    // Validate every selected shape before allocating weights. Embeddings
    // count as a packed product only when tied to the output projection.
    public long WeightBytes(Gguf file, LayerPlan plan, CpuOptions cpu, bool includePrediction = false)
    {
        if (Hybrid && (plan.Repeat != null || !plan.Layers.SequenceEqual(Enumerable.Range(0, Depth))))
            throw new NotSupportedException("Hybrid recurrent models require the complete decoder in order, without layer loops.");
        var hasPackedProduct = false;
        long Product(MatrixSpec tensor, Gguf source)
        {
            var bytes = tensor.Bytes(source, cpu.Packed);
            if (tensor.IsPacked(source, cpu))
            {
                if (cpu.Quantize && tensor.Columns % WeightMatrix.Block != 0)
                    throw new ArgumentException($"Q8 activations require a multiple of 32 columns for {tensor.Name}.");
                hasPackedProduct = true;
            }
            return bytes;
        }

        checked
        {
            var total = OutputNorm.Bytes(file) + Product(Output, file);
            if (!TiedOutput)
                total += Embedding.Bytes(file, cpu.Packed);
            foreach (var id in SelectedLayers(plan, includePrediction))
            {
                var layer = Layer(id);
                total += layer.AttentionNorm.Bytes(file) + layer.FeedForwardNorm.Bytes(file);
                if (IsRecurrent(id))
                    total += DeltaNet.WeightBytes(file, this, id, Product);
                else
                {
                    total += Product(layer.Query, file) + Product(layer.Key, file) +
                        Product(layer.Value, file) + Product(layer.Output, file);
                    total += (layer.QueryNorm?.Bytes(file) ?? 0) + (layer.KeyNorm?.Bytes(file) ?? 0);
                }
                if (Hybrid)
                    total += SharedExpert.WeightBytes(file, this, id, Product);
                if (layer.Router is { } router)
                    total += router.Bytes(file, false);
                var source = file.ExpertSource(id);
                var ff = layer.FeedForward;
                total += Product(ff.Gate, source) + Product(ff.Up, source) + Product(ff.Down, source);
            }
            if (cpu.Quantize && !hasPackedProduct)
                throw new ArgumentException("Q8 activations require at least one packed projection.");
            if (includePrediction)
                total += TransformerModel.MtpHead.ProjectionBytes(file, cpu);
            return total;
        }
    }

    public long ExpertBytes(Gguf file, LayerPlan plan, CpuOptions cpu, bool includePrediction = false) =>
        SelectedLayers(plan, includePrediction).Sum(i => ExpertCount == 0 ? 0L :
            Layer(i).FeedForward.Bytes(file.ExpertSource(i), cpu.Packed));

    public long KvBytesPerToken(LayerPlan plan, CpuOptions cpu) =>
        KvCache.BytesPerPosition(KvWidth, plan.Layers.Count(id => !IsRecurrent(id)), cpu.KvPrecision, KvHeads);

    public long RecurrentBytes(LayerPlan plan) => Hybrid
        ? checked(plan.Layers.Count(IsRecurrent) * DeltaNet.StateBytes(this)) : 0;
}
