namespace Switchyard;

// The loader and the metadata-only planner must agree on all projection shapes.
internal sealed record DenseConfig
{
    public bool IsQwen3 { get; }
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
    public float Epsilon { get; }
    public float RopeBase { get; }

    public DenseConfig(Gguf file)
    {
        var arch = file.Get<string>("general.architecture");
        if (arch is not ("llama" or "qwen3" or "qwen3moe") ||
            (arch != "qwen3moe" && file.Get($"{arch}.expert_count", 0u) != 0))
            throw new NotSupportedException("This runner supports dense Llama, Qwen3 and Qwen3MoE models.");
        if (file.TensorTypes.Any(t => !Gguf.IsSupportedType(t)))
            throw new NotSupportedException("This runner supports F32, Q8_0, Q3_K, Q4_K, Q5_K and Q6_K tensors.");

        IsQwen3 = arch is "qwen3" or "qwen3moe";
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
        if (arch == "qwen3moe")
        {
            ExpertCount = Dimension("expert_count");
            ExpertsUsed = Dimension("expert_used_count");
            if (ExpertsUsed > ExpertCount)
                throw new InvalidDataException("Active expert count exceeds the number of experts.");
            if (file.Get($"{arch}.expert_shared_count", 0u) != 0 ||
                !file.Get($"{arch}.expert_weights_norm", true))
                throw new NotSupportedException("Expected normalized Qwen3MoE routing without shared experts.");
            // Older exports specify only the active width across all selected experts.
            var hidden = Dimension("feed_forward_length");
            Hidden = Dimension("expert_feed_forward_length", hidden % ExpertsUsed == 0 ? hidden / ExpertsUsed : null);
        }
        else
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

    // Validate the entire selected layout before allocating any weight buffers.
    // Norms are always expanded. A tied vocabulary matrix is counted only once.
    public long WeightBytes(Gguf file, LayerPlan plan, CpuOptions cpu)
    {
        var hasPackedProduct = false;
        long Matrix(string name, int columns, int rows)
        {
            var bytes = file.StorageBytes(name, cpu.Packed, columns, rows);
            if (bytes < (long)columns * rows * sizeof(float))
                hasPackedProduct = true;
            return bytes;
        }

        checked
        {
            var vocab = file.Get<string[]>("tokenizer.ggml.tokens").Length;
            var separateHead = file.HasTensor("output.weight");
            var total = file.StorageBytes("output_norm.weight", false, Width);
            if (separateHead)
            {
                total += file.StorageBytes("token_embd.weight", cpu.Packed, Width, vocab);
                total += Matrix("output.weight", Width, vocab);
            }
            else
                total += Matrix("token_embd.weight", Width, vocab);
            foreach (var id in plan.Layers)
            {
                var prefix = $"blk.{id}.";
                total += file.StorageBytes(prefix + "attn_norm.weight", false, Width);
                total += file.StorageBytes(prefix + "ffn_norm.weight", false, Width);
                total += Matrix(prefix + "attn_q.weight", Width, QueryWidth);
                total += Matrix(prefix + "attn_k.weight", Width, KvWidth);
                total += Matrix(prefix + "attn_v.weight", Width, KvWidth);
                total += Matrix(prefix + "attn_output.weight", QueryWidth, Width);
                if (ExpertCount == 0)
                {
                    total += Matrix(prefix + "ffn_gate.weight", Width, Hidden);
                    total += Matrix(prefix + "ffn_up.weight", Width, Hidden);
                    total += Matrix(prefix + "ffn_down.weight", Hidden, Width);
                }
                else
                {
                    total += file.StorageBytes(prefix + "ffn_gate_inp.weight", false, Width, ExpertCount);
                    var expertBytes = LayerExpertBytes(file.ExpertSource(id), prefix, cpu);
                    hasPackedProduct |= expertBytes < 3L * Width * Hidden * ExpertCount * sizeof(float);
                    total += expertBytes;
                }
                if (IsQwen3)
                {
                    total += file.StorageBytes(prefix + "attn_q_norm.weight", false, HeadWidth);
                    total += file.StorageBytes(prefix + "attn_k_norm.weight", false, HeadWidth);
                }
            }
            if (cpu.Quantize && !hasPackedProduct)
                throw new ArgumentException("Q8 activations require at least one packed projection.");
            return total;
        }
    }

    public long ExpertBytes(Gguf file, LayerPlan plan, CpuOptions cpu) =>
        ExpertCount == 0 ? 0 : plan.Layers.Sum(i => LayerExpertBytes(file.ExpertSource(i), $"blk.{i}.", cpu));

    private long LayerExpertBytes(Gguf file, string prefix, CpuOptions cpu) => checked(
        file.StorageBytes(prefix + "ffn_gate_exps.weight", cpu.Packed, Width, Hidden, ExpertCount) +
        file.StorageBytes(prefix + "ffn_up_exps.weight", cpu.Packed, Width, Hidden, ExpertCount) +
        file.StorageBytes(prefix + "ffn_down_exps.weight", cpu.Packed, Hidden, Width, ExpertCount));
}
