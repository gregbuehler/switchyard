namespace Switchyard;

// Shapes follow GGUF order. The extra dimension on a routed projection
// represents contiguous per-expert matrices in one tensor.
internal readonly record struct MatrixSpec(string Name, int Columns, int Rows, int Experts = 0)
{
    public long Bytes(Gguf file, bool packed) => Experts == 0
        ? file.StorageBytes(Name, packed, Columns, Rows)
        : file.StorageBytes(Name, packed, Columns, Rows, Experts);

    public bool IsPacked(Gguf file, CpuOptions cpu) => cpu.Packed && file.TensorType(Name) != 0;

    public WeightMatrix Load(Gguf file, bool packed, bool interleave = false, int expert = 0, LayerScratch? scratch = null) =>
        Experts == 0 ? file.ReadMatrix(Name, Columns, Rows, packed, interleave)
        : file.ReadExpertMatrix(Name, Columns, Rows, Experts, expert, packed, interleave, scratch);
}

internal readonly record struct VectorSpec(string Name, int Width)
{
    public long Bytes(Gguf file) => file.StorageBytes(Name, false, Width);
    public float[] Load(Gguf file) => file.ReadTensor(Name, Width);
}

internal sealed record FeedForwardTensors(MatrixSpec Gate, MatrixSpec Up, MatrixSpec Down)
{
    public long Bytes(Gguf file, bool packed) =>
        checked(Gate.Bytes(file, packed) + Up.Bytes(file, packed) + Down.Bytes(file, packed));
}

internal sealed record LayerTensors(VectorSpec AttentionNorm, MatrixSpec Query, MatrixSpec Key, MatrixSpec Value,
    MatrixSpec Output, VectorSpec FeedForwardNorm, FeedForwardTensors FeedForward, MatrixSpec? Router,
    VectorSpec? QueryNorm, VectorSpec? KeyNorm)
{
    public static LayerTensors Standard(ModelConfig config, int layer)
    {
        string Name(string part) => $"blk.{layer}.{part}.weight";
        var width = config.Width;
        var heads = config.Architecture.Attention.NormalizeHeads;
        var experts = config.ExpertCount;
        MatrixSpec Projection(string part, int columns, int rows) =>
            new(Name(experts == 0 ? $"ffn_{part}" : $"ffn_{part}_exps"), columns, rows, experts);
        return new LayerTensors(
            new(Name("attn_norm"), width),
            new(Name("attn_q"), width, config.QueryWidth),
            new(Name("attn_k"), width, config.KvWidth),
            new(Name("attn_v"), width, config.KvWidth),
            new(Name("attn_output"), config.QueryWidth, width),
            new(Name("ffn_norm"), width),
            new(Projection("gate", width, config.Hidden), Projection("up", width, config.Hidden),
                Projection("down", config.Hidden, width)),
            experts == 0 ? null : new MatrixSpec(Name("ffn_gate_inp"), width, experts),
            heads ? new VectorSpec(Name("attn_q_norm"), config.HeadWidth) : null,
            heads ? new VectorSpec(Name("attn_k_norm"), config.HeadWidth) : null);
    }
}
