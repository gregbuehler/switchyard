namespace Switchyard;

// Qwen 3.5 and 3.6 share this GGUF architecture. Text uses a single position
// on all three mRoPE axes, so split-half rotation on the rotary prefix suffices.
internal static class Qwen35Architecture
{
    public static ModelArchitecture Mixture { get; } = new("qwen35moe",
        new(RotaryLayout.SplitHalf, true, HeadDimensions.Explicit), FeedForwardKind.Routed, Qwen35Text.Profile)
    {
        Hybrid = true,
        BindLayer = (config, id) =>
        {
            var layer = LayerTensors.Standard(config, id);
            return layer with
            {
                Query = layer.Query with { Rows = checked(2 * config.QueryWidth) },
                FeedForwardNorm = new($"blk.{id}.post_attention_norm.weight", config.Width)
            };
        }
    };

    // Each full-attention head has a contiguous query followed by a gate.
    // Keep gates in the projection buffer while normalized queries attend.
    public static void UnpackQueries(ReadOnlySpan<float> packed, Span<float> queries, int headWidth)
    {
        for (var offset = 0; offset < queries.Length; offset += headWidth)
            packed.Slice(2 * offset, headWidth).CopyTo(queries[offset..]);
    }

    public static void GateAttention(ReadOnlySpan<float> packed, Span<float> attention, int headWidth)
    {
        for (var offset = 0; offset < attention.Length; offset += headWidth)
        {
            var gate = packed.Slice(2 * offset + headWidth, headWidth);
            for (var i = 0; i < gate.Length; i++)
                attention[offset + i] *= 1f / (1f + MathF.Exp(-gate[i]));
        }
    }
}
