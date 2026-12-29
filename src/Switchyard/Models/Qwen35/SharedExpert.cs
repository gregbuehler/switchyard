namespace Switchyard;

// One dense SwiGLU branch alongside the normalized top-k routed experts.
// Its independent scalar gate sees the same unrounded input as the router.
internal sealed class SharedExpert
{
    internal sealed class Scratch(int width, int sharedWidth)
    {
        internal readonly float[] Gate = new float[sharedWidth], Up = new float[sharedWidth], Output = new float[width];
    }

    private readonly WeightMatrix gate, up, down;
    private readonly float[] selector;

    private static (FeedForwardTensors Mlp, VectorSpec Selector) Bind(ModelConfig config, int id)
    {
        var inner = config.SharedWidth;
        var width = config.Width;
        var prefix = $"blk.{id}.ffn_";
        return (new(new(prefix + "gate_shexp.weight", width, inner),
            new(prefix + "up_shexp.weight", width, inner),
            new(prefix + "down_shexp.weight", inner, width)),
            new(prefix + "gate_inp_shexp.weight", width));
    }

    internal static long WeightBytes(Gguf file, ModelConfig config, int id, Func<MatrixSpec, Gguf, long> product)
    {
        var (mlp, selector) = Bind(config, id);
        return checked(product(mlp.Gate, file) + product(mlp.Up, file) + product(mlp.Down, file) + selector.Bytes(file));
    }

    internal SharedExpert(Gguf file, ModelConfig config, int id, CpuOptions cpu, bool interleave)
    {
        var (mlp, scale) = Bind(config, id);
        gate = mlp.Gate.Load(file, cpu.Packed, interleave);
        up = mlp.Up.Load(file, cpu.Packed, interleave);
        down = mlp.Down.Load(file, cpu.Packed, interleave);
        selector = scale.Load(file);
    }

    internal void Add(float[] normalized, float[] projected, CpuMatVec matVec, Scratch scratch)
    {
        matVec.Project(normalized, new(gate, scratch.Gate), new(up, scratch.Up));
        for (var i = 0; i < scratch.Gate.Length; i++)
        {
            var x = scratch.Gate[i];
            scratch.Gate[i] = x / (1 + MathF.Exp(-x)) * scratch.Up[i];
        }
        matVec.Multiply(scratch.Gate, down, scratch.Output);
        float logit = 0;
        for (var i = 0; i < normalized.Length; i++)
            logit += selector[i] * normalized[i];
        var scale = 1f / (1 + MathF.Exp(-logit));
        for (var i = 0; i < projected.Length; i++)
            projected[i] += scale * scratch.Output[i];
    }
}
