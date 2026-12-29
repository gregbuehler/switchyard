namespace Switchyard;

// One Qwen 3.5/3.6 linear-attention layer. Projection weights live on the
// model. Convolution history and the recurrent matrix belong to each session.
internal sealed class DeltaNet
{
    private readonly record struct Shape(int Kernel, int KeyWidth, int Groups, int Heads, int Inner)
    {
        internal int Channels => checked(2 * Groups * KeyWidth + Inner);
        internal int ValueWidth => Inner / Heads;
        internal int MatrixSize => checked(Inner * KeyWidth);

        internal static Shape Read(ModelConfig config)
        {
            var shape = new Shape(config.SsmKernel, config.SsmState, config.SsmGroups, config.SsmRank, config.SsmInner);
            if (shape.Kernel <= 0 || shape.KeyWidth <= 0 || shape.Groups <= 0 || shape.Heads <= 0 || shape.Inner <= 0 ||
                shape.Heads % shape.Groups != 0 || shape.Inner % shape.Heads != 0)
                throw new InvalidDataException("Invalid Gated DeltaNet head, convolution or state dimensions.");
            _ = shape.MatrixSize;
            _ = checked(shape.Kernel * shape.Channels);
            return shape;
        }
    }

    private sealed class Tensors(Shape shape, int width, int id)
    {
        public MatrixSpec Qkv { get; } = new($"blk.{id}.attn_qkv.weight", width, shape.Channels);
        public MatrixSpec Gate { get; } = new($"blk.{id}.attn_gate.weight", width, shape.Inner);
        public MatrixSpec Alpha { get; } = new($"blk.{id}.ssm_alpha.weight", width, shape.Heads);
        public MatrixSpec Beta { get; } = new($"blk.{id}.ssm_beta.weight", width, shape.Heads);
        public MatrixSpec Output { get; } = new($"blk.{id}.ssm_out.weight", shape.Inner, width);
        public VectorSpec A { get; } = new($"blk.{id}.ssm_a", shape.Heads);
        public VectorSpec Bias { get; } = new($"blk.{id}.ssm_dt.bias", shape.Heads);
        public VectorSpec Norm { get; } = new($"blk.{id}.ssm_norm.weight", shape.ValueWidth);
        public string Convolution { get; } = $"blk.{id}.ssm_conv1d.weight";
    }

    private readonly Shape shape;
    private readonly WeightMatrix qkv, gate, alpha, beta, output;
    private readonly float[] convolution, a, bias, norm;
    private readonly float epsilon;

    public static long WeightBytes(Gguf file, ModelConfig config, int id, Func<MatrixSpec, Gguf, long> product)
    {
        var shape = Shape.Read(config);
        var weights = new Tensors(shape, config.Width, id);
        return checked(product(weights.Qkv, file) + product(weights.Gate, file) + product(weights.Alpha, file) +
            product(weights.Beta, file) + product(weights.Output, file) + weights.A.Bytes(file) +
            weights.Bias.Bytes(file) + weights.Norm.Bytes(file) +
            file.StorageBytes(weights.Convolution, false, shape.Kernel, shape.Channels));
    }

    public DeltaNet(Gguf file, ModelConfig config, int id, CpuOptions cpu, bool interleave)
    {
        shape = Shape.Read(config);
        epsilon = config.Epsilon;
        var weights = new Tensors(shape, config.Width, id);
        WeightMatrix Load(MatrixSpec matrix) => matrix.Load(file, cpu.Packed, interleave);
        qkv = Load(weights.Qkv);
        gate = Load(weights.Gate);
        alpha = Load(weights.Alpha);
        beta = Load(weights.Beta);
        output = Load(weights.Output);
        convolution = file.ReadTensor(weights.Convolution, shape.Kernel, shape.Channels);
        a = weights.A.Load(file);
        bias = weights.Bias.Load(file);
        norm = weights.Norm.Load(file);
    }

    public static long StateBytes(ModelConfig config)
    {
        var s = Shape.Read(config);
        // The convolution's most recent sample shares the projection buffer.
        return checked(sizeof(float) * ((long)s.MatrixSize + s.Kernel * s.Channels + s.Inner + 2L * s.Heads));
    }

    public State CreateState() => new(this);

    public void Forward(State state, float[] normalized, float[] projected, CpuMatVec matVec)
    {
        if (state.Owner != this)
            throw new ArgumentException("DeltaNet state belongs to another layer.");
        matVec.Project(normalized, new(qkv, state.Qkv), new(gate, state.Gate));
        matVec.Project(normalized, new(alpha, state.Alpha), new(beta, state.Beta));
        DeltaRule.Convolve(state.Qkv, convolution, state.History, shape.Kernel);
        DeltaRule.NormalizeKeys(state.Qkv, shape.Groups, shape.KeyWidth, epsilon);
        state.Update(matVec.Workers);
        matVec.Multiply(state.Gate, output, projected);
    }

    internal sealed class State
    {
        internal readonly DeltaNet Owner;
        internal readonly float[] Qkv, Gate, Alpha, Beta, History;
        private readonly float[] memory;
        private readonly Action<int> process;
        private int workers;

        internal State(DeltaNet owner)
        {
            Owner = owner;
            var s = owner.shape;
            Qkv = new float[s.Channels];
            Gate = new float[s.Inner];
            Alpha = new float[s.Heads];
            Beta = new float[s.Heads];
            History = new float[(s.Kernel - 1) * s.Channels];
            memory = new float[s.MatrixSize];
            process = Process;
        }

        // The remaining buffers are overwritten by the next projections.
        internal void CopyTo(State destination)
        {
            if (Owner != destination.Owner)
                throw new ArgumentException("Cannot copy DeltaNet state between different layers.");
            History.CopyTo(destination.History, 0);
            memory.CopyTo(destination.memory, 0);
        }

        internal void Update(CpuWorkers team)
        {
            workers = memory.Length >= 16384 ? Math.Min(Owner.shape.Heads, team.Count) : 1;
            if (workers == 1)
                Process(0);
            else
                team.Run(process);
        }

        private void Process(int index)
        {
            if (index >= workers)
                return;
            var s = Owner.shape;
            var start = (int)((long)index * s.Heads / workers);
            var end = (int)((long)(index + 1) * s.Heads / workers);
            for (int head = start; head < end; head++)
            {
                // The GGUF converter tiles V heads in group order. Q and K
                // are repeated by modulo, unlike the source HF row order.
                int group = head % s.Groups;
                var query = Qkv.AsSpan(group * s.KeyWidth, s.KeyWidth);
                var key = Qkv.AsSpan((s.Groups + group) * s.KeyWidth, s.KeyWidth);
                var value = Qkv.AsSpan(2 * s.Groups * s.KeyWidth + head * s.ValueWidth, s.ValueWidth);
                var z = Gate.AsSpan(head * s.ValueWidth, s.ValueWidth);
                var matrix = memory.AsSpan(head * s.ValueWidth * s.KeyWidth, s.ValueWidth * s.KeyWidth);
                DeltaRule.Update(query, key, value, z, matrix, Owner.norm, Alpha[head] + Owner.bias[head],
                    Owner.a[head], Beta[head], Owner.epsilon);
            }
        }
    }
}
