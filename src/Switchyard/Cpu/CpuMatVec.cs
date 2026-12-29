using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Switchyard;

// Projection groups share one input. Quantize once, then give each worker
// disjoint rows in every matrix. The session owns its activation buffers.
internal sealed partial class CpuMatVec
{
    internal readonly record struct Projection(WeightMatrix Matrix, Memory<float> Output);
    private readonly CpuOptions options;
    private readonly CpuWorkers team;
    internal CpuWorkers Workers => team;
    private readonly Action<int> process;
    private readonly sbyte[] codes;
    private readonly float[] scales;
    private readonly int[] sums;
    private readonly Projection[] group = new Projection[3];
    private float[] input = [];
    private int count;
    private int chunks;
    private CpuMatVec[]? batch;
    private int batchCount;
    private bool quantized;
    private CpuKernels.Quartet[] packed = [];
    private Vector128<int>[] packedSums = [];

    public CpuMatVec(CpuOptions options, int maxWidth, CpuWorkers team)
    {
        this.options = options;
        this.team = team;
        process = Process;
        codes = options.Quantize ? new sbyte[maxWidth] : [];
        scales = options.Quantize ? new float[maxWidth / WeightMatrix.Block] : [];
        sums = options.Quantize ? new int[scales.Length] : [];
    }

    public void Multiply(float[] input, WeightMatrix matrix, Memory<float> result) =>
        Project(input, new Projection(matrix, result));

    public void Multiply(float[] input, MetalOutput matrix, float[] result)
    {
        if (options.Quantize)
        {
            if (input.Length > codes.Length || input.Length % WeightMatrix.Block != 0)
                throw new ArgumentException("Invalid quantized activation dimensions.");
            Quantize(input, needSums: false);
        }
        matrix.Multiply(input, codes, scales, result);
    }

    public void Project(float[] values, params ReadOnlySpan<Projection> projections)
    {
        Prepare(values, projections);
        Dispatch();
    }

    internal void Prepare(float[] values, params ReadOnlySpan<Projection> projections)
    {
        if (projections.Length is < 1 or > 3)
            throw new ArgumentException("Expected one to three projections.");
        var quantize = false;
        var needSums = false;
        long rows = 0;
        foreach (var (matrix, output) in projections)
        {
            if (values.Length != matrix.Columns || output.Length != matrix.Rows)
                throw new ArgumentException("Invalid matrix product dimensions.");
            quantize |= matrix.Packed && options.Quantize;
            needSums |= matrix.Type is 12 or 13;
            rows += matrix.Rows;
        }
        if (quantize && projections[0].Matrix.Device == null)
        {
            if (values.Length > codes.Length)
                throw new ArgumentException("Input exceeds the activation workspace.");
            Quantize(values, needSums);
        }
        quantized = quantize;
        projections.CopyTo(group);
        input = values;
        count = projections.Length;
        // Avoid parallel dispatch for small matrices.
        chunks = rows * values.Length >= 32768L * team.Count ? team.Count : 1;
    }

    // All positions in a transformer layer have the same projection shapes.
    // Dispatch once for the entire group and walk each weight tile across tokens.
    internal static void ProjectBatch(CpuMatVec[] inputs, int length)
    {
        if (length <= 0 || length > inputs.Length)
            throw new ArgumentOutOfRangeException(nameof(length));
        var first = inputs[0];
        for (var t = 1; t < length; t++)
        {
            var lane = inputs[t];
            if (lane.count != first.count || lane.options != first.options)
                throw new ArgumentException("Incompatible projection groups.");
            for (var i = 0; i < first.count; i++)
                if (lane.group[i].Matrix != first.group[i].Matrix)
                    throw new ArgumentException("Incompatible batch weights.");
        }
        PrepareBatch(inputs, length);
        try
        {
            first.Dispatch();
        }
        finally
        {
            first.batch = null;
        }
    }

    private static void PrepareBatch(CpuMatVec[] inputs, int length)
    {
        var first = inputs[0];
        var needsOctets = false;
        var needsQuartets = false;
        var needsSums = false;
        for (var i = 0; i < first.count; i++)
        {
            var type = first.group[i].Matrix.Type;
            needsOctets |= type == 12;
            needsQuartets |= type == 8 || first.options.InterleaveRows && type is >= 11 and <= 14;
            needsSums |= first.options.InterleaveRows && type is 12 or 13;
        }
        if (needsOctets && length >= 8 && first.quantized && first.options.Kernel == CpuKernel.Avx2 &&
            first.group[0].Matrix.Device == null)
            first.PackOctets(inputs, length);
        if (first.quantized && first.group[0].Matrix.Device == null && needsQuartets &&
            (first.options.Kernel == CpuKernel.Avx2 || first.options.InterleaveRows))
        {
            var blocks = first.input.Length / WeightMatrix.Block;
            var required = length / 4 * blocks;
            if (first.packed.Length < required)
                first.packed = new CpuKernels.Quartet[required];
            if (needsSums && first.packedSums.Length < required)
                first.packedSums = new Vector128<int>[required];
            // Pack four adjacent positions together once for all projections.
            // The corresponding scales fit in a single SIMD register.
            for (var t = 0; t + 4 <= length; t += 4)
            {
                var a = inputs[t];
                var b = inputs[t + 1];
                var c = inputs[t + 2];
                var d = inputs[t + 3];
                for (var j = 0; j < blocks; j++)
                {
                    var index = t / 4 * blocks + j;
                    first.packed[index] = new CpuKernels.Quartet(
                        a.Block(j), b.Block(j), c.Block(j), d.Block(j),
                        Vector128.Create(a.scales[j], b.scales[j], c.scales[j], d.scales[j]));
                    if (needsSums)
                        first.packedSums[index] = Vector128.Create(a.sums[j], b.sums[j], c.sums[j], d.sums[j]);
                }
            }
        }
        first.batch = inputs;
        first.batchCount = length;
    }

    private CpuKernels.Activation Block(int index) =>
        new(Vector128.LoadUnsafe(ref codes[index * WeightMatrix.Block]),
            Vector128.LoadUnsafe(ref codes[index * WeightMatrix.Block + 16]));

    private KQuant.Lane KInput(int projection, int start, int stop, int length) =>
        new(codes.AsSpan(0, length), scales.AsSpan(0, length / WeightMatrix.Block),
            sums.AsSpan(0, length / WeightMatrix.Block), group[projection].Output.Span[start..stop]);

    private void Dispatch()
    {
        if (group[0].Matrix.Device is { } device)
        {
            ProjectCuda(device);
            return;
        }
        if (chunks == 1)
            Process(0);
        else
            team.Run(process);
    }

    private void Process(int index)
    {
        for (var i = 0; i < count; i++)
        {
            var matrix = group[i].Matrix;
            var groups = matrix.Rows / matrix.RowGroup;
            var first = (int)((long)groups * index / chunks) * matrix.RowGroup;
            var end = (int)((long)groups * (index + 1) / chunks) * matrix.RowGroup;
            ProcessRows(i, first, end);
        }
    }

    // The expert scheduler may assign a different row range to every worker.
    private void ProcessRows(int i, int first, int end)
    {
        var (matrix, output) = group[i];
        var length = options.Quantize && matrix.Packed ? matrix.Columns : 0;
        if (batch == null)
        {
            matrix.MultiplyRows(options.Kernel, first, output.Span[first..end], input,
                codes.AsSpan(0, length), scales.AsSpan(0, length / WeightMatrix.Block), sums.AsSpan(0, length / WeightMatrix.Block));
            return;
        }
        var stride = matrix.Packed ? matrix.Stride : matrix.Stride * sizeof(float);
        // The AVX2 Q6_K kernel prepares bias corrections once per row tile.
        // Amortize that cost across more rows while bounding weight reuse.
        var tileBytes = length != 0 && matrix.Type == 14 && options.Kernel == CpuKernel.Avx2 ? 256 * 1024 : 32 * 1024;
        var tile = Math.Max(1, tileBytes / stride / matrix.RowGroup) * matrix.RowGroup;
        for (var start = first; start < end; start += tile)
        {
            var stop = Math.Min(end, start + tile);
            var t = 0;
            if (length != 0 && matrix.Type is >= 11 and <= 14 && options.Kernel == CpuKernel.Avx2)
            {
                var data = matrix.RawBytes.Slice(start * stride, (stop - start) * stride);
                if (matrix.Type == 12 && batchCount >= 8)
                    ProjectOctets(data, i, start, stop, length, ref t);
                for (; t + 4 <= batchCount; t += 4)
                    KQuant.MultiplyFourAvx(matrix.Type, data,
                        batch[t].KInput(i, start, stop, length), batch[t + 1].KInput(i, start, stop, length),
                        batch[t + 2].KInput(i, start, stop, length), batch[t + 3].KInput(i, start, stop, length));
                if (t + 2 <= batchCount)
                {
                    KQuant.MultiplyTwoAvx(matrix.Type, data,
                        batch[t].KInput(i, start, stop, length), batch[t + 1].KInput(i, start, stop, length));
                    t += 2;
                }
            }
            else if (length != 0 && packed.Length > 0 &&
                (matrix.Type is >= 11 and <= 14 || matrix.Type == 8 &&
                    (matrix.RowGroup == WeightMatrix.NeonRows || options.Kernel == CpuKernel.Avx2)))
            {
                var blocks = length / WeightMatrix.Block;
                for (; t + 4 <= batchCount; t += 4)
                    matrix.MultiplyFour(start, packed.AsSpan(t / 4 * blocks, blocks),
                        batch[t].group[i].Output.Span[start..stop],
                        batch[t + 1].group[i].Output.Span[start..stop],
                        batch[t + 2].group[i].Output.Span[start..stop],
                        batch[t + 3].group[i].Output.Span[start..stop],
                        matrix.Type is 12 or 13 ? packedSums.AsSpan(t / 4 * blocks, blocks) : default);
            }
            else if (!options.Quantize && options.Kernel == CpuKernel.Neon && matrix.RowGroup == WeightMatrix.NeonRows)
            {
                for (; t + 4 <= batchCount; t += 4)
                    matrix.MultiplyFourFloat(start, batch[t].input, batch[t + 1].input, batch[t + 2].input, batch[t + 3].input,
                        batch[t].group[i].Output.Span[start..stop],
                        batch[t + 1].group[i].Output.Span[start..stop],
                        batch[t + 2].group[i].Output.Span[start..stop],
                        batch[t + 3].group[i].Output.Span[start..stop]);
            }
            for (; t < batchCount; t++)
            {
                var lane = batch[t];
                matrix.MultiplyRows(options.Kernel, start, lane.group[i].Output.Span[start..stop], lane.input,
                    lane.codes.AsSpan(0, length), lane.scales.AsSpan(0, length / WeightMatrix.Block),
                    lane.sums.AsSpan(0, length / WeightMatrix.Block));
            }
        }
    }

    // Symmetric groups of 32 with FP32 scales. Quantize once per group of projections.
    private void Quantize(ReadOnlySpan<float> input, bool needSums = true)
    {
        if (input.Length % WeightMatrix.Block != 0)
            throw new ArgumentException("Q8 activations require groups of 32 inputs.");
        if (options.Kernel != CpuKernel.Scalar)
            QuantizeVector(input);
        else
            QuantizeScalar(input);
        if (needSums)
            KQuant.SumCodes(codes.AsSpan(0, input.Length), sums.AsSpan(0, input.Length / WeightMatrix.Block));
    }

    private void QuantizeScalar(ReadOnlySpan<float> input)
    {
        const int size = WeightMatrix.Block;
        for (var offset = 0; offset < input.Length; offset += size)
        {
            var group = input.Slice(offset, size);
            var peak = 0f;
            foreach (var value in group)
                peak = MathF.Max(peak, MathF.Abs(value));
            if (!float.IsFinite(peak))
                throw new InvalidDataException("Cannot quantize a non-finite activation.");
            var scale = peak / 127f;
            scales[offset / size] = scale;
            QuantizeBlock(group, offset, scale);
        }
    }

    // Max over unsigned magnitudes also puts infinities and NaNs above every
    // finite value. Preserve round-to-even and division by the FP32 scale.
    private void QuantizeVector(ReadOnlySpan<float> input)
    {
        ref var x = ref MemoryMarshal.GetReference(input);
        for (var i = 0; i < input.Length; i += WeightMatrix.Block)
        {
            var a = Vector256.LoadUnsafe(ref x, (nuint)i);
            var b = Vector256.LoadUnsafe(ref x, (nuint)i + 8);
            var c = Vector256.LoadUnsafe(ref x, (nuint)i + 16);
            var d = Vector256.LoadUnsafe(ref x, (nuint)i + 24);
            var ab = Vector256.Max(Vector256.Abs(a).AsUInt32(), Vector256.Abs(b).AsUInt32());
            var cd = Vector256.Max(Vector256.Abs(c).AsUInt32(), Vector256.Abs(d).AsUInt32());
            var v = Vector256.Max(ab, cd);
            var m = Vector128.Max(v.GetLower(), v.GetUpper());
            var peak = BitConverter.UInt32BitsToSingle(Math.Max(Math.Max(m[0], m[1]), Math.Max(m[2], m[3])));
            if (!float.IsFinite(peak))
                throw new InvalidDataException("Cannot quantize a non-finite activation.");
            var scale = peak / 127f;
            scales[i / WeightMatrix.Block] = scale;
            if (!float.IsNormal(scale))
            {
                QuantizeBlock(input.Slice(i, WeightMatrix.Block), i, scale);
                continue;
            }
            var divisor = Vector256.Create(scale);
            var lo = Vector256.Narrow(Codes(a, divisor), Codes(b, divisor));
            var hi = Vector256.Narrow(Codes(c, divisor), Codes(d, divisor));
            Vector256.Narrow(lo, hi).StoreUnsafe(ref codes[i]);
        }

        static Vector256<int> Codes(Vector256<float> values, Vector256<float> divisor) =>
            Vector256.ConvertToInt32(Vector256.Round(values / divisor));
    }

    private void QuantizeBlock(ReadOnlySpan<float> group, int offset, float scale)
    {
        for (var i = 0; i < group.Length; i++)
            codes[offset + i] = scale == 0 ? (sbyte)0 : (sbyte)Math.Clamp(MathF.Round(group[i] / scale), -127, 127);
    }
}
