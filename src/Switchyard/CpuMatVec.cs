using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Switchyard;

// Projection groups share one input. Quantize once, then give each worker
// disjoint rows in every matrix. The session owns its activation buffers.
internal sealed class CpuMatVec
{
    internal readonly record struct Projection(WeightMatrix Matrix, Memory<float> Output);
    private readonly CpuOptions options;
    private readonly CpuWorkers team;
    private readonly Action<int> process;
    private readonly sbyte[] codes;
    private readonly float[] scales;
    private readonly Projection[] group = new Projection[3];
    private float[] input = [];
    private int count;
    private int chunks;

    public CpuMatVec(CpuOptions options, int maxWidth, CpuWorkers team)
    {
        this.options = options;
        this.team = team;
        process = Process;
        codes = options.Quantize ? new sbyte[maxWidth] : [];
        scales = options.Quantize ? new float[maxWidth / WeightMatrix.Block] : [];
    }

    public void Multiply(float[] input, WeightMatrix matrix, Memory<float> result) =>
        Project(input, new Projection(matrix, result));

    public void Multiply(float[] input, MetalOutput matrix, float[] result)
    {
        if (options.Quantize)
        {
            if (input.Length > codes.Length || input.Length % WeightMatrix.Block != 0)
                throw new ArgumentException("Invalid quantized activation dimensions.");
            Quantize(input);
        }
        matrix.Multiply(input, codes, scales, result);
    }

    public void Project(float[] values, params ReadOnlySpan<Projection> projections)
    {
        if (projections.Length is < 1 or > 3)
            throw new ArgumentException("Expected one to three projections.");
        var quantize = false;
        long rows = 0;
        foreach (var (matrix, output) in projections)
        {
            if (values.Length != matrix.Columns || output.Length != matrix.Rows)
                throw new ArgumentException("Invalid matrix product dimensions.");
            quantize |= matrix.Packed && options.Quantize;
            rows += matrix.Rows;
        }
        if (quantize)
        {
            if (values.Length > codes.Length)
                throw new ArgumentException("Input exceeds the activation workspace.");
            Quantize(values);
        }
        projections.CopyTo(group);
        input = values;
        count = projections.Length;
        // Avoid parallel dispatch for small matrices.
        chunks = rows * values.Length >= 32768L * team.Count ? team.Count : 1;
        if (chunks == 1)
            Process(0);
        else
            team.Run(process);
    }

    private void Process(int index)
    {
        for (var i = 0; i < count; i++)
        {
            var (matrix, output) = group[i];
            var groups = matrix.Rows / matrix.RowGroup;
            var first = (int)((long)groups * index / chunks) * matrix.RowGroup;
            var end = (int)((long)groups * (index + 1) / chunks) * matrix.RowGroup;
            var length = options.Quantize && matrix.Packed ? matrix.Columns : 0;
            matrix.MultiplyRows(options.Kernel, first, output.Span[first..end], input,
                codes.AsSpan(0, length), scales.AsSpan(0, length / WeightMatrix.Block));
        }
    }

    // Symmetric groups of 32 with FP32 scales. Quantize once per group of projections.
    private void Quantize(ReadOnlySpan<float> input)
    {
        if (options.Kernel != CpuKernel.Scalar)
        {
            QuantizeVector(input);
            return;
        }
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
