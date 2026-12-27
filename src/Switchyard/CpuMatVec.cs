namespace Switchyard;

// Owned by a single generation session. Workers share read-only activations and
// write disjoint row ranges. Parallel.For joins before the next projection.
internal sealed class CpuMatVec
{
    private readonly CpuOptions options;
    private readonly sbyte[] codes;
    private readonly float[] scales;

    public CpuMatVec(CpuOptions options, int maxWidth)
    {
        this.options = options;
        codes = options.Quantize ? new sbyte[maxWidth] : [];
        scales = options.Quantize ? new float[maxWidth / WeightMatrix.Block] : [];
    }

    public void Multiply(float[] input, WeightMatrix matrix, Memory<float> result)
    {
        if (input.Length != matrix.Columns || result.Length != matrix.Rows)
            throw new ArgumentException("Invalid matrix product dimensions.");

        if (matrix.Packed && options.Quantize)
            Quantize(input);
        // Avoid scheduling workers for small matrices. Partition whole rows so
        // dot products have the same reduction order at every thread count.
        var chunks = (int)Math.Min(options.Threads, Math.Min(matrix.Rows, (long)matrix.Columns * matrix.Rows / 65536));
        if (chunks <= 1)
            Rows(input, matrix, result, 0);
        else
            ParallelRows(input, matrix, result, chunks);
    }

    private void ParallelRows(float[] input, WeightMatrix matrix, Memory<float> result, int chunks)
    {
        Parallel.For(0, chunks, chunk =>
        {
            int first = (int)((long)matrix.Rows * chunk / chunks);
            int end = (int)((long)matrix.Rows * (chunk + 1) / chunks);
            Rows(input, matrix, result[first..end], first);
        });
    }

    private void Rows(float[] input, WeightMatrix matrix, Memory<float> result, int first)
    {
        var count = options.Quantize && matrix.Packed ? matrix.Columns : 0;
        matrix.MultiplyRows(options.Kernel, first, result.Span, input,
            codes.AsSpan(0, count), scales.AsSpan(0, count / WeightMatrix.Block));
    }

    // Symmetric groups of 32 with FP32 scales. Quantize once per matrix, never per row.
    private void Quantize(ReadOnlySpan<float> input)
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
            for (var i = 0; i < size; i++)
                codes[offset + i] = scale == 0 ? (sbyte)0 : (sbyte)Math.Clamp(MathF.Round(group[i] / scale), -127, 127);
        }
    }
}
