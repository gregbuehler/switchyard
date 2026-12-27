using System.Buffers.Binary;

namespace Switchyard;

// Each row is either contiguous FP32 or a whole number of GGUF Q8_0 blocks.
// Only the requested embedding row is expanded. A tied output shares this owner.
internal sealed class WeightMatrix
{
    public const int Block = 32;
    public const int BlockBytes = sizeof(ushort) + Block;
    public int Columns { get; }
    public int Rows { get; }
    public int Stride { get; }
    public bool Packed => blocks != null;
    private readonly byte[]? blocks;
    private readonly float[]? values;

    public WeightMatrix(int columns, int rows, float[] data)
    {
        if (columns <= 0 || rows <= 0 || data.Length != checked(rows * columns))
            throw new ArgumentException("Invalid FP32 matrix.");
        (Columns, Rows, Stride, values) = (columns, rows, columns, data);
    }

    public WeightMatrix(int columns, int rows, byte[] data)
    {
        if (columns <= 0 || columns % Block != 0 || rows <= 0 ||
            data.Length != checked(columns / Block * BlockBytes * rows))
            throw new ArgumentException("Invalid Q8_0 matrix.");
        (Columns, Rows, Stride, blocks) = (columns, rows, columns / Block * BlockBytes, data);
    }

    public void ReadRow(int row, Span<float> output)
    {
        if ((uint)row >= Rows || output.Length != Columns)
            throw new ArgumentException("Invalid embedding row or output width.");
        if (blocks == null)
            values.AsSpan(row * Columns, Columns).CopyTo(output);
        else
            Expand(blocks.AsSpan(row * Stride, Stride), output);
    }

    internal static void Expand(ReadOnlySpan<byte> data, Span<float> output)
    {
        for (int p = 0, j = 0; j < output.Length; p += BlockBytes, j += Block)
        {
            var scale = (float)BinaryPrimitives.ReadHalfLittleEndian(data[p..]);
            for (var i = 0; i < Block; i++)
                output[j + i] = scale * unchecked((sbyte)data[p + 2 + i]);
        }
    }

    public void MultiplyRows(CpuKernel kernel, int first, Span<float> result, ReadOnlySpan<float> input,
        ReadOnlySpan<sbyte> quantized, ReadOnlySpan<float> scales)
    {
        if (input.Length != Columns || first < 0 || first > Rows - result.Length)
            throw new ArgumentException("Invalid matrix product dimensions.");
        if (blocks == null)
            CpuKernels.Float(kernel, values.AsSpan(first * Stride, result.Length * Stride), input, result);
        else
        {
            var data = blocks.AsSpan(first * Stride, result.Length * Stride);
            if (quantized.IsEmpty)
                CpuKernels.Packed(kernel, data, input, result);
            else
            {
                if (quantized.Length != Columns || scales.Length != Columns / Block)
                    throw new ArgumentException("Invalid Q8 activation dimensions.");
                CpuKernels.Quantized(kernel, data, quantized, scales, result);
            }
        }
    }
}
