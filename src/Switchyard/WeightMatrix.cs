using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Switchyard;

// Each row is either contiguous FP32 or a whole number of GGUF Q8_0 blocks.
// Only the requested embedding row is expanded. A tied output shares this owner.
internal sealed class WeightMatrix
{
    public const int Block = 32;
    public const int BlockBytes = sizeof(ushort) + Block;
    public const int NeonRows = 8;
    public int Columns { get; }
    public int Rows { get; }
    public int Stride { get; }
    public bool Packed => blocks != null;
    public int RowGroup { get; } = 1;
    private readonly byte[]? blocks;
    private readonly float[]? values;

    public MetalOutput CreateMetalOutput(bool quantized) =>
        new(Columns, Rows, RowGroup, blocks ?? throw new NotSupportedException(
            "--metal-output requires packed Q8_0 vocabulary weights."), quantized);

    public WeightMatrix(int columns, int rows, float[] data)
    {
        if (columns <= 0 || rows <= 0 || data.Length != checked(rows * columns))
            throw new ArgumentException("Invalid FP32 matrix.");
        (Columns, Rows, Stride, values) = (columns, rows, columns, data);
    }

    public WeightMatrix(int columns, int rows, byte[] data, bool interleave = false)
    {
        if (columns <= 0 || columns % Block != 0 || rows <= 0 ||
            data.Length != checked(columns / Block * BlockBytes * rows))
            throw new ArgumentException("Invalid Q8_0 matrix.");
        (Columns, Rows, Stride, blocks) = (columns, rows, columns / Block * BlockBytes, data);
        if (interleave && rows % NeonRows == 0)
        {
            RowGroup = NeonRows;
            Interleave(data);
        }
    }

    // Transpose whole Q8_0 blocks within groups of eight rows. The scale and
    // signed bytes stay together. Scratch holds only one group at a time.
    private void Interleave(Span<byte> data)
    {
        var size = NeonRows * Stride;
        var scratch = ArrayPool<byte>.Shared.Rent(size);
        try
        {
            for (var start = 0; start < data.Length; start += size)
            {
                var group = data.Slice(start, size);
                group.CopyTo(scratch);
                for (var offset = 0; offset < Stride; offset += BlockBytes)
                    for (var r = 0; r < NeonRows; r++)
                        scratch.AsSpan(r * Stride + offset, BlockBytes)
                            .CopyTo(group.Slice(offset * NeonRows + r * BlockBytes, BlockBytes));
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(scratch);
        }
    }

    public void ReadRow(int row, Span<float> output)
    {
        if ((uint)row >= Rows || output.Length != Columns)
            throw new ArgumentException("Invalid embedding row or output width.");
        if (blocks == null)
            values.AsSpan(row * Columns, Columns).CopyTo(output);
        else
        {
            var lane = row % RowGroup;
            var start = (row - lane) * Stride + lane * BlockBytes;
            Expand(blocks.AsSpan(start), output, RowGroup);
        }
    }

    internal static void Expand(ReadOnlySpan<byte> data, Span<float> output, int rowGroup = 1)
    {
        for (int p = 0, j = 0; j < output.Length; p += rowGroup * BlockBytes, j += Block)
        {
            var scale = (float)BinaryPrimitives.ReadHalfLittleEndian(data[p..]);
            for (var i = 0; i < Block; i++)
                output[j + i] = scale * unchecked((sbyte)data[p + 2 + i]);
        }
    }

    internal void MultiplyFour(int first, ReadOnlySpan<CpuKernels.Quartet> inputs,
        Span<float> a, Span<float> b, Span<float> c, Span<float> d)
    {
        if (blocks == null || inputs.Length != Columns / Block || first % RowGroup != 0 ||
            a.Length % RowGroup != 0 || a.Length != b.Length || a.Length != c.Length || a.Length != d.Length)
            throw new ArgumentException("Invalid four-way projection.");
        var data = blocks.AsSpan(first * Stride, a.Length * Stride);
        if (RowGroup == NeonRows && Dp.IsSupported)
            CpuKernels.FourNeon(data, inputs, a, b, c, d);
        else if (RowGroup == 1 && Avx2.IsSupported)
            CpuKernels.FourAvx(data, inputs, a, b, c, d);
        else
            throw new NotSupportedException("Unsupported batched weight layout.");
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
            if (!quantized.IsEmpty && (quantized.Length != Columns || scales.Length != Columns / Block))
                throw new ArgumentException("Invalid Q8 activation dimensions.");

            if (RowGroup == NeonRows)
            {
                if (kernel != CpuKernel.Neon || !AdvSimd.Arm64.IsSupported ||
                    first % NeonRows != 0 || result.Length % NeonRows != 0)
                    throw new ArgumentException("Expected whole groups of NEON rows.");
                if (quantized.IsEmpty)
                    CpuKernels.PackedNeon8(data, input, result);
                else if (Dp.IsSupported)
                    CpuKernels.QuantizedNeon8(data, quantized, scales, result);
                else
                    throw new NotSupportedException("Interleaved Q8 inputs require ARM dot products.");
            }
            else if (quantized.IsEmpty)
                CpuKernels.Packed(kernel, data, input, result);
            else
                CpuKernels.Quantized(kernel, data, quantized, scales, result);
        }
    }
}
