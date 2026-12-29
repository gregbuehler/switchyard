using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Switchyard;

// Each row is either contiguous FP32 or a whole number of GGUF blocks.
// Only the requested embedding row is expanded. A tied output shares this owner.
internal sealed partial class WeightMatrix
{
    public const int Block = 32;
    public const int BlockBytes = sizeof(ushort) + Block;
    public const int NeonRows = 8;
    public int Columns { get; }
    public int Rows { get; }
    public int Stride { get; }
    public uint Type { get; }
    public ReadOnlySpan<byte> RawBytes => blocks != null ? blocks : MemoryMarshal.AsBytes(values.AsSpan());
    public bool Packed => blocks != null;
    public int RowGroup { get; } = 1;
    private readonly byte[]? blocks;
    private readonly float[]? values;

    public MetalOutput CreateMetalOutput(bool quantized)
    {
        if (Type != 8)
            throw new NotSupportedException("--metal-output requires packed Q8_0 vocabulary weights.");
        return new(Columns, Rows, RowGroup, blocks!, quantized);
    }

    public WeightMatrix(int columns, int rows, float[] data)
    {
        if (columns <= 0 || rows <= 0 || data.Length != checked(rows * columns))
            throw new ArgumentException("Invalid FP32 matrix.");
        (Columns, Rows, Stride, values) = (columns, rows, columns, data);
    }

    public WeightMatrix(int columns, int rows, byte[] data, bool interleave = false)
        : this(columns, rows, data, 8, interleave) { }

    internal WeightMatrix(int columns, int rows, byte[] data, uint type, bool interleave)
    {
        var (size, bytes) = BlockFormat(type);
        if (columns <= 0 || columns % size != 0 || rows <= 0 ||
            data.Length != checked(columns / size * bytes * rows))
            throw new ArgumentException("Invalid packed matrix.");
        if (type == 40)
            BlockQuant.ValidateNvfp4(data);
        (Columns, Rows, Stride, blocks, Type) = (columns, rows, columns / size * bytes, data, type);
        if (type == 8 && interleave && rows % NeonRows == 0)
        {
            RowGroup = NeonRows;
            Interleave(data);
        }
    }

    internal static (int Elements, int Bytes) BlockFormat(uint type) => type switch
    {
        1 or 30 => (1, sizeof(ushort)),
        2 or 20 => (32, 18),
        3 => (32, 20),
        8 => (Block, BlockBytes),
        10 => (256, 84),
        23 => (256, 136),
        40 => (64, 36),
        _ => (KQuant.Block, KQuant.BlockBytes(type))
    };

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
        else if (Type != 8)
            Expand(Type, blocks.AsSpan(row * Stride, Stride), output);
        else
        {
            var lane = row % RowGroup;
            var start = (row - lane) * Stride + lane * BlockBytes;
            Expand(blocks.AsSpan(start), output, RowGroup);
        }
    }

    internal static void Expand(uint type, ReadOnlySpan<byte> data, Span<float> output)
    {
        if (type == 8)
            Expand(data, output);
        else if (type is >= 11 and <= 14)
            KQuant.Expand(type, data, output);
        else
            BlockQuant.Expand(type, data, output);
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

    internal void MultiplyFourFloat(int first, ReadOnlySpan<float> x0, ReadOnlySpan<float> x1,
        ReadOnlySpan<float> x2, ReadOnlySpan<float> x3, Span<float> a, Span<float> b, Span<float> c, Span<float> d)
    {
        if (Type != 8 || blocks == null || !AdvSimd.Arm64.IsSupported || first < 0 || first > Rows - a.Length
            || x0.Length != Columns || x1.Length != Columns || x2.Length != Columns || x3.Length != Columns
            || RowGroup != NeonRows || first % RowGroup != 0 || a.Length % RowGroup != 0
            || a.Length != b.Length || a.Length != c.Length || a.Length != d.Length)
            throw new ArgumentException("Invalid batched FP32 projection.");
        CpuKernels.FourPackedNeon(blocks.AsSpan(first * Stride, a.Length * Stride), x0, x1, x2, x3, a, b, c, d);
    }

    internal void MultiplyFour(int first, ReadOnlySpan<CpuKernels.Quartet> inputs,
        Span<float> a, Span<float> b, Span<float> c, Span<float> d, ReadOnlySpan<Vector128<int>> sums = default)
    {
        if (blocks == null || inputs.Length != Columns / Block || first < 0 || first > Rows - a.Length || first % RowGroup != 0 ||
            a.Length % RowGroup != 0 || a.Length != b.Length || a.Length != c.Length || a.Length != d.Length)
            throw new ArgumentException("Invalid four-way projection.");
        var data = blocks.AsSpan(first * Stride, a.Length * Stride);
        if (Type is >= 11 and <= 14)
            KQuant.MultiplyFour(Type, data, inputs, a, b, c, d, sums);
        else if (Type == 8 && RowGroup == NeonRows && Dp.IsSupported)
            CpuKernels.FourNeon(data, inputs, a, b, c, d);
        else if (Type == 8 && RowGroup == 1 && Avx2.IsSupported)
            CpuKernels.FourAvx(data, inputs, a, b, c, d);
        else
            throw new NotSupportedException("Unsupported batched weight layout.");
    }

    public void MultiplyRows(CpuKernel kernel, int first, Span<float> result, ReadOnlySpan<float> input,
        ReadOnlySpan<sbyte> quantized, ReadOnlySpan<float> scales, ReadOnlySpan<int> sums = default)
    {
        if (input.Length != Columns || first < 0 || first > Rows - result.Length)
            throw new ArgumentException("Invalid matrix product dimensions.");
        if (blocks == null)
            CpuKernels.Float(kernel, values.AsSpan(first * Stride, result.Length * Stride), input, result);
        else
        {
            var data = blocks.AsSpan(first * Stride, result.Length * Stride);
            if (!quantized.IsEmpty && (quantized.Length != Columns || Columns % Block != 0 || scales.Length != Columns / Block))
                throw new ArgumentException("Invalid Q8 activation dimensions.");

            if (Type is >= 11 and <= 14)
                KQuant.Multiply(Type, kernel, data, input, quantized, scales, result, sums);
            else if (Type != 8)
                BlockQuant.Multiply(Type, kernel, data, input, quantized, scales, result);
            else if (RowGroup == NeonRows)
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
