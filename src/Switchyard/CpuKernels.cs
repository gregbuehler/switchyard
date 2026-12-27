using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using static Switchyard.WeightMatrix;

namespace Switchyard;

// WeightMatrix checks the shape and slices complete rows before entering these loops.
// Unaligned vector loads stay within one row (FP32) or a single 34-byte block (Q8_0).
internal static class CpuKernels
{
    // Q8_0 scale fields are raw binary16. Cache the conversion once across all
    // models and threads to avoid converting the same values in each dot product.
    private static readonly float[] Scales = CreateScales();

    private static float[] CreateScales()
    {
        var table = new float[ushort.MaxValue + 1];
        for (var i = 0; i < table.Length; i++)
            table[i] = (float)BitConverter.UInt16BitsToHalf((ushort)i);
        return table;
    }

    public static void Float(CpuKernel kernel, ReadOnlySpan<float> weights, ReadOnlySpan<float> input, Span<float> output)
    {
        for (var i = 0; i < output.Length; i++)
        {
            var row = weights.Slice(i * input.Length, input.Length);
            output[i] = kernel switch
            {
                CpuKernel.Avx2 => FloatAvx(row, input),
                CpuKernel.Neon => FloatNeon(row, input),
                _ => Scalar(row, input)
            };
        }
    }

    private static float Scalar(ReadOnlySpan<float> row, ReadOnlySpan<float> input)
    {
        var sum = 0f;
        for (var j = 0; j < row.Length; j++)
            sum += row[j] * input[j];
        return sum;
    }

    private static float FloatNeon(ReadOnlySpan<float> row, ReadOnlySpan<float> input)
    {
        ref var w = ref MemoryMarshal.GetReference(row);
        ref var x = ref MemoryMarshal.GetReference(input);
        var a = Vector128<float>.Zero;
        var b = a;
        var c = a;
        var d = a;
        nuint j = 0;
        for (; j + 16 <= (nuint)row.Length; j += 16)
        {
            a = AdvSimd.FusedMultiplyAdd(a, Vector128.LoadUnsafe(ref w, j), Vector128.LoadUnsafe(ref x, j));
            b = AdvSimd.FusedMultiplyAdd(b, Vector128.LoadUnsafe(ref w, j + 4), Vector128.LoadUnsafe(ref x, j + 4));
            c = AdvSimd.FusedMultiplyAdd(c, Vector128.LoadUnsafe(ref w, j + 8), Vector128.LoadUnsafe(ref x, j + 8));
            d = AdvSimd.FusedMultiplyAdd(d, Vector128.LoadUnsafe(ref w, j + 12), Vector128.LoadUnsafe(ref x, j + 12));
        }
        return Vector128.Sum((a + b) + (c + d)) + Scalar(row[(int)j..], input[(int)j..]);
    }

    private static float FloatAvx(ReadOnlySpan<float> row, ReadOnlySpan<float> input)
    {
        ref var w = ref MemoryMarshal.GetReference(row);
        ref var x = ref MemoryMarshal.GetReference(input);
        var a = Vector256<float>.Zero;
        var b = a;
        var c = a;
        var d = a;
        nuint j = 0;
        for (; j + 32 <= (nuint)row.Length; j += 32)
        {
            a = Vector256.MultiplyAddEstimate(Vector256.LoadUnsafe(ref w, j), Vector256.LoadUnsafe(ref x, j), a);
            b = Vector256.MultiplyAddEstimate(Vector256.LoadUnsafe(ref w, j + 8), Vector256.LoadUnsafe(ref x, j + 8), b);
            c = Vector256.MultiplyAddEstimate(Vector256.LoadUnsafe(ref w, j + 16), Vector256.LoadUnsafe(ref x, j + 16), c);
            d = Vector256.MultiplyAddEstimate(Vector256.LoadUnsafe(ref w, j + 24), Vector256.LoadUnsafe(ref x, j + 24), d);
        }
        return Vector256.Sum((a + b) + (c + d)) + Scalar(row[(int)j..], input[(int)j..]);
    }

    public static void Packed(CpuKernel kernel, ReadOnlySpan<byte> data, ReadOnlySpan<float> input, Span<float> output)
    {
        var stride = input.Length / Block * BlockBytes;
        for (var i = 0; i < output.Length; i++)
        {
            var row = data.Slice(i * stride, stride);
            output[i] = kernel switch
            {
                CpuKernel.Avx2 => PackedAvx(row, input),
                CpuKernel.Neon => PackedNeon(row, input),
                _ => PackedScalar(row, input)
            };
        }
    }

    private static float PackedScalar(ReadOnlySpan<byte> row, ReadOnlySpan<float> input)
    {
        var sum = 0f;
        for (int j = 0, p = 0; j < input.Length; j += Block, p += BlockBytes)
        {
            var scale = (float)BinaryPrimitives.ReadHalfLittleEndian(row[p..]);
            for (var i = 0; i < Block; i++)
                sum += input[j + i] * (scale * unchecked((sbyte)row[p + 2 + i]));
        }
        return sum;
    }

    private static float PackedNeon(ReadOnlySpan<byte> row, ReadOnlySpan<float> input)
    {
        ref var w = ref MemoryMarshal.GetReference(row);
        ref var x = ref MemoryMarshal.GetReference(input);
        var sum = Vector128<float>.Zero;
        for (int j = 0, p = 0; j < input.Length; j += Block, p += BlockBytes)
        {
            var scale = Scales[BinaryPrimitives.ReadUInt16LittleEndian(row[p..])];
            var a = Vector128.LoadUnsafe(ref w, (nuint)p + 2).AsSByte();
            var b = Vector128.LoadUnsafe(ref w, (nuint)p + 18).AsSByte();
            var dot = Neon16(a, ref Unsafe.Add(ref x, j)) + Neon16(b, ref Unsafe.Add(ref x, j + 16));
            sum = AdvSimd.FusedMultiplyAdd(sum, dot, Vector128.Create(scale));
        }
        return Vector128.Sum(sum);
    }

    // Each activation block feeds eight independent accumulators. Unroll the
    // rows so each sum can stay in a register without changing reduction order.
    public static void PackedNeon8(ReadOnlySpan<byte> data, ReadOnlySpan<float> input, Span<float> output)
    {
        var stride = input.Length / Block * BlockBytes;
        ref var x = ref MemoryMarshal.GetReference(input);
        ref var raw = ref MemoryMarshal.GetReference(data);
        for (var row = 0; row < output.Length; row += NeonRows)
        {
            ref var start = ref Unsafe.Add(ref raw, row * stride);
            var s0 = Vector128<float>.Zero;
            var s1 = Vector128<float>.Zero;
            var s2 = Vector128<float>.Zero;
            var s3 = Vector128<float>.Zero;
            var s4 = Vector128<float>.Zero;
            var s5 = Vector128<float>.Zero;
            var s6 = Vector128<float>.Zero;
            var s7 = Vector128<float>.Zero;
            for (int j = 0, p = 0; j < input.Length; j += Block, p += NeonRows * BlockBytes)
            {
                ref var block = ref Unsafe.Add(ref x, j);
                s0 = AddFloatBlock(s0, ref Unsafe.Add(ref start, p), ref block);
                s1 = AddFloatBlock(s1, ref Unsafe.Add(ref start, p + BlockBytes), ref block);
                s2 = AddFloatBlock(s2, ref Unsafe.Add(ref start, p + 2 * BlockBytes), ref block);
                s3 = AddFloatBlock(s3, ref Unsafe.Add(ref start, p + 3 * BlockBytes), ref block);
                s4 = AddFloatBlock(s4, ref Unsafe.Add(ref start, p + 4 * BlockBytes), ref block);
                s5 = AddFloatBlock(s5, ref Unsafe.Add(ref start, p + 5 * BlockBytes), ref block);
                s6 = AddFloatBlock(s6, ref Unsafe.Add(ref start, p + 6 * BlockBytes), ref block);
                s7 = AddFloatBlock(s7, ref Unsafe.Add(ref start, p + 7 * BlockBytes), ref block);
            }
            output[row] = Vector128.Sum(s0);
            output[row + 1] = Vector128.Sum(s1);
            output[row + 2] = Vector128.Sum(s2);
            output[row + 3] = Vector128.Sum(s3);
            output[row + 4] = Vector128.Sum(s4);
            output[row + 5] = Vector128.Sum(s5);
            output[row + 6] = Vector128.Sum(s6);
            output[row + 7] = Vector128.Sum(s7);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> AddFloatBlock(Vector128<float> sum, ref byte block, ref float x)
    {
        var scale = Scales[Unsafe.ReadUnaligned<ushort>(ref block)];
        var a = Vector128.LoadUnsafe(ref block, 2).AsSByte();
        var b = Vector128.LoadUnsafe(ref block, 18).AsSByte();
        var dot = Neon16(a, ref x) + Neon16(b, ref Unsafe.Add(ref x, 16));
        return AdvSimd.FusedMultiplyAdd(sum, dot, Vector128.Create(scale));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Neon16(Vector128<sbyte> v, ref float x)
    {
        var a = Vector128.WidenLower(v);
        var b = Vector128.WidenUpper(v);
        var c0 = Vector128.ConvertToSingle(Vector128.WidenLower(a));
        var c1 = Vector128.ConvertToSingle(Vector128.WidenUpper(a));
        var c2 = Vector128.ConvertToSingle(Vector128.WidenLower(b));
        var c3 = Vector128.ConvertToSingle(Vector128.WidenUpper(b));
        var lo = AdvSimd.FusedMultiplyAdd(c0 * Vector128.LoadUnsafe(ref x), c1, Vector128.LoadUnsafe(ref x, 4));
        var hi = AdvSimd.FusedMultiplyAdd(c2 * Vector128.LoadUnsafe(ref x, 8), c3, Vector128.LoadUnsafe(ref x, 12));
        return lo + hi;
    }

    private static float PackedAvx(ReadOnlySpan<byte> row, ReadOnlySpan<float> input)
    {
        ref var w = ref MemoryMarshal.GetReference(row);
        ref var x = ref MemoryMarshal.GetReference(input);
        var sum = Vector256<float>.Zero;
        for (int j = 0, p = 0; j < input.Length; j += Block, p += BlockBytes)
        {
            var scale = Scales[BinaryPrimitives.ReadUInt16LittleEndian(row[p..])];
            var a = Avx8(ref w, (nuint)p + 2) * Vector256.LoadUnsafe(ref x, (nuint)j);
            var b = Avx8(ref w, (nuint)p + 18) * Vector256.LoadUnsafe(ref x, (nuint)j + 16);
            a = Vector256.MultiplyAddEstimate(Avx8(ref w, (nuint)p + 10), Vector256.LoadUnsafe(ref x, (nuint)j + 8), a);
            b = Vector256.MultiplyAddEstimate(Avx8(ref w, (nuint)p + 26), Vector256.LoadUnsafe(ref x, (nuint)j + 24), b);
            sum = Vector256.MultiplyAddEstimate(a + b, Vector256.Create(scale), sum);
        }
        return Vector256.Sum(sum);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Avx8(ref byte w, nuint offset) =>
        Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Vector64.LoadUnsafe(ref w, offset).AsSByte().ToVector128()));

    public static void Quantized(CpuKernel kernel, ReadOnlySpan<byte> data, ReadOnlySpan<sbyte> input,
        ReadOnlySpan<float> scales, Span<float> output)
    {
        var stride = scales.Length * BlockBytes;
        for (var i = 0; i < output.Length; i++)
        {
            var row = data.Slice(i * stride, stride);
            output[i] = kernel switch
            {
                CpuKernel.Avx2 => QuantizedAvx(row, input, scales),
                CpuKernel.Neon when Dp.IsSupported => QuantizedNeon(row, input, scales),
                _ => QuantizedScalar(row, input, scales)
            };
        }
    }

    private static float QuantizedScalar(ReadOnlySpan<byte> row, ReadOnlySpan<sbyte> input, ReadOnlySpan<float> scales)
    {
        var sum = 0f;
        for (int j = 0, p = 0; j < scales.Length; j++, p += BlockBytes)
        {
            var dot = 0;
            for (var k = 0; k < Block; k++)
                dot += unchecked((sbyte)row[p + 2 + k]) * input[j * Block + k];
            sum += dot * (scales[j] * Scales[BinaryPrimitives.ReadUInt16LittleEndian(row[p..])]);
        }
        return sum;
    }

    private static float QuantizedNeon(ReadOnlySpan<byte> row, ReadOnlySpan<sbyte> input, ReadOnlySpan<float> scales)
    {
        ref var w = ref MemoryMarshal.GetReference(row);
        ref var x = ref MemoryMarshal.GetReference(input);
        var sum = Vector128<float>.Zero;
        for (int j = 0, p = 0; j < scales.Length; j++, p += BlockBytes)
        {
            var lo = Vector128.LoadUnsafe(ref x, (nuint)j * Block);
            var hi = Vector128.LoadUnsafe(ref x, (nuint)j * Block + 16);
            sum = AddQuantizedBlock(sum, ref Unsafe.Add(ref w, p), lo, hi, scales[j]);
        }
        return Vector128.Sum(sum);
    }

    // Each activation pair feeds eight independent sums. Preserve the original
    // per-row dot product and FMA order, including the final horizontal sum.
    public static void QuantizedNeon8(ReadOnlySpan<byte> data, ReadOnlySpan<sbyte> input,
        ReadOnlySpan<float> scales, Span<float> output)
    {
        var stride = scales.Length * BlockBytes;
        ref var codes = ref MemoryMarshal.GetReference(input);
        ref var raw = ref MemoryMarshal.GetReference(data);
        for (var row = 0; row < output.Length; row += NeonRows)
        {
            ref var start = ref Unsafe.Add(ref raw, row * stride);
            var s0 = Vector128<float>.Zero;
            var s1 = Vector128<float>.Zero;
            var s2 = Vector128<float>.Zero;
            var s3 = Vector128<float>.Zero;
            var s4 = Vector128<float>.Zero;
            var s5 = Vector128<float>.Zero;
            var s6 = Vector128<float>.Zero;
            var s7 = Vector128<float>.Zero;
            for (int j = 0, p = 0; j < scales.Length; j++, p += NeonRows * BlockBytes)
            {
                var lo = Vector128.LoadUnsafe(ref codes, (nuint)j * Block);
                var hi = Vector128.LoadUnsafe(ref codes, (nuint)j * Block + 16);
                var d = scales[j];
                s0 = AddQuantizedBlock(s0, ref Unsafe.Add(ref start, p), lo, hi, d);
                s1 = AddQuantizedBlock(s1, ref Unsafe.Add(ref start, p + BlockBytes), lo, hi, d);
                s2 = AddQuantizedBlock(s2, ref Unsafe.Add(ref start, p + 2 * BlockBytes), lo, hi, d);
                s3 = AddQuantizedBlock(s3, ref Unsafe.Add(ref start, p + 3 * BlockBytes), lo, hi, d);
                s4 = AddQuantizedBlock(s4, ref Unsafe.Add(ref start, p + 4 * BlockBytes), lo, hi, d);
                s5 = AddQuantizedBlock(s5, ref Unsafe.Add(ref start, p + 5 * BlockBytes), lo, hi, d);
                s6 = AddQuantizedBlock(s6, ref Unsafe.Add(ref start, p + 6 * BlockBytes), lo, hi, d);
                s7 = AddQuantizedBlock(s7, ref Unsafe.Add(ref start, p + 7 * BlockBytes), lo, hi, d);
            }
            output[row] = Vector128.Sum(s0);
            output[row + 1] = Vector128.Sum(s1);
            output[row + 2] = Vector128.Sum(s2);
            output[row + 3] = Vector128.Sum(s3);
            output[row + 4] = Vector128.Sum(s4);
            output[row + 5] = Vector128.Sum(s5);
            output[row + 6] = Vector128.Sum(s6);
            output[row + 7] = Vector128.Sum(s7);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> AddQuantizedBlock(Vector128<float> sum, ref byte block,
        Vector128<sbyte> lo, Vector128<sbyte> hi, float activationScale)
    {
        var scale = activationScale * Scales[Unsafe.ReadUnaligned<ushort>(ref block)];
        var a = Vector128.LoadUnsafe(ref block, 2).AsSByte();
        var b = Vector128.LoadUnsafe(ref block, 18).AsSByte();
        var dot = Dp.DotProduct(Vector128<int>.Zero, a, lo);
        dot = Dp.DotProduct(dot, b, hi);
        return AdvSimd.FusedMultiplyAdd(sum, Vector128.ConvertToSingle(dot), Vector128.Create(scale));
    }

    private static float QuantizedAvx(ReadOnlySpan<byte> row, ReadOnlySpan<sbyte> input, ReadOnlySpan<float> scales)
    {
        ref var w = ref MemoryMarshal.GetReference(row);
        ref var x = ref MemoryMarshal.GetReference(input);
        var sum = Vector256<float>.Zero;
        for (int j = 0, p = 0; j < scales.Length; j++, p += BlockBytes)
        {
            var scale = scales[j] * Scales[BinaryPrimitives.ReadUInt16LittleEndian(row[p..])];
            // Widen both signed operands. Pair products accumulate directly into int32,
            // including -128 weights, with no saturating 16-bit intermediate.
            var a = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref w, (nuint)p + 2).AsSByte());
            var b = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref w, (nuint)p + 18).AsSByte());
            var lo = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref x, (nuint)j * Block));
            var hi = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref x, (nuint)j * Block + 16));
            var dot = Avx2.MultiplyAddAdjacent(a, lo) + Avx2.MultiplyAddAdjacent(b, hi);
            sum = Vector256.MultiplyAddEstimate(Avx.ConvertToVector256Single(dot), Vector256.Create(scale), sum);
        }
        return Vector256.Sum(sum);
    }
}
