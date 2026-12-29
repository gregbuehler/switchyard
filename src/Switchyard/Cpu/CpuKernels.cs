using System.Buffers.Binary;
using System.Diagnostics.CodeAnalysis;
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
    // GGUF block scales are raw binary16. Cache the conversion once across all
    // models and threads to avoid converting the same values in each dot product.
    private static readonly float[] Scales = CreateScales();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float HalfValue(ushort bits) => Scales[bits];

    internal static void ExpandHalf(ReadOnlySpan<byte> data, Span<float> output)
    {
        for (var i = 0; i < output.Length; i++)
            output[i] = Scales[BinaryPrimitives.ReadUInt16LittleEndian(data[(2 * i)..])];
    }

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
        return Dot16(c0, c1, c2, c3, ref x);
    }

    // Widen each half-block only once for four adjacent prompt positions.
    // Keep the same pairs, FMA order and horizontal reduction as PackedNeon8.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void FourPackedNeon(ReadOnlySpan<byte> data, ReadOnlySpan<float> x0, ReadOnlySpan<float> x1,
        ReadOnlySpan<float> x2, ReadOnlySpan<float> x3, Span<float> a, Span<float> b, Span<float> c, Span<float> d)
    {
        var stride = x0.Length / Block * BlockBytes;
        ref var raw = ref MemoryMarshal.GetReference(data);
        ref var ax = ref MemoryMarshal.GetReference(x0);
        ref var bx = ref MemoryMarshal.GetReference(x1);
        ref var cx = ref MemoryMarshal.GetReference(x2);
        ref var dx = ref MemoryMarshal.GetReference(x3);
        for (var row = 0; row < a.Length; row++)
        {
            var lane = row % NeonRows;
            ref var start = ref Unsafe.Add(ref raw, (row - lane) * stride + lane * BlockBytes);
            var sa = Vector128<float>.Zero;
            var sb = sa;
            var sc = sa;
            var sd = sa;
            for (int j = 0, p = 0; j < x0.Length; j += Block, p += NeonRows * BlockBytes)
            {
                ref var w = ref Unsafe.Add(ref start, p);
                var scale = Vector128.Create(Scales[Unsafe.ReadUnaligned<ushort>(ref w)]);
                var lo = Vector128.LoadUnsafe(ref w, 2).AsSByte();
                var hi = Vector128.LoadUnsafe(ref w, 18).AsSByte();
                FourNeon16(lo, ref Unsafe.Add(ref ax, j), ref Unsafe.Add(ref bx, j), ref Unsafe.Add(ref cx, j),
                    ref Unsafe.Add(ref dx, j), out var a0, out var b0, out var c0, out var d0);
                FourNeon16(hi, ref Unsafe.Add(ref ax, j + 16), ref Unsafe.Add(ref bx, j + 16),
                    ref Unsafe.Add(ref cx, j + 16), ref Unsafe.Add(ref dx, j + 16),
                    out var a1, out var b1, out var c1, out var d1);
                sa = AdvSimd.FusedMultiplyAdd(sa, a0 + a1, scale);
                sb = AdvSimd.FusedMultiplyAdd(sb, b0 + b1, scale);
                sc = AdvSimd.FusedMultiplyAdd(sc, c0 + c1, scale);
                sd = AdvSimd.FusedMultiplyAdd(sd, d0 + d1, scale);
            }
            a[row] = Vector128.Sum(sa);
            b[row] = Vector128.Sum(sb);
            c[row] = Vector128.Sum(sc);
            d[row] = Vector128.Sum(sd);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FourNeon16(Vector128<sbyte> v, ref float ax, ref float bx, ref float cx, ref float dx,
        out Vector128<float> a, out Vector128<float> b, out Vector128<float> c, out Vector128<float> d)
    {
        var low = Vector128.WidenLower(v);
        var high = Vector128.WidenUpper(v);
        var c0 = Vector128.ConvertToSingle(Vector128.WidenLower(low));
        var c1 = Vector128.ConvertToSingle(Vector128.WidenUpper(low));
        var c2 = Vector128.ConvertToSingle(Vector128.WidenLower(high));
        var c3 = Vector128.ConvertToSingle(Vector128.WidenUpper(high));
        a = Dot16(c0, c1, c2, c3, ref ax);
        b = Dot16(c0, c1, c2, c3, ref bx);
        c = Dot16(c0, c1, c2, c3, ref cx);
        d = Dot16(c0, c1, c2, c3, ref dx);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Dot16(Vector128<float> c0, Vector128<float> c1, Vector128<float> c2,
        Vector128<float> c3, ref float x)
    {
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

    internal readonly record struct Activation(Vector128<sbyte> Lo, Vector128<sbyte> Hi);
    internal readonly record struct Quartet(Activation A, Activation B, Activation C, Activation D, Vector128<float> Scales);

    // One weight load feeds four independent tokens. Keep the same grouping
    // of integer products and floating-point sums as single-token decoding.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void FourNeon(ReadOnlySpan<byte> data, ReadOnlySpan<Quartet> inputs,
        Span<float> a, Span<float> b, Span<float> c, Span<float> d)
    {
        var stride = inputs.Length * BlockBytes;
        ref var raw = ref MemoryMarshal.GetReference(data);
        // All 65,536 binary16 bit patterns are in the table. An unchecked
        // ushort index keeps the JIT from spilling accumulators on each lookup.
        ref var table = ref MemoryMarshal.GetArrayDataReference(Scales);
        ref var input = ref MemoryMarshal.GetReference(inputs);
        for (var row = 0; row < a.Length; row += 4)
        {
            var lane = row % NeonRows;
            ref var start = ref Unsafe.Add(ref raw, (row - lane) * stride + lane * BlockBytes);
            var s00 = Vector128<float>.Zero;
            var s01 = Vector128<float>.Zero;
            var s02 = Vector128<float>.Zero;
            var s03 = Vector128<float>.Zero;
            var s10 = Vector128<float>.Zero;
            var s11 = Vector128<float>.Zero;
            var s12 = Vector128<float>.Zero;
            var s13 = Vector128<float>.Zero;
            var s20 = Vector128<float>.Zero;
            var s21 = Vector128<float>.Zero;
            var s22 = Vector128<float>.Zero;
            var s23 = Vector128<float>.Zero;
            var s30 = Vector128<float>.Zero;
            var s31 = Vector128<float>.Zero;
            var s32 = Vector128<float>.Zero;
            var s33 = Vector128<float>.Zero;
            for (int j = 0, p = 0; j < inputs.Length; j++, p += NeonRows * BlockBytes)
            {
                ref var x = ref Unsafe.Add(ref input, j);
                // Load each activation once and keep its two halves live across rows.
                var aLo = x.A.Lo;
                var aHi = x.A.Hi;
                var bLo = x.B.Lo;
                var bHi = x.B.Hi;
                var cLo = x.C.Lo;
                var cHi = x.C.Hi;
                var dLo = x.D.Lo;
                var dHi = x.D.Hi;
                ref var w0 = ref Unsafe.Add(ref start, p);
                var scale0 = x.Scales * Unsafe.Add(ref table, Unsafe.ReadUnaligned<ushort>(ref w0));
                var lo0 = Vector128.LoadUnsafe(ref w0, 2).AsSByte();
                var hi0 = Vector128.LoadUnsafe(ref w0, 18).AsSByte();
                s00 = NeonDot(s00, lo0, hi0, scale0, aLo, aHi, 0);
                s01 = NeonDot(s01, lo0, hi0, scale0, bLo, bHi, 1);
                s02 = NeonDot(s02, lo0, hi0, scale0, cLo, cHi, 2);
                s03 = NeonDot(s03, lo0, hi0, scale0, dLo, dHi, 3);
                ref var w1 = ref Unsafe.Add(ref w0, BlockBytes);
                var scale1 = x.Scales * Unsafe.Add(ref table, Unsafe.ReadUnaligned<ushort>(ref w1));
                var lo1 = Vector128.LoadUnsafe(ref w1, 2).AsSByte();
                var hi1 = Vector128.LoadUnsafe(ref w1, 18).AsSByte();
                s10 = NeonDot(s10, lo1, hi1, scale1, aLo, aHi, 0);
                s11 = NeonDot(s11, lo1, hi1, scale1, bLo, bHi, 1);
                s12 = NeonDot(s12, lo1, hi1, scale1, cLo, cHi, 2);
                s13 = NeonDot(s13, lo1, hi1, scale1, dLo, dHi, 3);
                ref var w2 = ref Unsafe.Add(ref w0, 2 * BlockBytes);
                var scale2 = x.Scales * Unsafe.Add(ref table, Unsafe.ReadUnaligned<ushort>(ref w2));
                var lo2 = Vector128.LoadUnsafe(ref w2, 2).AsSByte();
                var hi2 = Vector128.LoadUnsafe(ref w2, 18).AsSByte();
                s20 = NeonDot(s20, lo2, hi2, scale2, aLo, aHi, 0);
                s21 = NeonDot(s21, lo2, hi2, scale2, bLo, bHi, 1);
                s22 = NeonDot(s22, lo2, hi2, scale2, cLo, cHi, 2);
                s23 = NeonDot(s23, lo2, hi2, scale2, dLo, dHi, 3);
                ref var w3 = ref Unsafe.Add(ref w0, 3 * BlockBytes);
                var scale3 = x.Scales * Unsafe.Add(ref table, Unsafe.ReadUnaligned<ushort>(ref w3));
                var lo3 = Vector128.LoadUnsafe(ref w3, 2).AsSByte();
                var hi3 = Vector128.LoadUnsafe(ref w3, 18).AsSByte();
                s30 = NeonDot(s30, lo3, hi3, scale3, aLo, aHi, 0);
                s31 = NeonDot(s31, lo3, hi3, scale3, bLo, bHi, 1);
                s32 = NeonDot(s32, lo3, hi3, scale3, cLo, cHi, 2);
                s33 = NeonDot(s33, lo3, hi3, scale3, dLo, dHi, 3);
            }
            a[row] = Vector128.Sum(s00);
            b[row] = Vector128.Sum(s01);
            c[row] = Vector128.Sum(s02);
            d[row] = Vector128.Sum(s03);
            a[row + 1] = Vector128.Sum(s10);
            b[row + 1] = Vector128.Sum(s11);
            c[row + 1] = Vector128.Sum(s12);
            d[row + 1] = Vector128.Sum(s13);
            a[row + 2] = Vector128.Sum(s20);
            b[row + 2] = Vector128.Sum(s21);
            c[row + 2] = Vector128.Sum(s22);
            d[row + 2] = Vector128.Sum(s23);
            a[row + 3] = Vector128.Sum(s30);
            b[row + 3] = Vector128.Sum(s31);
            c[row + 3] = Vector128.Sum(s32);
            d[row + 3] = Vector128.Sum(s33);
        }
    }

    public static void FourAvx(ReadOnlySpan<byte> data, ReadOnlySpan<Quartet> inputs,
        Span<float> a, Span<float> b, Span<float> c, Span<float> d)
    {
        var stride = inputs.Length * BlockBytes;
        ref var raw = ref MemoryMarshal.GetReference(data);
        for (var row = 0; row < a.Length; row++)
        {
            ref var start = ref Unsafe.Add(ref raw, row * stride);
            var s0 = Vector256<float>.Zero;
            var s1 = s0;
            var s2 = s0;
            var s3 = s0;
            for (int j = 0, p = 0; j < inputs.Length; j++, p += BlockBytes)
            {
                ref readonly var x = ref inputs[j];
                ref var w = ref Unsafe.Add(ref start, p);
                var scales = x.Scales * Scales[Unsafe.ReadUnaligned<ushort>(ref w)];
                var lo = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref w, 2).AsSByte());
                var hi = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref w, 18).AsSByte());
                s0 = AvxDot(s0, lo, hi, scales[0], x.A);
                s1 = AvxDot(s1, lo, hi, scales[1], x.B);
                s2 = AvxDot(s2, lo, hi, scales[2], x.C);
                s3 = AvxDot(s3, lo, hi, scales[3], x.D);
            }
            a[row] = Vector256.Sum(s0);
            b[row] = Vector256.Sum(s1);
            c[row] = Vector256.Sum(s2);
            d[row] = Vector256.Sum(s3);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> NeonDot(Vector128<float> sum, Vector128<sbyte> lo, Vector128<sbyte> hi,
        Vector128<float> scales, Vector128<sbyte> xLo, Vector128<sbyte> xHi, [ConstantExpected(Max = 3)] byte lane)
    {
        var dot = Dp.DotProduct(Vector128<int>.Zero, lo, xLo);
        dot = Dp.DotProduct(dot, hi, xHi);
        return AdvSimd.Arm64.FusedMultiplyAddBySelectedScalar(sum, Vector128.ConvertToSingle(dot), scales, lane);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> AvxDot(Vector256<float> sum, Vector256<short> lo, Vector256<short> hi,
        float scale, Activation x)
    {
        var dot = Avx2.MultiplyAddAdjacent(lo, Avx2.ConvertToVector256Int16(x.Lo)) +
            Avx2.MultiplyAddAdjacent(hi, Avx2.ConvertToVector256Int16(x.Hi));
        return Vector256.MultiplyAddEstimate(Avx.ConvertToVector256Single(dot), Vector256.Create(scale), sum);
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
