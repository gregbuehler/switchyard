using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;

namespace Switchyard;

internal static partial class KQuant
{
    // Each vector covers four consecutive 32-value groups. Keep the two
    // 16-value halves separate until the signed or affine scales are applied.
    private static void MultiplyNeon(uint type, ReadOnlySpan<byte> data, ReadOnlySpan<sbyte> codes,
        ReadOnlySpan<float> scales, ReadOnlySpan<int> sums, Span<float> result)
    {
        ref var raw = ref MemoryMarshal.GetReference(data);
        ref var input = ref MemoryMarshal.GetReference(codes);
        ref var factor = ref MemoryMarshal.GetReference(scales);
        ref var totals = ref MemoryMarshal.GetReference(sums);
        var bytes = BlockBytes(type);
        for (int row = 0, p = 0; row < result.Length; row++)
        {
            var sum = 0f;
            for (var j = 0; j < scales.Length; j += Groups, p += bytes)
            {
                ref var block = ref Unsafe.Add(ref raw, p);
                ref var x = ref Unsafe.Add(ref input, j * WeightMatrix.Block);
                Vector128<float> a, b;
                if (type == 12)
                {
                    AffineFields(ref block, out var s, out var highS, out var m, out var highM);
                    var d = ReadScale(ref block);
                    var min = ReadScale(ref Unsafe.Add(ref block, 2));
                    a = NeonQ4(ref Unsafe.Add(ref block, 16), ref x, s, m, d, min,
                        Vector128.LoadUnsafe(ref totals, (nuint)j));
                    b = NeonQ4(ref Unsafe.Add(ref block, 80), ref Unsafe.Add(ref x, 128), highS, highM, d, min,
                        Vector128.LoadUnsafe(ref totals, (nuint)j + 4));
                }
                else
                {
                    var d = ReadScale(ref Unsafe.Add(ref block, 208));
                    a = NeonQ6(ref block, ref x, 0, d);
                    b = NeonQ6(ref block, ref Unsafe.Add(ref x, 128), 1, d);
                }
                a *= Vector128.LoadUnsafe(ref factor, (nuint)j);
                b *= Vector128.LoadUnsafe(ref factor, (nuint)j + 4);
                // Match the scalar addition order even across superblocks.
                sum = sum + a[0] + a[1] + a[2] + a[3] + b[0] + b[1] + b[2] + b[3];
            }
            result[row] = sum;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> NeonDots(Vector128<byte> a, Vector128<byte> b,
        Vector128<byte> c, Vector128<byte> d, ref sbyte x)
    {
        var p = Dp.DotProduct(Vector128<int>.Zero, a.AsSByte(), Vector128.LoadUnsafe(ref x));
        var q = Dp.DotProduct(Vector128<int>.Zero, b.AsSByte(), Vector128.LoadUnsafe(ref x, 32));
        var r = Dp.DotProduct(Vector128<int>.Zero, c.AsSByte(), Vector128.LoadUnsafe(ref x, 64));
        var s = Dp.DotProduct(Vector128<int>.Zero, d.AsSByte(), Vector128.LoadUnsafe(ref x, 96));
        return ReduceDots(p, q, r, s);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> ReduceDots(Vector128<int> p, Vector128<int> q, Vector128<int> r, Vector128<int> s)
    {
        var pq = AdvSimd.Arm64.AddPairwise(p, q);
        var rs = AdvSimd.Arm64.AddPairwise(r, s);
        return AdvSimd.Arm64.AddPairwise(pq, rs);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> NeonQ4Dots(ref byte weights, ref sbyte x)
    {
        var mask = Vector128.Create((byte)15);
        var ab = Vector128.LoadUnsafe(ref weights);
        var cd = Vector128.LoadUnsafe(ref weights, 32);
        return NeonDots(ab & mask, ab >> 4, cd & mask, cd >> 4, ref x);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> NeonQ4(ref byte weights, ref sbyte x, uint scales, uint minima,
        float d, float dMin, Vector128<int> totals)
    {
        var scale = Widen(scales) * d;
        var min = Widen(minima) * dMin;
        // Nonzero affine minima let us accumulate both halves in integer
        // registers and do one reduction. Zero lanes need separate FP32
        // products to retain the scalar rounding, even in a mixed block.
        if (!Vector128.EqualsAny(min, Vector128<float>.Zero))
        {
            var mask = Vector128.Create((byte)15);
            var ab = Vector128.LoadUnsafe(ref weights);
            var cd = Vector128.LoadUnsafe(ref weights, 32);
            var p = Dp.DotProduct(Vector128<int>.Zero, (ab & mask).AsSByte(), Vector128.LoadUnsafe(ref x));
            var q = Dp.DotProduct(Vector128<int>.Zero, (ab >> 4).AsSByte(), Vector128.LoadUnsafe(ref x, 32));
            var r = Dp.DotProduct(Vector128<int>.Zero, (cd & mask).AsSByte(), Vector128.LoadUnsafe(ref x, 64));
            var t = Dp.DotProduct(Vector128<int>.Zero, (cd >> 4).AsSByte(), Vector128.LoadUnsafe(ref x, 96));
            ab = Vector128.LoadUnsafe(ref weights, 16);
            cd = Vector128.LoadUnsafe(ref weights, 48);
            p = Dp.DotProduct(p, (ab & mask).AsSByte(), Vector128.LoadUnsafe(ref x, 16));
            q = Dp.DotProduct(q, (ab >> 4).AsSByte(), Vector128.LoadUnsafe(ref x, 48));
            r = Dp.DotProduct(r, (cd & mask).AsSByte(), Vector128.LoadUnsafe(ref x, 80));
            t = Dp.DotProduct(t, (cd >> 4).AsSByte(), Vector128.LoadUnsafe(ref x, 112));
            return scale * Vector128.ConvertToSingle(ReduceDots(p, q, r, t)) - min * Vector128.ConvertToSingle(totals);
        }

        var lo = NeonQ4Dots(ref weights, ref x);
        var hi = NeonQ4Dots(ref Unsafe.Add(ref weights, 16), ref Unsafe.Add(ref x, 16));
        var product = scale * Vector128.ConvertToSingle(lo + hi) - min * Vector128.ConvertToSingle(totals);
        var split = scale * Vector128.ConvertToSingle(lo) + scale * Vector128.ConvertToSingle(hi);
        return Vector128.ConditionalSelect(Vector128.Equals(min, Vector128<float>.Zero), split, product);

        static Vector128<float> Widen(uint values) => Vector128.ConvertToSingle(
            Vector128.WidenLower(Vector128.WidenLower(Vector128.CreateScalar(values).AsByte())).AsInt32());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<int> NeonQ6Dots(ref byte weights, ref byte planes, ref sbyte x)
    {
        var ab = Vector128.LoadUnsafe(ref weights);
        var cd = Vector128.LoadUnsafe(ref weights, 32);
        var high = Vector128.LoadUnsafe(ref planes);
        var low = Vector128.Create((byte)15);
        var mask = Vector128.Create((byte)48);
        var bias = Vector128.Create((byte)32);
        return NeonDots(((ab & low) | ((high << 4) & mask)) - bias,
            ((cd & low) | ((high << 2) & mask)) - bias,
            ((ab >> 4) | (high & mask)) - bias, ((cd >> 4) | ((high >> 2) & mask)) - bias, ref x);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> NeonQ6(ref byte block, ref sbyte x, int half, float d)
    {
        ref var weights = ref Unsafe.Add(ref block, half * 64);
        ref var planes = ref Unsafe.Add(ref block, 128 + half * 32);
        var lo = NeonQ6Dots(ref weights, ref planes, ref x);
        var hi = NeonQ6Dots(ref Unsafe.Add(ref weights, 16), ref Unsafe.Add(ref planes, 16), ref Unsafe.Add(ref x, 16));
        var packed = Vector64.LoadUnsafe(ref block, (nuint)(192 + half * 8)).AsInt16();
        var even = AdvSimd.SignExtendWideningLower((packed << 8) >> 8);
        var odd = AdvSimd.SignExtendWideningLower(packed >> 8);
        return Vector128.ConvertToSingle(even) * d * Vector128.ConvertToSingle(lo)
            + Vector128.ConvertToSingle(odd) * d * Vector128.ConvertToSingle(hi);
    }

    // Four positions reuse one unpacked weight group. A lane now follows
    // one position, so additions still visit groups from left to right.
    private static void MultiplyFourNeon(uint type, ReadOnlySpan<byte> data, ReadOnlySpan<CpuKernels.Quartet> inputs,
        Span<float> a, Span<float> b, Span<float> c, Span<float> d, ReadOnlySpan<Vector128<int>> sums)
    {
        var bytes = BlockBytes(type);
        for (int row = 0, p = 0; row < a.Length; row++)
        {
            var result = Vector128<float>.Zero;
            for (var j = 0; j < inputs.Length; j += Groups, p += bytes)
            {
                var dataBlock = data.Slice(p, bytes);
                if (type == 12)
                {
                    ref var raw = ref MemoryMarshal.GetReference(dataBlock);
                    AffineFields(ref raw, out var s, out var highS, out var m, out var highM);
                    var scale = ReadScale(ref raw);
                    var min = ReadScale(ref Unsafe.Add(ref raw, 2));
                    // Each 32-byte load supplies two adjacent groups. The
                    // four positions share both the nibbles and the scales.
                    Q4Pair(ref Unsafe.Add(ref raw, 16), inputs, sums, j, s, m, scale, min, ref result);
                    Q4Pair(ref Unsafe.Add(ref raw, 48), inputs, sums, j + 2, s >> 16, m >> 16, scale, min, ref result);
                    Q4Pair(ref Unsafe.Add(ref raw, 80), inputs, sums, j + 4, highS, highM, scale, min, ref result);
                    Q4Pair(ref Unsafe.Add(ref raw, 112), inputs, sums, j + 6, highS >> 16, highM >> 16, scale, min, ref result);
                    continue;
                }
                var block = new Superblock(type, dataBlock);
                for (var group = 0; group < Groups; group++)
                {
                    var w = block.Unpack(group);
                    var index = j + group;
                    var total = sums.IsEmpty ? Vector128<int>.Zero : sums[index];
                    result += ProductFourNeon(w.Lo, w.Hi, in inputs[index], total, w.ScaleLo, w.ScaleHi, w.Min);
                }
            }
            a[row] = result[0];
            b[row] = result[1];
            c[row] = result[2];
            d[row] = result[3];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Q4Pair(ref byte codes, ReadOnlySpan<CpuKernels.Quartet> inputs, ReadOnlySpan<Vector128<int>> sums,
        int j, uint scales, uint minima, float d, float dMin, ref Vector128<float> result)
    {
        var mask = Vector128.Create((byte)15);
        var lo = Vector128.LoadUnsafe(ref codes);
        var hi = Vector128.LoadUnsafe(ref codes, 16);
        var first = d * (byte)scales;
        var second = d * (byte)(scales >> 8);
        result += ProductFourNeon((lo & mask).AsSByte(), (hi & mask).AsSByte(),
            in inputs[j], sums[j], first, first, dMin * (byte)minima);
        result += ProductFourNeon((lo >> 4).AsSByte(), (hi >> 4).AsSByte(),
            in inputs[j + 1], sums[j + 1], second, second, dMin * (byte)(minima >> 8));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> ProductFourNeon(Vector128<sbyte> lo, Vector128<sbyte> hi,
        in CpuKernels.Quartet x, Vector128<int> total, float scaleLo, float scaleHi, float min)
    {
        var a = Dot(lo, x.A.Lo);
        var b = Dot(lo, x.B.Lo);
        var c = Dot(lo, x.C.Lo);
        var d = Dot(lo, x.D.Lo);
        if (min == 0)
        {
            var first = ReduceDots(a, b, c, d);
            var last = ReduceDots(Dot(hi, x.A.Hi), Dot(hi, x.B.Hi), Dot(hi, x.C.Hi), Dot(hi, x.D.Hi));
            return (Vector128.ConvertToSingle(first) * scaleLo + Vector128.ConvertToSingle(last) * scaleHi) * x.Scales;
        }
        var dots = ReduceDots(Dp.DotProduct(a, hi, x.A.Hi), Dp.DotProduct(b, hi, x.B.Hi),
            Dp.DotProduct(c, hi, x.C.Hi), Dp.DotProduct(d, hi, x.D.Hi));
        return (Vector128.ConvertToSingle(dots) * scaleLo - Vector128.ConvertToSingle(total) * min) * x.Scales;

        static Vector128<int> Dot(Vector128<sbyte> w, Vector128<sbyte> x) => Dp.DotProduct(Vector128<int>.Zero, w, x);
    }
}
