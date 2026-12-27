using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Switchyard;

internal static partial class KQuant
{
    // Contiguous groups let AVX2 process all eight activation scales of a
    // superblock at once. A lane represents one independently scored token.
    internal readonly ref struct Lane(ReadOnlySpan<sbyte> codes, ReadOnlySpan<float> scales,
        ReadOnlySpan<int> sums, Span<float> output)
    {
        public readonly ReadOnlySpan<sbyte> Codes = codes;
        public readonly ReadOnlySpan<float> Scales = scales;
        public readonly ReadOnlySpan<int> Sums = sums;
        public readonly Span<float> Output = output;

        public void Validate(int width, int rows)
        {
            if (Codes.Length != width || Scales.Length != width / WeightMatrix.Block ||
                Sums.Length != Scales.Length || Output.Length != rows)
                throw new ArgumentException("Inconsistent AVX2 K-quant projection.");
        }
    }

    // Called after checking the data length and activation dimensions in Multiply.
    private static void MultiplyAvx(uint type, ReadOnlySpan<byte> data, Lane x)
    {
        var bytes = BlockBytes(type);
        ref var raw = ref MemoryMarshal.GetReference(data);
        for (int row = 0, p = 0; row < x.Output.Length; row++)
        {
            float sum = 0;
            for (var j = 0; j < x.Scales.Length; j += Groups, p += bytes)
            {
                ref var dataBlock = ref Unsafe.Add(ref raw, p);
                var parts = type == 12 ? AvxBlock.ProjectQ4(ref dataBlock, x, j)
                    : new AvxBlock(type, ref dataBlock).Project(x, j);
                // Retain the reference evaluator's left-to-right FP32 order.
                sum = Accumulate(sum, parts);
            }
            x.Output[row] = sum;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Accumulate(float sum, Vector256<float> parts)
    {
        var lo = parts.GetLower();
        var hi = parts.GetUpper();
        return sum + lo[0] + lo[1] + lo[2] + lo[3] + hi[0] + hi[1] + hi[2] + hi[3];
    }

    // Two- and three-token groups are common in sparse prompt batches.
    // Decode the superblock once for a pair, with a serial tail if needed.
    internal static void MultiplyTwoAvx(uint type, ReadOnlySpan<byte> data, Lane a, Lane b)
    {
        var bytes = BlockBytes(type);
        var width = a.Codes.Length;
        var rows = a.Output.Length;
        if (!Avx2.IsSupported || width % Block != 0 || data.Length != (long)rows * (width / Block) * bytes)
            throw new ArgumentException("Invalid AVX2 K-quant matrix.");
        a.Validate(width, rows);
        b.Validate(width, rows);
        ref var raw = ref MemoryMarshal.GetReference(data);
        for (int row = 0, p = 0; row < rows; row++)
        {
            float first = 0, second = 0;
            for (var j = 0; j < a.Scales.Length; j += Groups, p += bytes)
            {
                var block = new AvxBlock(type, ref Unsafe.Add(ref raw, p));
                first = Accumulate(first, block.Project(a, j));
                second = Accumulate(second, block.Project(b, j));
            }
            a.Output[row] = first;
            b.Output[row] = second;
        }
    }

    internal static void MultiplyFourAvx(uint type, ReadOnlySpan<byte> data, Lane a, Lane b, Lane c, Lane d)
    {
        var bytes = BlockBytes(type);
        var width = a.Codes.Length;
        var rows = a.Output.Length;
        if (!Avx2.IsSupported || width % Block != 0 || data.Length != (long)rows * (width / Block) * bytes)
            throw new ArgumentException("Invalid AVX2 K-quant matrix.");
        a.Validate(width, rows);
        b.Validate(width, rows);
        c.Validate(width, rows);
        d.Validate(width, rows);

        ref var raw = ref MemoryMarshal.GetReference(data);
        for (int row = 0, p = 0; row < rows; row++)
        {
            var sum = Vector128<float>.Zero;
            for (var j = 0; j < a.Scales.Length; j += Groups, p += bytes)
            {
                var block = new AvxBlock(type, ref Unsafe.Add(ref raw, p));
                var sa = block.Project(a, j);
                var sb = block.Project(b, j);
                var sc = block.Project(c, j);
                var sd = block.Project(d, j);
                // Transpose four sets of partial sums. Each addition now
                // advances all positions by one group, in original order.
                var ab0 = Avx.UnpackLow(sa, sb);
                var ab1 = Avx.UnpackHigh(sa, sb);
                var cd0 = Avx.UnpackLow(sc, sd);
                var cd1 = Avx.UnpackHigh(sc, sd);
                var g04 = Avx.Shuffle(ab0, cd0, 0x44);
                var g15 = Avx.Shuffle(ab0, cd0, 0xee);
                var g26 = Avx.Shuffle(ab1, cd1, 0x44);
                var g37 = Avx.Shuffle(ab1, cd1, 0xee);
                sum = sum + g04.GetLower() + g15.GetLower() + g26.GetLower() + g37.GetLower();
                sum = sum + g04.GetUpper() + g15.GetUpper() + g26.GetUpper() + g37.GetUpper();
            }
            a.Output[row] = sum[0];
            b.Output[row] = sum[1];
            c.Output[row] = sum[2];
            d.Output[row] = sum[3];
        }
    }

    // Decode directly from one validated 110, 144, 176 or 210 byte block.
    // The unpacked codes live only for its one or four dot products.
    private readonly struct AvxBlock
    {
        private readonly Vector256<byte> w0, w1, w2, w3, w4, w5, w6, w7;
        private readonly Vector256<float> scale, other;
        private readonly byte bias;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public AvxBlock(uint type, ref byte block)
        {
            bias = type == 11 ? (byte)4 : type == 14 ? (byte)32 : (byte)0;
            if (bias != 0)
            {
                var d = (float)Unsafe.ReadUnaligned<Half>(ref Unsafe.Add(ref block, ScaleOffset(type)));
                var scales = type == 11 ? Scales3(ref block) : Vector128.LoadUnsafe(ref block, 192).AsSByte();
                var pairs = Avx2.ConvertToVector256Int16(scales).AsInt32();
                var even = Avx2.ShiftRightArithmetic(Avx2.ShiftLeftLogical(pairs, 16), 16);
                var odd = Avx2.ShiftRightArithmetic(pairs, 16);
                scale = Avx.ConvertToVector256Single(even) * d;
                other = Avx.ConvertToVector256Single(odd) * d;
                if (type == 11)
                {
                    var signs = Vector256.LoadUnsafe(ref block);
                    DecodeThree(Vector256.LoadUnsafe(ref block, 32), signs, out w0, out w1, out w2, out w3);
                    DecodeThree(Vector256.LoadUnsafe(ref block, 64), Avx2.ShiftRightLogical(signs.AsUInt16(), 4).AsByte(),
                        out w4, out w5, out w6, out w7);
                    return;
                }
                DecodeSix(Vector256.LoadUnsafe(ref block), Vector256.LoadUnsafe(ref block, 32),
                    Vector256.LoadUnsafe(ref block, 128), out w0, out w1, out w2, out w3);
                DecodeSix(Vector256.LoadUnsafe(ref block, 64), Vector256.LoadUnsafe(ref block, 96),
                    Vector256.LoadUnsafe(ref block, 160), out w4, out w5, out w6, out w7);
                return;
            }

            Affine(ref block, out scale, out other);
            ref var codes = ref Unsafe.Add(ref block, type == 12 ? 16 : 48);
            var ab = Vector256.LoadUnsafe(ref codes);
            var cd = Vector256.LoadUnsafe(ref codes, 32);
            var ef = Vector256.LoadUnsafe(ref codes, 64);
            var gh = Vector256.LoadUnsafe(ref codes, 96);
            var nibble = Vector256.Create((byte)15);
            w0 = ab & nibble;
            w1 = Avx2.ShiftRightLogical(ab.AsUInt16(), 4).AsByte() & nibble;
            w2 = cd & nibble;
            w3 = Avx2.ShiftRightLogical(cd.AsUInt16(), 4).AsByte() & nibble;
            w4 = ef & nibble;
            w5 = Avx2.ShiftRightLogical(ef.AsUInt16(), 4).AsByte() & nibble;
            w6 = gh & nibble;
            w7 = Avx2.ShiftRightLogical(gh.AsUInt16(), 4).AsByte() & nibble;
            if (type == 13)
            {
                var high = Vector256.LoadUnsafe(ref block, 16).AsUInt16();
                var bit = Vector256.Create((byte)16);
                w0 |= Avx2.ShiftLeftLogical(high, 4).AsByte() & bit;
                w1 |= Avx2.ShiftLeftLogical(high, 3).AsByte() & bit;
                w2 |= Avx2.ShiftLeftLogical(high, 2).AsByte() & bit;
                w3 |= Avx2.ShiftLeftLogical(high, 1).AsByte() & bit;
                w4 |= high.AsByte() & bit;
                w5 |= Avx2.ShiftRightLogical(high, 1).AsByte() & bit;
                w6 |= Avx2.ShiftRightLogical(high, 2).AsByte() & bit;
                w7 |= Avx2.ShiftRightLogical(high, 3).AsByte() & bit;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Affine(ref byte block, out Vector256<float> scale, out Vector256<float> other)
        {
            // Four low fields and four split fields per coefficient. Extract
            // four packed bytes at a time, then widen eight codes together.
            var s = Unsafe.ReadUnaligned<uint>(ref Unsafe.Add(ref block, 4));
            var m = Unsafe.ReadUnaligned<uint>(ref Unsafe.Add(ref block, 8));
            var packed = Unsafe.ReadUnaligned<uint>(ref Unsafe.Add(ref block, 12));
            var highS = (packed & 0x0f0f0f0fu) | ((s & 0xc0c0c0c0u) >> 2);
            var highM = ((packed >> 4) & 0x0f0f0f0fu) | ((m & 0xc0c0c0c0u) >> 2);
            scale = Coefficients(s, highS) * (float)Unsafe.ReadUnaligned<Half>(ref block);
            other = Coefficients(m, highM) * (float)Unsafe.ReadUnaligned<Half>(ref Unsafe.Add(ref block, 2));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<float> Coefficients(uint low, uint high)
        {
            var packed = Vector128.CreateScalar((low & 0x3f3f3f3fu) | ((ulong)high << 32));
            return Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(packed.AsByte()));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<sbyte> Scales3(ref byte block)
        {
            // Only twelve scale bytes precede the final half.
            var lo = Unsafe.ReadUnaligned<ulong>(ref Unsafe.Add(ref block, 96));
            var hi = Unsafe.ReadUnaligned<uint>(ref Unsafe.Add(ref block, 104));
            var low = Vector128.Create(lo, lo >> 4).AsByte() & Vector128.Create((byte)15);
            var high = Vector128.Create(hi << 4, hi << 2, hi, hi >> 2).AsByte() & Vector128.Create((byte)48);
            return ((low | high) - Vector128.Create((byte)32)).AsSByte();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void DecodeThree(Vector256<byte> codes, Vector256<byte> signs,
            out Vector256<byte> a, out Vector256<byte> b, out Vector256<byte> c, out Vector256<byte> d)
        {
            var low = Vector256.Create((byte)3);
            var high = Vector256.Create((byte)4);
            a = (codes & low) | (Avx2.ShiftLeftLogical(signs.AsUInt16(), 2).AsByte() & high);
            b = (Avx2.ShiftRightLogical(codes.AsUInt16(), 2).AsByte() & low) |
                (Avx2.ShiftLeftLogical(signs.AsUInt16(), 1).AsByte() & high);
            c = (Avx2.ShiftRightLogical(codes.AsUInt16(), 4).AsByte() & low) | (signs & high);
            d = (Avx2.ShiftRightLogical(codes.AsUInt16(), 6).AsByte() & low) |
                (Avx2.ShiftRightLogical(signs.AsUInt16(), 1).AsByte() & high);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void DecodeSix(Vector256<byte> ab, Vector256<byte> cd, Vector256<byte> high,
            out Vector256<byte> a, out Vector256<byte> b, out Vector256<byte> c, out Vector256<byte> d)
        {
            var low = Vector256.Create((byte)15);
            var upper = Vector256.Create((byte)48);
            a = (ab & low) | (Avx2.ShiftLeftLogical(high.AsUInt16(), 4).AsByte() & upper);
            b = (cd & low) | (Avx2.ShiftLeftLogical(high.AsUInt16(), 2).AsByte() & upper);
            c = (Avx2.ShiftRightLogical(ab.AsUInt16(), 4).AsByte() & low) | (high & upper);
            d = (Avx2.ShiftRightLogical(cd.AsUInt16(), 4).AsByte() & low) |
                (Avx2.ShiftRightLogical(high.AsUInt16(), 2).AsByte() & upper);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> Dot(Vector256<byte> weight, Vector256<sbyte> input, byte bias)
        {
            // VPMADDUBSW cannot saturate here: 2 * 63 * 128 < 32768.
            // Q3_K and Q6_K store biased codes. Remove that bias per pair
            // before reduction so the two independent 16-code scales survive.
            var pairs = Avx2.MultiplyAddAdjacent(weight, input);
            if (bias != 0)
                pairs -= Avx2.MultiplyAddAdjacent(Vector256.Create(bias), input);
            return Avx2.MultiplyAddAdjacent(pairs, Vector256.Create((short)1));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> FourSums(Vector256<byte> a, Vector256<byte> b, Vector256<byte> c, Vector256<byte> d,
            ref sbyte x, byte bias)
        {
            var ab = Avx2.HorizontalAdd(Dot(a, Vector256.LoadUnsafe(ref x), bias), Dot(b, Vector256.LoadUnsafe(ref x, 32), bias));
            var cd = Avx2.HorizontalAdd(Dot(c, Vector256.LoadUnsafe(ref x, 64), bias), Dot(d, Vector256.LoadUnsafe(ref x, 96), bias));
            return Avx2.HorizontalAdd(ab, cd);
        }

        // Single-position Q4_K consumes each pair of nibbles immediately.
        // Keep four groups live instead of materializing eight code vectors.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<int> Q4Sums(ref byte codes, ref sbyte x)
        {
            var mask = Vector256.Create((byte)15);
            var ab = Vector256.LoadUnsafe(ref codes);
            var cd = Vector256.LoadUnsafe(ref codes, 32);
            return FourSums(ab & mask, Avx2.ShiftRightLogical(ab.AsUInt16(), 4).AsByte() & mask,
                cd & mask, Avx2.ShiftRightLogical(cd.AsUInt16(), 4).AsByte() & mask, ref x, 0);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vector256<float> ProjectQ4(ref byte block, Lane lane, int group)
        {
            ref var x = ref Unsafe.Add(ref MemoryMarshal.GetReference(lane.Codes), group * WeightMatrix.Block);
            Affine(ref block, out var scale, out var other);
            var first = Q4Sums(ref Unsafe.Add(ref block, 16), ref x);
            var last = Q4Sums(ref Unsafe.Add(ref block, 80), ref Unsafe.Add(ref x, 128));
            return Combine(lane, group, first, last, scale, other, 0);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vector256<float> Project(Lane lane, int group)
        {
            ref var x = ref Unsafe.Add(ref MemoryMarshal.GetReference(lane.Codes), group * WeightMatrix.Block);
            var first = FourSums(w0, w1, w2, w3, ref x, bias);
            var last = FourSums(w4, w5, w6, w7, ref Unsafe.Add(ref x, 128), bias);
            return Combine(lane, group, first, last, scale, other, bias);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<float> Combine(Lane lane, int group, Vector256<int> first, Vector256<int> last,
            Vector256<float> scale, Vector256<float> other, byte bias)
        {
            var lo = Vector256.Create(first.GetLower(), last.GetLower());
            var hi = Vector256.Create(first.GetUpper(), last.GetUpper());
            var activation = Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(lane.Scales), (nuint)group);
            if (bias != 0)
                return (scale * Avx.ConvertToVector256Single(lo) + other * Avx.ConvertToVector256Single(hi)) * activation;

            var totals = Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(lane.Sums), (nuint)group);
            var product = scale * Avx.ConvertToVector256Single(lo + hi) - other * Avx.ConvertToVector256Single(totals);
            // The scalar kernel uses separate half products when the affine
            // minimum is zero. Preserve that rounding even in mixed blocks.
            var zero = Vector256.Equals(other, Vector256<float>.Zero);
            if (Avx.MoveMask(zero) != 0)
            {
                var split = scale * Avx.ConvertToVector256Single(lo) + scale * Avx.ConvertToVector256Single(hi);
                product = Vector256.ConditionalSelect(zero, split, product);
            }
            return product * activation;
        }
    }
}
