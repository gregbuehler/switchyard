using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Switchyard;

// Q4_K and Q5_K use an affine transform per 32 values. Q3_K and Q6_K use two
// independent signed scales per 32 values. Keep these groups aligned with
// the existing Q8 input blocks, so projections share activation quantization.
internal static partial class KQuant
{
    public const int Block = 256;
    private const int Groups = Block / WeightMatrix.Block;

    public static int BlockBytes(uint type) => type switch
    {
        11 => 110,
        12 => 144,
        13 => 176,
        14 => 210,
        _ => throw new NotSupportedException($"Unsupported K-quant encoding {type}.")
    };

    internal static int ScaleOffset(uint type) => type switch { 11 => 108, 14 => 208, _ => 0 };

    private readonly record struct Group(Vector128<sbyte> Lo, Vector128<sbyte> Hi,
        float ScaleLo, float ScaleHi, float Min);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ReadScale(ref byte data) => CpuKernels.HalfValue(Unsafe.ReadUnaligned<ushort>(ref data));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AffineFields(ref byte block, out uint s, out uint highS, out uint m, out uint highM)
    {
        // Four low fields and four split fields per coefficient. Extract
        // four packed bytes at a time before widening on AVX2 or NEON.
        s = Unsafe.ReadUnaligned<uint>(ref Unsafe.Add(ref block, 4));
        m = Unsafe.ReadUnaligned<uint>(ref Unsafe.Add(ref block, 8));
        var packed = Unsafe.ReadUnaligned<uint>(ref Unsafe.Add(ref block, 12));
        highS = (packed & 0x0f0f0f0fu) | ((s & 0xc0c0c0c0u) >> 2);
        highM = ((packed >> 4) & 0x0f0f0f0fu) | ((m & 0xc0c0c0c0u) >> 2);
        s &= 0x3f3f3f3fu;
        m &= 0x3f3f3f3fu;
    }

    // Each instance views one complete, size-checked superblock. Load
    // binary16 scales only once for its eight 32-element groups.
    private readonly ref struct Superblock
    {
        private readonly uint type;
        private readonly ReadOnlySpan<byte> data;
        private readonly float d, dMin;

        public Superblock(uint type, ReadOnlySpan<byte> data)
        {
            this.type = type;
            this.data = data;
            d = CpuKernels.HalfValue(BinaryPrimitives.ReadUInt16LittleEndian(data[ScaleOffset(type)..]));
            dMin = type is 11 or 14 ? 0 : CpuKernels.HalfValue(BinaryPrimitives.ReadUInt16LittleEndian(data[2..]));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private Vector128<byte> Load(int index) =>
            Vector128.LoadUnsafe(ref MemoryMarshal.GetReference(data), (nuint)index);

        private int Scale3(int index)
        {
            var low = data[96 + (index & 7)] >> (4 * (index >> 3));
            var high = data[104 + (index & 3)] >> (2 * (index >> 2));
            return ((low & 15) | ((high & 3) << 4)) - 32;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Group Unpack(int group)
        {
            var mask = Vector128.Create((byte)15);
            if (type == 11)
            {
                // A clear high bit denotes a negative code. Each low byte
                // contributes two bits to four successive groups.
                var start = 32 + (group >> 2) * 32;
                var shift = (group & 3) * 2;
                var low = Vector128.Create((byte)3);
                var sign = Vector128.Create((byte)(1 << group));
                var bias = Vector128.Create((byte)4);
                var a = ((Load(start) >> shift) & low) - (Vector128.Equals(Load(0) & sign, Vector128<byte>.Zero) & bias);
                var b = ((Load(start + 16) >> shift) & low) - (Vector128.Equals(Load(16) & sign, Vector128<byte>.Zero) & bias);
                return new Group(a.AsSByte(), b.AsSByte(), d * Scale3(group * 2), d * Scale3(group * 2 + 1), 0);
            }
            if (type == 14)
            {
                // Each 128-value half has two alternating low-nibble arrays
                // and one array containing four separate two-bit planes.
                var low = (group & 4) * 16 + (group & 1) * 32;
                var high = 128 + (group & 4) * 8;
                var shift = (group & 3) * 2;
                var bias = Vector128.Create((byte)32);
                var a = Load(low);
                var b = Load(low + 16);
                if ((group & 2) != 0)
                {
                    a >>= 4;
                    b >>= 4;
                }
                var upper = Vector128.Create((byte)48);
                a = (a & mask) | (((Load(high) >> shift) << 4) & upper);
                b = (b & mask) | (((Load(high + 16) >> shift) << 4) & upper);
                var i = 192 + 2 * group;
                return new Group((a - bias).AsSByte(), (b - bias).AsSByte(),
                    d * unchecked((sbyte)data[i]), d * unchecked((sbyte)data[i + 1]), 0);
            }

            // Eight pairs of six-bit scales and minima occupy twelve bytes.
            // The high bits of the last four pairs sit above the first four.
            var scales = data[4..16];
            var scaleCode = group < 4 ? scales[group] & 63 :
                (scales[group + 4] & 15) | (scales[group - 4] >> 6) << 4;
            var minCode = group < 4 ? scales[group + 4] & 63 :
                (scales[group + 4] >> 4) | (scales[group] >> 6) << 4;
            var scale = d * scaleCode;
            var min = dMin * minCode;
            var offset = (type == 12 ? 16 : 48) + (group >> 1) * 32;
            var lo = Load(offset);
            var hi = Load(offset + 16);
            if ((group & 1) == 0)
            {
                lo &= mask;
                hi &= mask;
            }
            else
            {
                lo >>= 4;
                hi >>= 4;
            }
            if (type == 13)
            {
                var plane = Vector128.Create((byte)(1 << group));
                var bit = Vector128.Create((byte)16);
                lo |= Vector128.Equals(Load(16) & plane, plane) & bit;
                hi |= Vector128.Equals(Load(32) & plane, plane) & bit;
            }
            return new Group(lo.AsSByte(), hi.AsSByte(), scale, scale, min);
        }
    }

    public static void Expand(uint type, ReadOnlySpan<byte> data, Span<float> output)
    {
        var bytes = BlockBytes(type);
        if (output.Length % Block != 0 || output.Length / Block * bytes != data.Length)
            throw new ArgumentException("Expected complete K-quant blocks.");
        for (int p = 0, j = 0; j < output.Length; p += bytes)
        {
            var block = new Superblock(type, data.Slice(p, bytes));
            for (var group = 0; group < Groups; group++, j += WeightMatrix.Block)
            {
                var w = block.Unpack(group);
                Expand16(w.Lo, w.ScaleLo, w.Min, output.Slice(j, 16));
                Expand16(w.Hi, w.ScaleHi, w.Min, output.Slice(j + 16, 16));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Expand16(Vector128<sbyte> codes, float scale, float min, Span<float> output)
    {
        var (lo, hi) = Vector128.Widen(codes);
        var (a, b) = Vector128.Widen(lo);
        var (c, d) = Vector128.Widen(hi);
        var offset = Vector128.Create(min);
        (Vector128.ConvertToSingle(a) * scale - offset).CopyTo(output);
        (Vector128.ConvertToSingle(b) * scale - offset).CopyTo(output[4..]);
        (Vector128.ConvertToSingle(c) * scale - offset).CopyTo(output[8..]);
        (Vector128.ConvertToSingle(d) * scale - offset).CopyTo(output[12..]);
    }

    // Q4_K and Q5_K subtract a minimum per input group. Its dot product
    // needs only the sum of the 32 codes, shared by every output row.
    internal static void SumCodes(ReadOnlySpan<sbyte> codes, Span<int> sums)
    {
        if (codes.Length % WeightMatrix.Block != 0 || sums.Length != codes.Length / WeightMatrix.Block)
            throw new ArgumentException("Invalid Q8 sum dimensions.");
        ref var x = ref MemoryMarshal.GetReference(codes);
        for (var i = 0; i < sums.Length; i++)
        {
            var offset = (nuint)i * WeightMatrix.Block;
            if (Avx2.IsSupported)
            {
                var pairs = Avx2.MultiplyAddAdjacent(Vector256.Create((byte)1), Vector256.LoadUnsafe(ref x, offset));
                sums[i] = Vector256.Sum(Avx2.MultiplyAddAdjacent(pairs, Vector256.Create((short)1)));
            }
            else if (Dp.IsSupported)
            {
                var ones = Vector128.Create((sbyte)1);
                var lo = Dp.DotProduct(Vector128<int>.Zero, ones, Vector128.LoadUnsafe(ref x, offset));
                sums[i] = Vector128.Sum(Dp.DotProduct(lo, ones, Vector128.LoadUnsafe(ref x, offset + 16)));
            }
            else
            {
                var sum = 0;
                foreach (var code in codes.Slice(i * WeightMatrix.Block, WeightMatrix.Block))
                    sum += code;
                sums[i] = sum;
            }
        }
    }

    public static void Multiply(uint type, CpuKernel kernel, ReadOnlySpan<byte> data, ReadOnlySpan<float> input,
        ReadOnlySpan<sbyte> codes, ReadOnlySpan<float> scales, Span<float> result, ReadOnlySpan<int> sums = default)
    {
        var bytes = BlockBytes(type);
        var stride = input.Length / Block * bytes;
        if (codes.IsEmpty)
        {
            // The FP32 reference shares dot order with --weights f32. Keep a
            // single reusable row per worker, even for large expert matrices.
            var scratch = ArrayPool<float>.Shared.Rent(input.Length);
            try
            {
                var row = scratch.AsSpan(0, input.Length);
                for (var i = 0; i < result.Length; i++)
                {
                    Expand(type, data.Slice(i * stride, stride), row);
                    CpuKernels.Float(kernel, row, input, result.Slice(i, 1));
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(scratch);
            }
            return;
        }

        if (codes.Length != input.Length || codes.Length % Block != 0 || scales.Length != codes.Length / WeightMatrix.Block ||
            !sums.IsEmpty && sums.Length != scales.Length || data.Length != (long)stride * result.Length)
            throw new ArgumentException("Invalid Q8 activation dimensions.");
        if (kernel == CpuKernel.Neon && Dp.IsSupported && AdvSimd.Arm64.IsSupported &&
            !sums.IsEmpty && type is 12 or 14)
        {
            MultiplyNeon(type, data, codes, scales, sums, result);
            return;
        }
        if (kernel == CpuKernel.Avx2 && Avx2.IsSupported && !sums.IsEmpty)
        {
            MultiplyAvx(type, data, new Lane(codes, scales, sums, result));
            return;
        }
        ref var x = ref MemoryMarshal.GetReference(codes);
        for (var row = 0; row < result.Length; row++)
        {
            var sum = 0f;
            var j = 0;
            for (var p = row * stride; j < scales.Length; p += bytes)
            {
                var block = new Superblock(type, data.Slice(p, bytes));
                for (var group = 0; group < Groups; group++, j++)
                {
                    var w = block.Unpack(group);
                    var offset = (nuint)j * WeightMatrix.Block;
                    var activation = new CpuKernels.Activation(Vector128.LoadUnsafe(ref x, offset),
                        Vector128.LoadUnsafe(ref x, offset + 16));
                    sum += kernel == CpuKernel.Scalar || sums.IsEmpty
                        ? ScalarProduct(w, activation, scales[j])
                        : Product(w, activation, scales[j], sums[j]);
                }
            }
            result[row] = sum;
        }
    }

    public static void MultiplyFour(uint type, ReadOnlySpan<byte> data, ReadOnlySpan<CpuKernels.Quartet> inputs,
        Span<float> a, Span<float> b, Span<float> c, Span<float> d, ReadOnlySpan<Vector128<int>> sums = default)
    {
        var bytes = BlockBytes(type);
        var stride = inputs.Length / Groups * bytes;
        if (Dp.IsSupported && AdvSimd.Arm64.IsSupported && (!sums.IsEmpty || type is 11 or 14))
        {
            MultiplyFourNeon(type, data, inputs, a, b, c, d, sums);
            return;
        }
        for (var row = 0; row < a.Length; row++)
        {
            float sa = 0, sb = 0, sc = 0, sd = 0;
            var j = 0;
            for (var p = row * stride; j < inputs.Length; p += bytes)
            {
                var block = new Superblock(type, data.Slice(p, bytes));
                for (var group = 0; group < Groups; group++, j++)
                {
                    var w = block.Unpack(group);
                    ref readonly var x = ref inputs[j];
                    var totals = sums.IsEmpty ? Vector128<int>.Zero : sums[j];
                    if (sums.IsEmpty && type is 12 or 13)
                    {
                        sa += ScalarProduct(w, x.A, x.Scales[0]);
                        sb += ScalarProduct(w, x.B, x.Scales[1]);
                        sc += ScalarProduct(w, x.C, x.Scales[2]);
                        sd += ScalarProduct(w, x.D, x.Scales[3]);
                    }
                    else
                    {
                        sa += Product(w, x.A, x.Scales[0], totals[0]);
                        sb += Product(w, x.B, x.Scales[1], totals[1]);
                        sc += Product(w, x.C, x.Scales[2], totals[2]);
                        sd += Product(w, x.D, x.Scales[3], totals[3]);
                    }
                }
            }
            a[row] = sa;
            b[row] = sb;
            c[row] = sc;
            d[row] = sd;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Product(Group w, CpuKernels.Activation x, float scale, int total)
    {
        // The two halves of an affine group share a scale. Accumulate
        // both dot products as int32 before reducing to scalar FP32.
        if (Dp.IsSupported)
        {
            var lo = Dp.DotProduct(Vector128<int>.Zero, w.Lo, x.Lo);
            if (w.Min == 0)
            {
                var hi = Dp.DotProduct(Vector128<int>.Zero, w.Hi, x.Hi);
                return (w.ScaleLo * Vector128.Sum(lo) + w.ScaleHi * Vector128.Sum(hi)) * scale;
            }
            var dot = Dp.DotProduct(lo, w.Hi, x.Hi);
            return (w.ScaleLo * Vector128.Sum(dot) - w.Min * total) * scale;
        }
        return ScalarProduct(w, x, scale);
    }

    private static float ScalarProduct(Group w, CpuKernels.Activation x, float scale)
    {
        int lo = 0, hi = 0, total = 0;
        for (var i = 0; i < 16; i++)
        {
            lo += w.Lo[i] * x.Lo[i];
            hi += w.Hi[i] * x.Hi[i];
            total += x.Lo[i] + x.Hi[i];
        }
        return w.Min == 0
            ? (w.ScaleLo * lo + w.ScaleHi * hi) * scale
            : (w.ScaleLo * (lo + hi) - w.Min * total) * scale;
    }
}
