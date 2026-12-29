using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Switchyard;

// Q2_K and NVFP4 change scales every 16 channels. The other four-bit
// encodings and Switchyard Q8 inputs share one scale per pair of groups.
internal static class BlockQuant
{
    private static readonly Vector128<sbyte> IqLevels = Vector128.Create(
        (sbyte)-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);

    // Twice the E2M1 magnitudes keep both the levels and dot products integral.
    private static readonly Vector128<sbyte> Fp4Levels = Vector128.Create(
        (sbyte)0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);

    private static readonly float[] Fp4Scales = CreateScales();

    private static float[] CreateScales()
    {
        var scales = new float[127];
        for (var bits = 0; bits < scales.Length; bits++)
        {
            var exponent = bits >> 3;
            var mantissa = bits & 7;
            // UE4M3 divided by two to compensate for Fp4Levels.
            scales[bits] = exponent == 0 ? mantissa / 1024f : MathF.ScaleB(8 + mantissa, exponent - 11);
        }
        return scales;
    }

    internal static void ValidateNvfp4(ReadOnlySpan<byte> data)
    {
        // Check packed bytes before a device projection can consume them.
        for (var i = 0; i < data.Length; i += 36)
            for (var j = 0; j < 4; j++)
                if (data[i + j] >= Fp4Scales.Length)
                    throw new InvalidDataException("NVFP4 requires finite unsigned E4M3 scales.");
    }

    private readonly record struct Group(Vector128<sbyte> Codes, float Scale, float Min = 0);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Group Unpack(uint type, ReadOnlySpan<byte> block, int group)
    {
        if (type is 2 or 3 or 20)
        {
            // Low nibbles encode channels 0..15, high nibbles 16..31.
            var packed = Vector128.Create<byte>(block[^16..]);
            var index = (group == 0 ? packed & Vector128.Create((byte)15) : packed >> 4).AsSByte();
            var scale = (float)BinaryPrimitives.ReadHalfLittleEndian(block);
            if (type == 2)
                return new(index - Vector128.Create((sbyte)8), scale);
            if (type == 20)
                return new(Vector128.Shuffle(IqLevels, index), scale);
            // The common expansion subtracts Min. Q4_1 adds its stored minimum.
            return new(index, scale, -(float)BinaryPrimitives.ReadHalfLittleEndian(block[2..]));
        }
        if (type == 10)
        {
            // Four two-bit planes of 32 values in each 128-channel half.
            var start = 16 + (group >> 3) * 32 + (group & 1) * 16;
            var codes = Vector128.Create<byte>(block[start..]) >> (group & 6);
            var scale = (float)BinaryPrimitives.ReadHalfLittleEndian(block[80..]);
            var min = (float)BinaryPrimitives.ReadHalfLittleEndian(block[82..]);
            return new((codes & Vector128.Create((byte)3)).AsSByte(),
                scale * (block[group] & 15), min * (block[group] >> 4));
        }
        if (type == 23)
        {
            var pair = group >> 1;
            var packed = Vector128.Create<byte>(block[(8 + pair * 16)..]);
            var index = (group & 1) == 0 ? packed & Vector128.Create((byte)15) : packed >> 4;
            var low = (block[4 + pair / 2] >> (4 * (pair & 1))) & 15;
            var high = (BinaryPrimitives.ReadUInt16LittleEndian(block[2..]) >> (2 * pair)) & 3;
            var scale = (float)BinaryPrimitives.ReadHalfLittleEndian(block) * (low + 16 * high - 32);
            return new(Vector128.Shuffle(IqLevels, index.AsSByte()), scale);
        }
        if (type == 40)
        {
            var packed = Vector64.Create<byte>(block[(4 + group * 8)..]);
            var index = Vector128.Create(packed & Vector64.Create((byte)15), packed >> 4);
            return new(Vector128.Shuffle(Fp4Levels, index.AsSByte()), Fp4Scales[block[group]]);
        }
        throw new NotSupportedException($"Unsupported GGUF encoding {type}.");
    }

    internal static void Expand(uint type, ReadOnlySpan<byte> data, Span<float> output)
    {
        if (type == 1)
        {
            CpuKernels.ExpandHalf(data, output);
            return;
        }
        if (type == 30)
        {
            for (var i = 0; i < output.Length; i++)
            {
                var upper = BinaryPrimitives.ReadUInt16LittleEndian(data[(i * 2)..]);
                output[i] = BitConverter.Int32BitsToSingle(upper << 16);
            }
            return;
        }
        var (elements, bytes) = WeightMatrix.BlockFormat(type);
        if (type == 40)
            ValidateNvfp4(data);
        for (int offset = 0, i = 0; i < output.Length; offset += bytes)
        {
            var block = data.Slice(offset, bytes);
            for (var group = 0; group < elements / 16; group++, i += 16)
            {
                var w = Unpack(type, block, group);
                KQuant.Expand16(w.Codes, w.Scale, w.Min, output.Slice(i, 16));
            }
        }
    }

    internal static void Multiply(uint type, CpuKernel kernel, ReadOnlySpan<byte> data, ReadOnlySpan<float> input,
        ReadOnlySpan<sbyte> codes, ReadOnlySpan<float> scales, Span<float> result)
    {
        var (elements, bytes) = WeightMatrix.BlockFormat(type);
        var stride = input.Length / elements * bytes;
        if (codes.IsEmpty || type is 1 or 30)
        {
            // Match the expanded FP32 dot order, holding one row per worker.
            // F16 and BF16 have no integral codes. Reconstruct rounded inputs once.
            var scratch = ArrayPool<float>.Shared.Rent(checked(input.Length + codes.Length));
            try
            {
                var row = scratch.AsSpan(0, input.Length);
                if (!codes.IsEmpty)
                {
                    var rounded = scratch.AsSpan(input.Length, codes.Length);
                    for (var i = 0; i < codes.Length; i++)
                        rounded[i] = codes[i] * scales[i / WeightMatrix.Block];
                    input = rounded;
                }
                for (var r = 0; r < result.Length; r++)
                {
                    Expand(type, data.Slice(r * stride, stride), row);
                    CpuKernels.Float(kernel, row, input, result.Slice(r, 1));
                }
            }
            finally { ArrayPool<float>.Shared.Return(scratch); }
            return;
        }

        for (var r = 0; r < result.Length; r++)
        {
            float sum = 0;
            for (int offset = r * stride, i = 0; i < input.Length; offset += bytes)
            {
                var block = data.Slice(offset, bytes);
                for (var group = 0; group < elements / 16; group++, i += 16)
                {
                    var w = Unpack(type, block, group);
                    var x = Vector128.Create<sbyte>(codes[i..]);
                    var partial = w.Scale * Dot(kernel, w.Codes, x);
                    if (w.Min != 0)
                        partial -= w.Min * Dot(kernel, Vector128.Create((sbyte)1), x);
                    sum += partial * scales[i / WeightMatrix.Block];
                }
            }
            result[r] = sum;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Dot(CpuKernel kernel, Vector128<sbyte> a, Vector128<sbyte> b)
    {
        if (kernel == CpuKernel.Neon && Dp.IsSupported)
            return Vector128.Sum(Dp.DotProduct(Vector128<int>.Zero, a, b));
        if (kernel == CpuKernel.Avx2 && Sse2.IsSupported)
        {
            var (lo, hi) = Vector128.Widen(a);
            var (x, y) = Vector128.Widen(b);
            return Vector128.Sum(Sse2.MultiplyAddAdjacent(lo, x) + Sse2.MultiplyAddAdjacent(hi, y));
        }
        var sum = 0;
        for (var i = 0; i < 16; i++)
            sum += a[i] * b[i];
        return sum;
    }
}
