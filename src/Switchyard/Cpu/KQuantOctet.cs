using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Switchyard;

internal sealed partial class CpuMatVec
{
    private KQuant.Octet[] octets = [];

    // Transpose once per batch, outside the shared gate/up row loops. Each
    // 32-bit lane holds four consecutive Q8 activations for one position.
    private void PackOctets(CpuMatVec[] inputs, int length)
    {
        var blocks = input.Length / WeightMatrix.Block;
        var required = length / 8 * blocks;
        if (octets.Length < required)
            octets = new KQuant.Octet[required];
        for (var t = 0; t + 8 <= length; t += 8)
            for (var j = 0; j < blocks; j++)
            {
                ref var group = ref octets[t / 8 * blocks + j];
                Span<Vector256<sbyte>> codes = group.Codes;
                var words = MemoryMarshal.Cast<Vector256<sbyte>, int>(codes);
                for (var k = 0; k < 8; k++)
                {
                    var lane = inputs[t + k];
                    var src = MemoryMarshal.Cast<sbyte, int>(lane.codes.AsSpan(j * WeightMatrix.Block, WeightMatrix.Block));
                    for (var w = 0; w < 8; w++)
                        words[w * 8 + k] = src[w];
                    group.Scale = group.Scale.WithElement(k, lane.scales[j]);
                    group.Total = group.Total.WithElement(k, lane.sums[j]);
                }
            }
    }

    private void ProjectOctets(ReadOnlySpan<byte> data, int i, int start, int stop, int length, ref int t)
    {
        // At most 32 KiB / 144 bytes per row, or 227 vectors.
        Span<Vector256<float>> rows = stackalloc Vector256<float>[stop - start];
        var blocks = length / WeightMatrix.Block;
        for (; t + 8 <= batchCount; t += 8)
        {
            KQuant.MultiplyEightQ4(data, octets.AsSpan(t / 8 * blocks, blocks), rows);
            for (var k = 0; k < 8; k++)
            {
                var dst = batch![t + k].group[i].Output.Span[start..stop];
                for (var r = 0; r < rows.Length; r++)
                    dst[r] = rows[r][k];
            }
        }
    }
}

internal static partial class KQuant
{
    [InlineArray(8)]
    internal struct Words
    {
        private Vector256<sbyte> first;
    }

    internal struct Octet
    {
        internal Words Codes;
        internal Vector256<float> Scale, Total;
    }

    // A Q4_K block stores two groups per 32 bytes. Broadcast four weights
    // to all eight positions, selecting the low or high nibbles at the call site.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> Pairs(ref byte weights, int offset, Vector256<sbyte> x, int shift)
    {
        uint w = (Unsafe.ReadUnaligned<uint>(ref Unsafe.Add(ref weights, offset)) >> shift) & 0x0f0f0f0fu;
        return Avx2.MultiplyAddAdjacent(Vector256.Create(w).AsByte(), x);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> DotEight(ref byte weights, ref Octet x, int shift, float scale, float min)
    {
        ref var codes = ref x.Codes;
        var lo = (Pairs(ref weights, 0, codes[0], shift) + Pairs(ref weights, 4, codes[1], shift)) +
            (Pairs(ref weights, 8, codes[2], shift) + Pairs(ref weights, 12, codes[3], shift));
        var hi = (Pairs(ref weights, 16, codes[4], shift) + Pairs(ref weights, 20, codes[5], shift)) +
            (Pairs(ref weights, 24, codes[6], shift) + Pairs(ref weights, 28, codes[7], shift));
        // Each short holds at most 16 products, bounded by 16*15*128.
        // Widen before adding adjacent shorts. Zero minima require the
        // two separately rounded half-products of the scalar evaluator.
        var ones = Vector256.Create((short)1);
        var product = min == 0
            ? Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(lo, ones)) * scale +
                Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(hi, ones)) * scale
            : Avx.ConvertToVector256Single(Avx2.MultiplyAddAdjacent(lo + hi, ones)) * scale - min * x.Total;
        return product * x.Scale;
    }

    internal static void MultiplyEightQ4(ReadOnlySpan<byte> data, Span<Octet> groups, Span<Vector256<float>> output)
    {
        if (!Avx2.IsSupported || groups.Length % Groups != 0 ||
            data.Length != (long)output.Length * (groups.Length / Groups) * BlockBytes(12))
            throw new ArgumentException("Invalid batched Q4_K matrix.");

        ref var bytes = ref MemoryMarshal.GetReference(data);
        for (int row = 0, p = 0; row < output.Length; row++)
        {
            var sum = Vector256<float>.Zero;
            for (int j = 0; j < groups.Length; j += Groups, p += BlockBytes(12))
            {
                ref var block = ref Unsafe.Add(ref bytes, p);
                AffineFields(ref block, out var s, out var highS, out var m, out var highM);
                var scale = ReadScale(ref block);
                var min = ReadScale(ref Unsafe.Add(ref block, 2));
                ulong scales = s | ((ulong)highS << 32), minima = m | ((ulong)highM << 32);
                for (int k = 0; k < Groups; k += 2)
                {
                    ref var raw = ref Unsafe.Add(ref block, 16 + k * 16);
                    sum += DotEight(ref raw, ref groups[j + k], 0, scale * (byte)scales, min * (byte)minima);
                    sum += DotEight(ref raw, ref groups[j + k + 1], 4, scale * (byte)(scales >> 8), min * (byte)(minima >> 8));
                    scales >>= 16;
                    minima >>= 16;
                }
            }
            output[row] = sum;
        }
    }
}
