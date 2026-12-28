using System.Numerics;
using System.Runtime.InteropServices;

namespace Switchyard;

// One plane (keys or values). Each head of each token owns its scales so
// appending, replaying or cropping a prefix never changes earlier entries.
internal sealed class Q8History(int length, int headWidth)
{
    private const int GroupSize = 32;
    private readonly sbyte[] codes = new sbyte[length];
    private readonly float[] scales = new float[length / headWidth * Groups(headWidth)];

    private static int Groups(int width) => 1 + (width - 1) / GroupSize;

    public static long BytesPerHead(int width) => width + (long)Groups(width) * sizeof(float);
    public long StorageBytes => codes.LongLength + scales.LongLength * sizeof(float);

    public void CopyHeadsTo(Q8History target, int source, int destination, int count)
    {
        var groups = Groups(headWidth);
        codes.AsSpan(source, count * headWidth).CopyTo(target.codes.AsSpan(destination));
        scales.AsSpan(source / headWidth * groups, count * groups)
            .CopyTo(target.scales.AsSpan(destination / headWidth * groups));
    }

    public void CommitHead(int offset, ReadOnlySpan<float> input)
    {
        var scaleIndex = offset / headWidth * Groups(headWidth);
        while (!input.IsEmpty)
        {
            var group = input[..Math.Min(input.Length, GroupSize)];
            var peak = 0f;
            foreach (var value in group)
                peak = MathF.Max(peak, MathF.Abs(value));
            if (!float.IsFinite(peak))
                throw new InvalidDataException("Non-finite Q8 KV entry.");

            var dest = codes.AsSpan(offset, group.Length);
            var scale = peak / 127;
            if (peak == 0)
                dest.Clear();
            else
            {
                // Keep both codes and restored values finite at FP32 extremes.
                if (scale == 0)
                    scale = float.Epsilon;
                if (!float.IsFinite(scale * 127))
                    scale = MathF.BitDecrement(scale);
                for (var i = 0; i < group.Length; i++)
                    dest[i] = (sbyte)Math.Clamp(MathF.Round(group[i] / scale), -127f, 127f);
            }
            scales[scaleIndex++] = scale;
            input = input[group.Length..];
            offset += group.Length;
        }
    }

    public ReadOnlySpan<float> Read(int offset, Span<float> scratch)
    {
        var source = codes.AsSpan(offset, scratch.Length);
        if (Vector.IsHardwareAccelerated && Vector<sbyte>.Count <= GroupSize &&
            headWidth % GroupSize == 0 && offset % GroupSize == 0 && scratch.Length % GroupSize == 0)
        {
            // A tile spanning several whole tokens is a single run of groups.
            var src = MemoryMarshal.Cast<sbyte, Vector<sbyte>>(source);
            var dst = MemoryMarshal.Cast<float, Vector<float>>(scratch);
            var start = offset / GroupSize;
            for (var j = 0; j < src.Length; j++)
            {
                var scale = scales[start + j * Vector<sbyte>.Count / GroupSize];
                Vector.Widen(src[j], out var lo, out var hi);
                Vector.Widen(lo, out var a, out var b);
                Vector.Widen(hi, out var c, out var d);
                dst[4 * j] = Vector.ConvertToSingle(a) * scale;
                dst[4 * j + 1] = Vector.ConvertToSingle(b) * scale;
                dst[4 * j + 2] = Vector.ConvertToSingle(c) * scale;
                dst[4 * j + 3] = Vector.ConvertToSingle(d) * scale;
            }
            return scratch;
        }

        // Partial reads and short tails cannot cross into the next head's scale.
        for (var i = 0; i < source.Length;)
        {
            var channel = (offset + i) % headWidth;
            var index = (offset + i) / headWidth * Groups(headWidth) + channel / GroupSize;
            var scale = scales[index];
            var count = Math.Min(headWidth - channel, GroupSize - channel % GroupSize);
            var end = i + Math.Min(source.Length - i, count);
            for (; i < end; i++)
                scratch[i] = source[i] * scale;
        }
        return scratch;
    }
}
