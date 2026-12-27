using System.Numerics;
using System.Runtime.InteropServices;

namespace Switchyard;

// History for one layer. Keep the current token in FP32 through attention.
// Only subsequent tokens see a rounded copy, including after prompt prefill.
internal sealed class KvCache
{
    private readonly float[]? keys, values;
    private readonly Half[]? halfKeys, halfValues;
    private readonly int width;

    public KvCache(int positions, int width, bool half)
    {
        this.width = width;
        var length = checked(positions * width);
        if (half)
        {
            halfKeys = new Half[length];
            halfValues = new Half[length];
        }
        else
        {
            keys = new float[length];
            values = new float[length];
        }
    }

    public static long BytesPerPosition(int width, int layers, bool half) =>
        checked(2L * width * layers * (half ? sizeof(ushort) : sizeof(float)));

    public long StorageBytes => (keys != null
        ? (long)keys.Length * sizeof(float)
        : (long)halfKeys!.Length * sizeof(ushort)) * 2;

    // For FP32 the projections write directly into their final slots.
    // Replay passes must never replace the first pass's history.
    public (Memory<float> Key, Memory<float> Value) Destinations(int position, bool replay, float[] scratch)
    {
        if (replay || keys == null)
            return (scratch.AsMemory(0, width), scratch.AsMemory(width, width));
        return (keys.AsMemory(position * width, width), values.AsMemory(position * width, width));
    }

    public void Commit(int position, ReadOnlySpan<float> key, ReadOnlySpan<float> value)
    {
        if (halfKeys == null)
            return;

        var offset = position * width;
        for (var i = 0; i < width; i++)
        {
            var k = (Half)key[i];
            var v = (Half)value[i];
            if (!Half.IsFinite(k) || !Half.IsFinite(v))
                throw new InvalidDataException("Non-finite FP16 KV entry. Try --kv-cache f32.");
            halfKeys[offset + i] = k;
            halfValues![offset + i] = v;
        }
    }

    public ReadOnlySpan<float> ReadKey(int offset, Span<float> scratch) =>
        keys != null ? keys.AsSpan(offset, scratch.Length) : Expand(halfKeys!, offset, scratch);

    public ReadOnlySpan<float> ReadValue(int offset, Span<float> scratch) =>
        values != null ? values.AsSpan(offset, scratch.Length) : Expand(halfValues!, offset, scratch);

    private static ReadOnlySpan<float> Expand(Half[] data, int offset, Span<float> scratch)
    {
        var source = data.AsSpan(offset, scratch.Length);
        var i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            var bits = MemoryMarshal.Cast<Half, ushort>(source);
            for (; i <= source.Length - Vector<ushort>.Count; i += Vector<ushort>.Count)
            {
                Vector.Widen(new Vector<ushort>(bits[i..]), out var lo, out var hi);
                ExpandFinite(lo).CopyTo(scratch[i..]);
                ExpandFinite(hi).CopyTo(scratch[(i + Vector<float>.Count)..]);
            }
        }
        for (; i < source.Length; i++)
            scratch[i] = (float)source[i];
        return scratch;
    }

    // Commit excludes infinities and NaNs. Rebase normal exponents from 15 to
    // 127. Subnormal significands count units of 2^-24, including signed zero.
    private static Vector<float> ExpandFinite(Vector<uint> bits)
    {
        var magnitude = bits & new Vector<uint>(0x7fff);
        var normal = (magnitude << 13) + new Vector<uint>((127 - 15) << 23);
        var small = Vector.ConvertToSingle(Vector.AsVectorInt32(magnitude)) * (1f / 16777216);
        var result = Vector.ConditionalSelect(Vector.LessThan(magnitude, new Vector<uint>(1024)),
            Vector.AsVectorUInt32(small), normal);
        return Vector.AsVectorSingle(result | ((bits & new Vector<uint>(0x8000)) << 16));
    }
}
