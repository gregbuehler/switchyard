using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Switchyard;

// One head-major storage block. Host attention sees the current token in
// FP32. Only subsequent tokens see a rounded copy.
internal sealed class KvCache
{
    private readonly float[]? keys, values;
    private readonly Half[]? halfKeys, halfValues;
    private readonly Q8History? q8Keys, q8Values;
    private readonly KvPrecision precision;
    private readonly int width, headWidth, headStride;

    public KvCache(int positions, int width, KvPrecision precision, int heads = 1)
    {
        if (positions <= 0 || width <= 0 || heads <= 0 || width % heads != 0)
            throw new ArgumentException("Invalid KV cache dimensions.");
        Positions = positions;
        this.width = width;
        this.precision = precision;
        var length = checked(positions * width);
        headWidth = width / heads;
        headStride = length / heads;
        if (precision == KvPrecision.Q8)
        {
            q8Keys = new Q8History(length, headWidth);
            q8Values = new Q8History(length, headWidth);
        }
        else if (precision == KvPrecision.Float16)
        {
            halfKeys = new Half[length];
            halfValues = new Half[length];
        }
        else if (precision == KvPrecision.Float32)
        {
            keys = new float[length];
            values = new float[length];
        }
        else
            throw new ArgumentOutOfRangeException(nameof(precision));
    }

    public static long BytesPerPosition(int width, int layers, KvPrecision precision, int heads = 1)
    {
        if (width <= 0 || heads <= 0 || width % heads != 0 || layers < 0)
            throw new ArgumentException("Invalid KV cache dimensions.");
        var bytes = precision switch
        {
            KvPrecision.Float32 => (long)width * sizeof(float),
            KvPrecision.Float16 => (long)width * sizeof(ushort),
            KvPrecision.Q8 => heads * Q8History.BytesPerHead(width / heads),
            _ => throw new ArgumentOutOfRangeException(nameof(precision))
        };
        return checked(2L * layers * bytes);
    }

    public long StorageBytes => precision switch
    {
        KvPrecision.Q8 => q8Keys!.StorageBytes + q8Values!.StorageBytes,
        KvPrecision.Float16 => 2 * halfKeys!.LongLength * sizeof(ushort),
        _ => 2 * keys!.LongLength * sizeof(float)
    };

    internal int Positions { get; }
    internal int Width => width;

    // Preserve each stored bit when staging a prefix for device attention.
    internal void CopyInterleaved<T>(int start, Span<T> target) where T : unmanaged
    {
        if (typeof(T) == typeof(float) && keys != null)
            Interleave(start, MemoryMarshal.Cast<T, float>(target), keys, values!);
        else if (typeof(T) == typeof(Half) && halfKeys != null)
            Interleave(start, MemoryMarshal.Cast<T, Half>(target), halfKeys, halfValues!);
        else
            throw new ArgumentException("Incompatible device KV precision.");
    }

    private void Interleave<T>(int start, Span<T> target, T[] keys, T[] values)
    {
        if (start < 0 || target.Length % (2 * width) != 0 ||
            target.Length / (2 * width) > Positions - start)
            throw new ArgumentException("Invalid device KV prefix.");
        for (var i = 0; i < target.Length; i += 2 * width, start++)
            for (var h = 0; h < width / headWidth; h++)
            {
                var offset = HeadOffset(h) + start * headWidth;
                var dest = i + h * headWidth;
                keys.AsSpan(offset, headWidth).CopyTo(target[dest..]);
                values.AsSpan(offset, headWidth).CopyTo(target[(dest + width)..]);
            }
    }

    public int HeadOffset(int head) => head * headStride;

    // Head-major caches may have different position capacities. Copy the
    // stored representation directly, including any per-group scales.
    public void CopyRangeTo(KvCache target, int sourceStart, int targetStart, int count)
    {
        if (target.width != width || target.headWidth != headWidth || target.precision != precision
            || sourceStart < 0 || targetStart < 0 || count < 0
            || count > Positions - sourceStart || count > target.Positions - targetStart)
            throw new ArgumentException("Incompatible KV range.");
        var size = count * headWidth;
        for (var head = 0; head < width / headWidth; head++)
        {
            var src = HeadOffset(head) + sourceStart * headWidth;
            var dst = target.HeadOffset(head) + targetStart * headWidth;
            if (keys != null)
            {
                keys.AsSpan(src, size).CopyTo(target.keys.AsSpan(dst, size));
                values.AsSpan(src, size).CopyTo(target.values.AsSpan(dst, size));
            }
            else if (q8Keys != null)
            {
                q8Keys.CopyHeadsTo(target.q8Keys!, src, dst, count);
                q8Values!.CopyHeadsTo(target.q8Values!, src, dst, count);
            }
            else
            {
                halfKeys.AsSpan(src, size).CopyTo(target.halfKeys.AsSpan(dst, size));
                halfValues.AsSpan(src, size).CopyTo(target.halfValues.AsSpan(dst, size));
            }
        }
    }

    internal void CommitHalf(int position, int count, int kvWidth, ReadOnlySpan<Half> data)
    {
        if (kvWidth != width || position < 0 || count < 0 || position > Positions - count ||
            halfKeys == null || halfValues == null || data.Length != checked(count * width * 2))
            throw new ArgumentException("Invalid FP16 KV batch.");
        // Reject overflow before writing any heads. In binary16 all
        // non-finite values have an all-ones exponent.
        var bits = MemoryMarshal.Cast<Half, ushort>(data);
        var exponent = new Vector<ushort>(0x7c00);
        while (bits.Length >= Vector<ushort>.Count)
        {
            if (Vector.EqualsAny(new Vector<ushort>(bits) & exponent, exponent))
                throw new InvalidDataException("Non-finite FP16 KV entry.");
            bits = bits[Vector<ushort>.Count..];
        }
        foreach (var value in bits)
            if ((value & 0x7c00) == 0x7c00)
                throw new InvalidDataException("Non-finite FP16 KV entry.");
        for (int t = 0; t < count; ++t)
        {
            int dest = (position + t) * headWidth;
            for (int i = 0; i < width; i += headWidth, dest += headStride)
            {
                data.Slice(i, headWidth).CopyTo(halfKeys.AsSpan(dest));
                data.Slice(width + i, headWidth).CopyTo(halfValues.AsSpan(dest));
            }
            data = data[(width * 2)..];
        }
    }

    public void Commit(int position, ReadOnlySpan<float> key, ReadOnlySpan<float> value)
    {
        if ((uint)position >= Positions || key.Length != width || value.Length != width)
            throw new ArgumentException("Invalid KV cache write.");
        var offset = position * headWidth;
        for (var start = 0; start < width; start += headWidth, offset += headStride)
        {
            if (keys != null)
            {
                key.Slice(start, headWidth).CopyTo(keys.AsSpan(offset));
                value.Slice(start, headWidth).CopyTo(values.AsSpan(offset));
                continue;
            }
            if (q8Keys != null)
            {
                q8Keys.CommitHead(offset, key.Slice(start, headWidth));
                q8Values!.CommitHead(offset, value.Slice(start, headWidth));
                continue;
            }
            for (var i = 0; i < headWidth; i++)
            {
                var k = (Half)key[start + i];
                var v = (Half)value[start + i];
                if (!Half.IsFinite(k) || !Half.IsFinite(v))
                    throw new InvalidDataException("Non-finite FP16 KV entry. Try --kv-cache f32.");
                halfKeys![offset + i] = k;
                halfValues![offset + i] = v;
            }
        }
    }

    public ReadOnlySpan<float> ReadKey(int offset, Span<float> scratch) =>
        keys != null ? keys.AsSpan(offset, scratch.Length) :
        q8Keys != null ? q8Keys.Read(offset, scratch) : Expand(halfKeys!, offset, scratch);

    public ReadOnlySpan<float> ReadValue(int offset, Span<float> scratch) =>
        values != null ? values.AsSpan(offset, scratch.Length) :
        q8Values != null ? q8Values.Read(offset, scratch) : Expand(halfValues!, offset, scratch);

    private static ReadOnlySpan<float> Expand(Half[] data, int offset, Span<float> scratch)
    {
        var source = data.AsSpan(offset, scratch.Length);
        var i = 0;
        if (Vector.IsHardwareAccelerated)
        {
            var blocks = MemoryMarshal.Cast<Half, Vector<ushort>>(source);
            var output = MemoryMarshal.Cast<float, Vector<float>>(scratch);
            for (var block = 0; block < blocks.Length; block++)
            {
                Vector.Widen(blocks[block], out var lo, out var hi);
                output[2 * block] = ExpandFinite(lo);
                output[2 * block + 1] = ExpandFinite(hi);
            }
            i = blocks.Length * Vector<ushort>.Count;
        }
        for (; i < source.Length; i++)
            scratch[i] = (float)source[i];
        return scratch;
    }

    // Commit excludes infinities and NaNs. Rebase normal exponents from 15 to
    // 127. Subnormal significands count units of 2^-24, including signed zero.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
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
