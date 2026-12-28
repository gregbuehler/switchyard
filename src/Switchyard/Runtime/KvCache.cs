using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Switchyard;

// History for one layer. Keep the current token in FP32 through attention.
// Only subsequent tokens see a rounded copy, including after prompt prefill.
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

    // [head, position, channel] keeps successive tokens of a head contiguous.
    // Mirrors keep this small handle, never the session or cached KV arrays.
    // A snapshot tag denotes exact copied bytes, even when two sessions use
    // the same token IDs but different prefill or placement histories.
    internal sealed class Origin
    {
        private object? snapshot;
        private int length;

        internal bool Covers(object tag, int count) => tag == snapshot && count <= length;
        internal void Mark(object tag, int count) => (snapshot, length) = (tag, count);

        internal int Reusable(Origin? device, int end, int position)
        {
            if (device == this)
                return end == position ? position : 0;
            if (device == null || snapshot == null || snapshot != device.snapshot)
                return 0;
            return Math.Min(Math.Min(length, device.length), Math.Min(end, position));
        }
    }

    internal Origin Identity { get; private set; } = new();
    internal void BeginRestore() => Identity = new();

    internal void CopyInterleaved(int start, Span<float> target)
    {
        if (keys == null || start < 0 || target.Length % (2 * width) != 0 ||
            target.Length / (2 * width) > headStride / headWidth - start)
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
            || count > headStride / headWidth - sourceStart || count > target.headStride / headWidth - targetStart)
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

    public void Commit(int position, ReadOnlySpan<float> key, ReadOnlySpan<float> value)
    {
        if ((uint)position >= headStride / headWidth || key.Length != width || value.Length != width)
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
