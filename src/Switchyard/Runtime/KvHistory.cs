namespace Switchyard;

// A session retains a stable view of the matched pages, independent of LRU
// eviction or compaction. End is exclusive and may cut a page short.
internal readonly record struct KvSlice(KvCache[] Layers, int End);
internal sealed record KvPrefix(object Tag, KvSlice[] Slices, ReadOnlyMemory<float> Final = default)
{
    public int Length => Slices[^1].End;
}

// One layer's logical history. Shared positions are read-only. Writes always
// address the contiguous private suffix, including speculative overwrites.
internal sealed class KvHistory
{
    private readonly KvCache? suffix;
    private readonly KvSlice[] slices;
    private readonly int layer;
    private readonly int shared;

    internal KvHistory(KvCache? suffix, KvPrefix? prefix = null, int layer = 0)
    {
        this.suffix = suffix;
        this.layer = layer;
        slices = prefix?.Slices ?? [];
        shared = prefix?.Length ?? 0;
        if (prefix != null)
            Identity.Mark(prefix.Tag, shared);
    }

    internal long PrivateBytes => suffix?.StorageBytes ?? 0;
    internal Origin Identity { get; } = new();

    internal void CommitHalf(int position, int count, int width, ReadOnlySpan<Half> data)
    {
        if (position < shared || suffix == null)
            throw new ArgumentException("Cannot write outside the private KV suffix.");
        suffix.CommitHalf(position - shared, count, width, data);
    }

    internal void Commit(int position, ReadOnlySpan<float> key, ReadOnlySpan<float> value)
    {
        if (position < shared || suffix == null)
            throw new ArgumentException("Cannot write outside the private KV suffix.");
        suffix.Commit(position - shared, key, value);
    }

    // All consumers visit positions in order. Locate just the first slice,
    // then walk contiguous head-major spans without looking up each token.
    internal Cursor Read(int start, int count)
    {
        int length = shared + (suffix?.Positions ?? 0);
        if ((uint)start > length)
            throw new ArgumentOutOfRangeException(nameof(start));
        if ((uint)count > length - start)
            throw new ArgumentOutOfRangeException(nameof(count));
        return new(this, start, count);
    }

    internal struct Cursor
    {
        private readonly KvHistory history;
        private int index, position, remaining;

        internal Cursor(KvHistory history, int start, int count)
        {
            this.history = history;
            position = start;
            remaining = count;
            var slices = history.slices;
            index = start >= history.shared ? slices.Length : 0;
            if (start == 0)
                return;
            var end = slices.Length;
            while (index < end)
            {
                int mid = index + (end - index) / 2;
                if (slices[mid].End <= start)
                    index = mid + 1;
                else
                    end = mid;
            }
        }

        internal bool Next(out KvCache block, out int start, out int count)
        {
            if (remaining == 0)
            {
                block = null!;
                start = count = 0;
                return false;
            }
            var slices = history.slices;
            if (index < slices.Length)
            {
                var slice = slices[index];
                block = slice.Layers[history.layer];
                start = position - (index == 0 ? 0 : slices[index - 1].End);
                count = Math.Min(remaining, slice.End - position);
                index++;
            }
            else
            {
                block = history.suffix ?? throw new ArgumentOutOfRangeException(nameof(position));
                start = position - history.shared;
                count = remaining;
            }
            position += count;
            remaining -= count;
            return true;
        }
    }

    internal void CopyRangeTo(KvCache target, int start, int count)
    {
        var reader = Read(start, count);
        var offset = 0;
        while (reader.Next(out var block, out var source, out var length))
        {
            block.CopyRangeTo(target, source, offset, length);
            offset += length;
        }
    }

    internal void CopyInterleaved<T>(int start, int count, Span<T> target) where T : unmanaged
    {
        var reader = Read(start, count);
        while (reader.Next(out var block, out var source, out var length))
        {
            var size = length * block.Width * 2;
            block.CopyInterleaved(source, target[..size]);
            target = target[size..];
        }
    }

    // Mirrors keep this small handle, never the session or cached KV arrays.
    // A snapshot tag denotes identical KV bytes, even when two sessions use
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
}
