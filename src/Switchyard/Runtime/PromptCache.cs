namespace Switchyard;

internal sealed record PromptCacheStats(int Capacity, int MaxEntries, int Entries, int Tokens,
    long KvBytes, long Hits, long Misses, long Evictions, long StoredTokens, bool Continuations = false, long ContinuationTokens = 0);

internal sealed partial class TransformerModel
{
    public long KvBytesPerToken => KvCache.BytesPerPosition(kvWidth, layers.Length, Cpu.KvPrecision, kvHeads);

    public static int PromptCacheCapacity(int tokens, int context, int maxEntries = 16)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(tokens);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(context);
        if (maxEntries is < 1 or > 1024)
            throw new ArgumentOutOfRangeException(nameof(maxEntries), "Use 1 to 1024 prompt cache entries.");
        return (int)Math.Min(tokens, (long)context * maxEntries);
    }

    public PromptCache? CreatePromptCache(int tokens, int maxEntries = 16, bool continuations = false) =>
        tokens == 0 ? null : new PromptCache(this, tokens, maxEntries, continuations);

    // Each snapshot owns only its final activation and a list of views onto
    // immutable pages. A branch can end anywhere inside the last shared page.
    internal sealed class PromptCache
    {
        private const int PageSize = 32;
        private sealed record Page(int[] Ids, KvCache[] History);
        private readonly record struct Slice(Page Page, int Length);
        private sealed record Entry(string? Key, Slice[] Slices, int Length, float[]? Final)
        {
            public object Tag { get; } = new();
        }
        private readonly TransformerModel owner;
        private readonly Lock gate = new();
        private List<Entry> entries = []; // Most recently used first.
        private int retained;
        private long hits, misses, evictions, storedTokens, continuationTokens;
        public bool Continuations { get; }
        public int Capacity { get; }
        public int MaxEntries { get; }

        public PromptCache(TransformerModel owner, int capacity, int maxEntries = 16, bool continuations = false)
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
            this.owner = owner;
            Capacity = PromptCacheCapacity(capacity, owner.ContextLength, maxEntries);
            MaxEntries = maxEntries;
            Continuations = continuations;
        }

        public PromptCacheStats Stats
        {
            get
            {
                lock (gate)
                    return new(Capacity, MaxEntries, entries.Count, retained, retained * owner.KvBytesPerToken,
                        hits, misses, evictions, storedTokens, Continuations, continuationTokens);
            }
        }

        public void Clear()
        {
            lock (gate)
            {
                entries.Clear();
                retained = 0;
                hits = misses = evictions = storedTokens = continuationTokens = 0;
            }
        }

        private (Entry? Entry, int Shared) Find(string? key, IReadOnlyList<int> ids, CancellationToken cancellation)
        {
            Entry? best = null;
            var longest = 0;
            foreach (var entry in entries)
            {
                cancellation.ThrowIfCancellationRequested();
                if (entry.Key != key || entry.Length < longest)
                    continue;

                var shared = 0;
                foreach (var slice in entry.Slices)
                {
                    var i = 0;
                    while (i < slice.Length && shared < ids.Count && ids[shared] == slice.Page.Ids[i])
                    {
                        i++;
                        shared++;
                    }
                    if (i < slice.Length || shared == ids.Count)
                        break;
                }
                // Prefer an exact activation over a tie with a longer prompt.
                if (shared == ids.Count && shared == entry.Length && entry.Final != null)
                    return (entry, shared);
                if (shared > longest)
                    (best, longest) = (entry, shared);
            }
            return (best, longest);
        }

        internal int Restore(TransformerModel model, string? key, IReadOnlyList<int> ids,
            KvCache[] target, Span<float> activation, CancellationToken cancellation)
        {
            if (model != owner)
                throw new ArgumentException("A prompt cache belongs to one loaded model.");
            lock (gate)
            {
                var (entry, shared) = Find(key, ids, cancellation);
                if (entry == null)
                    return 0;
                if (shared == ids.Count)
                {
                    if (shared == entry.Length && entry.Final != null)
                        entry.Final.CopyTo(activation);
                    else
                        shared--; // Replay the final token to recover its activation.
                }

                foreach (var layer in target)
                    layer.BeginRestore();
                var offset = 0;
                foreach (var slice in entry.Slices)
                {
                    if (offset == shared)
                        break;
                    cancellation.ThrowIfCancellationRequested();
                    var count = Math.Min(slice.Length, shared - offset);
                    for (var layer = 0; layer < target.Length; layer++)
                        slice.Page.History[layer].CopyRangeTo(target[layer], 0, offset, count);
                    offset += count;
                }
                foreach (var layer in target)
                    layer.Identity.Mark(entry.Tag, shared);
                return shared;
            }
        }

        // Recheck the resident prefixes at publication. Another session can
        // finish between restore and store. No lock spans model evaluation.
        internal void Store(string? key, IReadOnlyList<int> ids, int restored, KvCache[] source,
            float[] activation, CancellationToken cancellation, bool continuation = false)
        {
            lock (gate)
            {
                var (match, shared) = Find(key, ids, cancellation);
                var length = Math.Min(ids.Count, Capacity);
                if (match != null && match.Length == length && shared == length &&
                    (length < ids.Count || match.Final != null))
                {
                    cancellation.ThrowIfCancellationRequested();
                    entries.Remove(match);
                    entries.Insert(0, match);
                }
                else
                {
                    var slices = new List<Slice>();
                    if (match != null)
                    {
                        var remaining = shared;
                        foreach (var slice in match.Slices)
                        {
                            if (remaining == 0)
                                break;
                            var used = Math.Min(slice.Length, remaining);
                            slices.Add(new Slice(slice.Page, used));
                            remaining -= used;
                        }
                    }
                    for (var offset = shared; offset < length;)
                    {
                        var n = Math.Min(PageSize, length - offset);
                        var page = CopyPage(ids, source, offset, n, cancellation);
                        slices.Add(new Slice(page, n));
                        offset += n;
                    }
                    var entry = new Entry(key, slices.ToArray(), length,
                        length == ids.Count ? (float[])activation.Clone() : null);
                    Publish(entry, match, shared, cancellation);
                    // A different session may have published a longer token
                    // match since restore. Only tag bytes we know are identical.
                    foreach (var layer in source)
                        if (shared == 0 || layer.Identity.Covers(match!.Tag, shared))
                            layer.Identity.Mark(entry.Tag, length);
                    storedTokens += length - shared;
                    if (continuation)
                        continuationTokens += length - Math.Max(shared, restored);
                }
                if (continuation)
                    return;
                if (restored > 0)
                    hits++;
                else
                    misses++;
            }
        }

        private Page CopyPage(IReadOnlyList<int> ids, KvCache[] source, int offset, int count,
            CancellationToken cancellation)
        {
            var history = new KvCache[source.Length];
            for (var i = 0; i < history.Length; i++)
            {
                cancellation.ThrowIfCancellationRequested();
                history[i] = new KvCache(count, owner.kvWidth, owner.Cpu.KvPrecision, owner.kvHeads);
                source[i].CopyRangeTo(history[i], offset, 0, count);
            }
            var tokens = new int[count];
            for (var i = 0; i < count; i++)
                tokens[i] = ids[offset + i];
            return new Page(tokens, history);
        }

        private void Publish(Entry next, Entry? match, int shared, CancellationToken cancellation)
        {
            // An exact prefix may acquire its final activation after a longer
            // request filled the cache. Replace that entry without double counting it.
            var replacing = match != null && match.Length == shared && next.Length == shared;
            var candidates = new List<Entry> { next };
            if (match != null && !replacing)
                candidates.Add(match);
            foreach (var old in entries)
                if (old != match)
                    candidates.Add(old);

            // Count each shared position once. Drop the LRU tail as soon as
            // keeping one more prompt would exceed either limit.
            var usage = new Dictionary<Page, int>(ReferenceEqualityComparer.Instance);
            var used = 0;
            var keep = 0;
            foreach (var entry in candidates)
            {
                cancellation.ThrowIfCancellationRequested();
                if (keep == MaxEntries)
                    break;
                var extra = 0;
                foreach (var slice in entry.Slices)
                    extra += Math.Max(0, slice.Length - usage.GetValueOrDefault(slice.Page));
                if (extra > Capacity - used)
                    break;
                foreach (var slice in entry.Slices)
                    usage[slice.Page] = Math.Max(usage.GetValueOrDefault(slice.Page), slice.Length);
                used += extra;
                keep++;
            }
            var dropped = candidates.Count - keep;
            candidates.RemoveRange(keep, dropped);

            // If eviction leaves only a prefix of a page, release the tail.
            // Stage replacements before changing anything reachable from the cache.
            var trim = new Dictionary<Page, Page>(ReferenceEqualityComparer.Instance);
            foreach (var (page, count) in usage)
                if (count < page.Ids.Length)
                    trim.Add(page, CopyPage(page.Ids, page.History, 0, count, cancellation));

            cancellation.ThrowIfCancellationRequested();
            if (trim.Count > 0)
                foreach (var entry in candidates)
                    for (var i = 0; i < entry.Slices.Length; i++)
                    {
                        var slice = entry.Slices[i];
                        if (trim.TryGetValue(slice.Page, out var page))
                            entry.Slices[i] = new Slice(page, slice.Length);
                    }
            entries = candidates;
            retained = used;
            evictions += dropped;
        }
    }
}
