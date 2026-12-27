namespace Switchyard;

internal sealed partial class DenseModel
{
    public long KvBytesPerToken => KvCache.BytesPerPosition(kvWidth, layers.Length, Cpu.HalfCache);

    public PromptCache? CreatePromptCache(int tokens) =>
        tokens == 0 ? null : new PromptCache(this, Math.Min(tokens, ContextLength));

    // One immutable snapshot per host. Never share writable KV, generated
    // tokens, sampler state, stop buffers or decoded text between requests.
    internal sealed class PromptCache
    {
        private sealed record Entry(string? Key, int[] Ids, KvCache[] History, float[]? Final);
        private readonly DenseModel owner;
        private Entry? entry;
        public int Capacity { get; }

        public PromptCache(DenseModel owner, int capacity)
        {
            ArgumentOutOfRangeException.ThrowIfNegativeOrZero(capacity);
            this.owner = owner;
            Capacity = capacity;
        }

        public void Clear() => entry = null;

        internal int Restore(DenseModel model, string? key, IReadOnlyList<int> ids,
            KvCache[] target, Span<float> activation, CancellationToken cancellation)
        {
            if (model != owner)
                throw new ArgumentException("A prompt cache belongs to one loaded model.");
            var current = entry;
            if (current == null || current.Key != key)
                return 0;
            var shared = 0;
            while (shared < ids.Count && shared < current.Ids.Length && current.Ids[shared] == ids[shared])
                shared++;
            // KV alone cannot produce the first sample. A shorter request
            // needs to replay its final token to reconstruct that activation.
            if (shared == ids.Count)
            {
                if (shared == current.Ids.Length && current.Final != null)
                    current.Final.CopyTo(activation);
                else
                    shared--;
            }
            if (shared > 0)
                Copy(current.History, target, shared, cancellation);
            return shared;
        }

        internal void Store(string? key, IReadOnlyList<int> ids, KvCache[] source,
            float[] activation, CancellationToken cancellation)
        {
            var count = Math.Min(ids.Count, Capacity);
            var history = new KvCache[source.Length];
            for (var i = 0; i < history.Length; i++)
            {
                cancellation.ThrowIfCancellationRequested();
                history[i] = new KvCache(count, owner.kvWidth, owner.Cpu.HalfCache, owner.kvHeads);
                source[i].CopyPrefixTo(history[i], count);
            }
            var snapshot = new Entry(key, ids.Take(count).ToArray(), history,
                count == ids.Count ? (float[])activation.Clone() : null);
            cancellation.ThrowIfCancellationRequested();
            entry = snapshot;
        }

        private static void Copy(KvCache[] source, KvCache[] target, int count, CancellationToken cancellation)
        {
            for (var i = 0; i < source.Length; i++)
            {
                cancellation.ThrowIfCancellationRequested();
                source[i].CopyPrefixTo(target[i], count);
            }
        }
    }
}
