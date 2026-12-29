using static Switchyard.CudaDriver;

namespace Switchyard;

// Allocate whole slots backwards from the end of one layer's device history.
// Slot zero survives the longest. KV always wins, including on a prefix restore.
internal sealed class KvExpertCache(int experts, long slotBytes, long layerBytes, int tokens)
{
    private readonly PrefillSlot[] slots = new PrefillSlot[experts];
    private readonly int[] ids = new int[experts];
    public int Count { get; private set; }
    public int Free => limit - Count;
    private int limit;
    public long SlotBytes => slotBytes;
    public PrefillSlot this[int id] => slots[id];

    public long Trim(int end)
    {
        if ((uint)end > tokens)
            throw new ArgumentOutOfRangeException(nameof(end));
        var freeBytes = (tokens - end) * (layerBytes / tokens);
        limit = (int)Math.Min(experts, freeBytes / slotBytes);
        var old = Count;
        while (Count > limit)
            slots[ids[--Count]] = default;
        return (old - Count) * slotBytes;
    }

    public void Add(int id, PrefillSlot slot)
    {
        if (Free <= 0 || !slot.Active || slots[id].Active)
            throw new InvalidOperationException("Invalid KV expert cache insertion.");
        ids[Count++] = id;
        slots[id] = slot;
    }
}

internal sealed partial class TransformerModel
{
    private sealed partial class State
    {
        private static void CacheKvExperts(CudaBackend gpu, Layer layer, ExpertGroups groups, int index,
            int end, CancellationToken cancellation)
        {
            if (end > gpu.KvTokens)
                return;

            var cache = gpu.KvCacheFor(index, end);
            var plan = groups.Prefill ??= new PrefillPlan(layer.Experts.Length);
            foreach (var id in groups.Active)
            {
                if (layer.Experts[id].Resident)
                    continue;
                var uses = groups.For(id).Length;
                if (cache[id].Active)
                {
                    plan.Slots[id] = cache[id];
                    plan.HasTemporarySlots = true;
                    gpu.RecordKvHit(uses);
                }
                else
                    plan.Consider(id, uses);
            }

            // Admit only the busiest misses. Do not upload weights on every
            // change of route, or spend PCIe bandwidth replacing live hits.
            var selected = plan.Select(Math.Min(gpu.StagingBytes, cache.Free * cache.SlotBytes), cache.SlotBytes);
            long offset = 0;
            foreach (var (id, uses) in selected)
            {
                cancellation.ThrowIfCancellationRequested();
                var e = layer.Experts[id];
                plan.Slots[id] = gpu.CacheExpert(index, id, uses, e.Gate, e.Up, e.Down, ref offset);
            }
        }
    }
}

internal sealed unsafe partial class CudaBackend
{
    private KvExpertCache[]? kvCaches;
    private long kvExpertBytes;
    internal bool KvExperts => kvCaches != null;
    internal long StagingBytes => stagingBytes;

    internal void ReserveKvExperts(long[] sizes, int experts)
    {
        var bytes = KvBytes / mirrors.Length;
        if (sizes.Min() > bytes)
            throw new ArgumentException("CUDA KV must fit at least one expert within a layer.");
        kvCaches = sizes.Select(size => new KvExpertCache(experts, size, bytes, KvTokens)).ToArray();
        // Only the host upload buffer is new. Limit packing work ahead of
        // the CPU workers and share this buffer across all layers.
        stagingBytes = Math.Min(bytes, Math.Min(4, experts) * sizes.Max());
        using var scope = Enter();
        Check(cuMemAllocHost_v2(out prefillHost, (nuint)stagingBytes));
    }

    internal void ReclaimKv(int index, int end)
    {
        if (kvCaches != null)
        {
            var released = kvCaches[index].Trim(end);
            if (released != 0)
                Interlocked.Add(ref kvExpertBytes, -released);
        }
    }

    internal KvExpertCache KvCacheFor(int index, int end)
    {
        // A different session may have committed a longer prefix between
        // attention and routing. Never borrow any part of that mirror.
        ReclaimKv(index, Math.Max(end, mirrors[index].End));
        return kvCaches![index];
    }

    internal void RecordKvHit(int uses)
    {
        Interlocked.Increment(ref prefillReused);
        Interlocked.Add(ref prefillReusedAssignments, uses);
    }

    internal PrefillSlot CacheExpert(int index, int id, int uses, WeightMatrix gate, WeightMatrix up,
        WeightMatrix down, ref long offset)
    {
        var cache = kvCaches![index];
        var start = offset;
        var packed = StageExpert(gate, up, down, ref offset);
        var bytes = offset - start;
        if (bytes != cache.SlotBytes || cache.Free <= 0 || cache[id].Active)
            throw new InvalidOperationException("Invalid KV expert slot.");
        var address = History(index + 1) - (ulong)((cache.Count + 1) * bytes);
        CopyExperts(address, start, bytes, 1, uses);
        var slot = new PrefillSlot(address, address + (packed.Up - packed.Gate), address + (packed.Down - packed.Gate));
        cache.Add(id, slot);
        Interlocked.Add(ref kvExpertBytes, bytes);
        return slot;
    }
}
