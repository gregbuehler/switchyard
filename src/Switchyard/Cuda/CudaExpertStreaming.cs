using static Switchyard.CudaDriver;

namespace Switchyard;

// Temporary expert addresses never change permanent placement or decode.
internal readonly record struct PrefillSlot(ulong Gate, ulong Up, ulong Down)
{
    public bool Active => Gate != 0;
}

internal sealed class PrefillPlan(int experts)
{
    // Amortize a transfer over at least four full four-position CUDA tiles.
    internal const int MinimumUses = 16;
    internal readonly PrefillSlot[] Slots = new PrefillSlot[experts];
    private readonly Candidate[] candidates = new Candidate[experts];
    private int count;
    internal AdaptivePrefill? Adaptive;
    internal bool HasTemporarySlots;

    internal readonly record struct Candidate(int Id, int Uses) : IComparable<Candidate>
    {
        public int CompareTo(Candidate other) =>
            Uses == other.Uses ? Id.CompareTo(other.Id) : other.Uses.CompareTo(Uses);
    }

    internal void Reset()
    {
        if (count != 0 || HasTemporarySlots)
            Array.Clear(Slots);
        count = 0;
        HasTemporarySlots = false;
    }

    internal void Consider(int id, int uses)
    {
        if (uses >= MinimumUses)
            candidates[count++] = new(id, uses);
    }

    // Within a layer every expert is a slice of the same three tensors.
    // Recompute the slot size for each layer to support mixed quantizations.
    internal ReadOnlySpan<Candidate> Select(long capacity, long slotBytes)
    {
        var selected = (int)Math.Min(count, capacity / slotBytes);
        if (selected < count && selected != 0)
            candidates.AsSpan(0, count).Sort();
        return candidates.AsSpan(0, selected);
    }
}

internal sealed partial class TransformerModel
{
    private sealed partial class State
    {
        private void StagePrefillExperts(CudaBackend gpu, Layer layer, ExpertGroups groups,
            PromptBatch? next, CancellationToken cancellation)
        {
            var size = ExpertSize(layer.Experts[0]);
            if (size > gpu.PrefillBytes)
                return;
            var plan = groups.Prefill ??= new PrefillPlan(layer.Experts.Length);
            if (gpu.AdaptivePrefill)
            {
                StageAdaptive(gpu, layer, groups, plan, size, next, cancellation);
                return;
            }
            foreach (var id in groups.Active)
                if (!layer.Experts[id].Resident)
                    plan.Consider(id, groups.For(id).Length);

            var selected = plan.Select(gpu.PrefillBytes, size);
            if (selected.IsEmpty)
                return;
            long used = 0;
            int assignments = 0;
            foreach (var (id, uses) in selected)
            {
                cancellation.ThrowIfCancellationRequested();
                var expert = layer.Experts[id];
                plan.Slots[id] = gpu.StageExpert(expert.Gate, expert.Up, expert.Down, ref used);
                assignments += uses;
            }
            gpu.UploadPrefill(used, selected.Length, assignments);
        }
    }
}

internal sealed unsafe partial class CudaBackend
{
    private ulong prefillArena;
    private nint prefillHost;
    private long stagingBytes;
    private long streamedBytes, streamedExperts, streamedAssignments;
    public long PrefillBytes { get; private set; }
    public long StreamedBytes => Interlocked.Read(ref streamedBytes);
    public long StreamedExperts => Interlocked.Read(ref streamedExperts);
    public long StreamedAssignments => Interlocked.Read(ref streamedAssignments);

    internal static long PrefillReservation(CudaOptions options, ModelConfig config, CpuOptions cpu, long kvBytes)
    {
        var bytes = options.PrefillBytes;
        if (options.KvExperts && (bytes != 0 || kvBytes == 0 || config.ExpertCount == 0 || cpu.BatchSize < PrefillPlan.MinimumUses))
            throw new ArgumentException("CUDA KV expert caching needs a routed model, device KV, batch size >= 16 and no separate prefill slots.");
        if (bytes == 0 && options.AdaptivePrefill)
            throw new ArgumentException("--cuda-prefill-adaptive requires --cuda-prefill-mib.");
        if (bytes == 0)
            return 0;
        if (bytes < 0 || config.ExpertCount == 0 || cpu.BatchSize < PrefillPlan.MinimumUses)
            throw new ArgumentException($"CUDA expert streaming requires a positive budget, a routed model and --batch-size >= {PrefillPlan.MinimumUses}.");
        if (options.WeightLimit is long cap && bytes >= cap - kvBytes)
            throw new ArgumentException("CUDA prefill and KV reservations leave no room for weights.");
        return bytes;
    }

    internal void ReservePrefill(long bytes)
    {
        using var scope = Enter();
        if (bytes <= 0 || bytes >= Budget || WeightBytes != 0 || PrefillBytes != 0)
            throw new ArgumentException("CUDA prefill must fit before permanent weights are placed.");
        Check(cuMemAlloc_v2(out prefillArena, (nuint)bytes));
        Check(cuMemAllocHost_v2(out prefillHost, (nuint)bytes));
        stagingBytes = PrefillBytes = bytes;
        Budget -= bytes;
    }

    internal PrefillSlot StageExpert(WeightMatrix gate, WeightMatrix up, WeightMatrix down, ref long used) =>
        new(StageMatrix(gate, ref used), StageMatrix(up, ref used), StageMatrix(down, ref used));

    private ulong StageMatrix(WeightMatrix matrix, ref long used)
    {
        var size = AlignedBytes(matrix);
        if (matrix.RowGroup != 1 || matrix.Device != null || used < 0 || size > stagingBytes - used)
            throw new InvalidOperationException("Invalid CUDA prefill expert slot.");
        var data = matrix.RawBytes;
        var hostPtr = (byte*)prefillHost + used;
        data.CopyTo(new Span<byte>(hostPtr, data.Length));
        new Span<byte>(hostPtr + data.Length, (int)(size - data.Length)).Clear();
        var address = prefillArena + (ulong)used;
        used += size;
        return address;
    }

    // The compute stream orders this upload before RunTiles. EvaluateExperts
    // holds Enter() through Finish() even on cancellation, so no other request
    // or paired attention can overwrite the pinned range while DMA is active.
    internal void UploadPrefill(long bytes, int experts, int assignments, long offset = 0)
    {
        if (bytes <= 0 || offset < 0 || offset > PrefillBytes - bytes)
            throw new InvalidOperationException("CUDA prefill byte budget exceeded.");
        CopyExperts(prefillArena + (ulong)offset, offset, bytes, experts, assignments);
    }

    private void CopyExperts(ulong destination, long offset, long bytes, int experts, int assignments)
    {
        Check(cuMemcpyHtoDAsync_v2(destination, prefillHost + (nint)offset, (nuint)bytes, stream));
        Interlocked.Add(ref uploads, bytes);
        Interlocked.Add(ref streamedBytes, bytes);
        Interlocked.Add(ref streamedExperts, experts);
        Interlocked.Add(ref streamedAssignments, assignments);
    }
}
