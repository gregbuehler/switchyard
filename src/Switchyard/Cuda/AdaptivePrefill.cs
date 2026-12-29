using System.Diagnostics;

namespace Switchyard;

// The calibration is immutable for one loaded model. Compute costs are
// microseconds per assignment. Packing and DMA are per complete expert.
internal readonly record struct PrefillCost(double Cpu, double Gpu, double Pack, double Transfer)
{
    public double Estimate(double cpuWork, double gpuWork, int uploads)
    {
        // Packing runs before CPU inference. Submit one asynchronous copy
        // per packed slot, so subsequent packing can overlap earlier copies.
        var tail = uploads == 0 ? 0 : Transfer + (uploads - 1) * Math.Max(0, Transfer - Pack);
        return uploads * Pack + Math.Max(cpuWork * Cpu, gpuWork * Gpu + tail);
    }
}

// A paired batch visits the same layer twice in succession. Only the second
// visit can reuse the first visit's slots. Keep the plan session-local and
// check the device's current owner before trusting a saved address.
internal sealed class AdaptivePrefill(int experts)
{
    internal readonly record struct Candidate(int Id, int Uses, int Slot, double Benefit) : IComparable<Candidate>
    {
        public int CompareTo(Candidate other)
        {
            var order = other.Benefit.CompareTo(Benefit);
            return order != 0 ? order : Id.CompareTo(other.Id);
        }
    }

    private readonly Candidate[] candidates = new Candidate[experts];
    private readonly int[] previous = new int[experts];
    private readonly bool[] occupied = new bool[experts];
    private int count, next;
    private double host, device;
    private PrefillCost cost;
    private bool reuse;
    internal int Eligible => count;

    internal void Begin(PrefillCost calibration, bool paired, double attentionWork)
    {
        cost = calibration;
        reuse = paired;
        count = 0;
        next = 0;
        host = 0;
        device = attentionWork;
        Array.Clear(occupied);
        if (!reuse)
            Array.Clear(previous);
    }

    // CUDA shares one weight read across up to four tokens. Include all
    // partially filled tiles in the estimated GPU time.
    private static int GpuWork(int uses) => (uses + 3) & ~3;

    internal void Consider(int id, int uses, bool resident)
    {
        if (resident)
        {
            device += GpuWork(uses);
            return;
        }
        host += uses;
        var slot = reuse ? previous[id] - 1 : -1;
        if (slot < 0 && uses < PrefillPlan.MinimumUses)
            return;
        var benefit = uses * cost.Cpu - (slot < 0 ? cost.Pack : 0);
        candidates[count++] = new(id, uses, slot, benefit);
    }

    internal ReadOnlySpan<Candidate> Select(int capacity)
    {
        if (count == 0 || host * cost.Cpu <= device * cost.Gpu)
            return [];
        var sorted = candidates.AsSpan(0, count);
        sorted.Sort();
        var cpu = host;
        var gpu = device;
        var best = cost.Estimate(cpu, gpu, 0);
        int uploads = 0, selected = 0;
        for (int i = 0; i < Math.Min(count, capacity); i++)
        {
            var candidate = sorted[i];
            if (candidate.Benefit <= 0)
                break;
            cpu -= candidate.Uses;
            gpu += GpuWork(candidate.Uses);
            if (candidate.Slot < 0)
                uploads++;
            var time = cost.Estimate(cpu, gpu, uploads);
            if (time < best)
            {
                best = time;
                selected = i + 1;
            }
        }

        // Reserve all hits before assigning misses. A hot new expert can
        // outrank a hit but must never overwrite its slot.
        var result = sorted[..selected];
        foreach (var candidate in result)
            if (candidate.Slot >= 0)
                occupied[candidate.Slot] = true;
        return result;
    }

    internal int Allocate(int id)
    {
        while (occupied[next])
            next++;
        previous[id] = next + 1;
        return next++;
    }
}

internal sealed partial class TransformerModel
{
    private Dictionary<(uint, uint, uint), PrefillCost>? prefillCosts;
    internal IReadOnlyDictionary<(uint Gate, uint Up, uint Down), PrefillCost>? PrefillCosts => prefillCosts;

    private static (uint, uint, uint) FormatOf(Layer layer)
    {
        var e = layer.Experts[0];
        return (e.Gate.Type, e.Up.Type, e.Down.Type);
    }

    // Measure representative batches with real layer matrices. Run before
    // publishing the model, without mutating placement or using prompt KV.
    private void CalibratePrefill(CudaBackend gpu)
    {
        using var scope = gpu.Enter();
        var timer = Stopwatch.StartNew();
        prefillCosts = [];
        var probe = new State(this, 1);
        foreach (var format in layers.GroupBy(FormatOf))
        {
            var layer = format.MaxBy(l => l.Experts.Count(e => !e.Resident))!;
            if (layer.Experts.All(e => e.Resident) || ExpertSize(layer.Experts[0]) > gpu.PrefillBytes)
                continue;
            prefillCosts.Add(format.Key, probe.MeasurePrefill(gpu, layer));
        }
        gpu.Calibrated(timer.Elapsed.TotalMilliseconds);
    }

    private sealed partial class State
    {
        internal PrefillCost MeasurePrefill(CudaBackend gpu, Layer layer)
        {
            var count = Math.Min(32, owner.Cpu.BatchSize);
            var sample = new Lane[count];
            var groups = new ExpertGroups(owner);
            var slots = new PrefillPlan(layer.Experts.Length);
            var ids = Enumerable.Range(0, layer.Experts.Length).OrderBy(i => layer.Experts[i].Resident)
                .Take(owner.expertsUsed).ToArray();
            var hostCount = ids.Count(i => !layer.Experts[i].Resident);
            var bytes = ExpertSize(layer.Experts[0]);
            var copies = (int)Math.Min(hostCount, gpu.PrefillBytes / bytes);
            for (var t = 0; t < count; t++)
            {
                var lane = sample[t] = new Lane(owner);
                for (var j = 0; j < lane.Normalized.Length; j++)
                    lane.Normalized[j] = MathF.Sin((j + t) * 0.17f);
                for (var j = 0; j < ids.Length; j++)
                    lane.Choices[j] = new(ids[j], 1f / ids.Length);
            }
            groups.Group(sample);
            var cpu = new double[5];
            var device = new double[5];
            var pack = new double[5];
            var transfer = new double[5];
            // Discard two warm-ups for JIT, worker startup and first touch.
            for (var run = -2; run < cpu.Length; run++)
            {
                groups.Prefill = null;
                var start = Stopwatch.GetTimestamp();
                CpuExperts(layer, sample, groups, default);
                var cpuUs = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
                groups.Prefill = slots;
                long used = 0;
                start = Stopwatch.GetTimestamp();
                for (int i = 0; i < copies; i++)
                {
                    var id = ids[i];
                    var expert = layer.Experts[id];
                    slots.Slots[id] = gpu.StageExpert(expert.Gate, expert.Up, expert.Down, ref used);
                }
                var packUs = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
                start = Stopwatch.GetTimestamp();
                gpu.UploadPrefill(used, copies, count * copies);
                gpu.Finish();
                var dmaUs = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
                start = Stopwatch.GetTimestamp();
                int selected;
                try { selected = EnqueueExperts(gpu, layer, sample, groups, default); }
                finally { gpu.Finish(); }
                if (run < 0)
                    continue;
                device[run] = Stopwatch.GetElapsedTime(start).TotalMicroseconds / selected;
                cpu[run] = cpuUs / (count * hostCount);
                pack[run] = packUs / copies;
                transfer[run] = dmaUs / copies;
            }
            static double Median(double[] values)
            {
                Array.Sort(values);
                return values[values.Length / 2];
            }
            return new(Median(cpu), Median(device), Median(pack), Median(transfer));
        }

        private void StageAdaptive(CudaBackend gpu, Layer layer, ExpertGroups groups, PrefillPlan plan,
            long size, PromptBatch? next, CancellationToken cancellation)
        {
            if (!owner.prefillCosts!.TryGetValue(FormatOf(layer), out var cost))
                return;
            var policy = plan.Adaptive ??= new AdaptivePrefill(layer.Experts.Length);
            var first = next != null && ReferenceEquals(layer, owner.layers[next.Index]);
            var key = layer.Experts[0].Gate;
            var reuse = gpu.TakePairedSlots(policy, key) && !first;

            // In paired prefill the GPU can process the next attention block
            // while the CPU works. Charge its four projection matrices in
            // equivalent expert assignments (three matrices per expert).
            double attention = next == null ? 0 : next.Lanes.Length *
                (2.0 * owner.queryWidth + 2.0 * owner.kvWidth) / (3.0 * owner.hiddenWidth);
            policy.Begin(cost, reuse, attention);
            foreach (var id in groups.Active)
                policy.Consider(id, groups.For(id).Length, layer.Experts[id].Resident);
            var capacity = (int)Math.Min(layer.Experts.Length, gpu.PrefillBytes / size);
            var selected = policy.Select(capacity);
            gpu.SkipPrefill(policy.Eligible - selected.Length);
            plan.HasTemporarySlots = !selected.IsEmpty;
            foreach (var candidate in selected)
            {
                cancellation.ThrowIfCancellationRequested();
                var expert = layer.Experts[candidate.Id];
                if (candidate.Slot >= 0)
                {
                    plan.Slots[candidate.Id] = gpu.ReusePrefill(candidate.Slot * size,
                        expert.Gate, expert.Up, expert.Down, candidate.Uses);
                    continue;
                }
                long offset = policy.Allocate(candidate.Id) * size;
                var end = offset;
                plan.Slots[candidate.Id] = gpu.StageExpert(expert.Gate, expert.Up, expert.Down, ref end);
                // Each slot has a distinct page-locked source. Packing the
                // next expert can now overlap this copy on the same stream.
                gpu.UploadPrefill(end - offset, 1, candidate.Uses, offset);
            }
            if (first && !selected.IsEmpty)
                gpu.SavePairedSlots(policy, key);
        }
    }
}

internal sealed unsafe partial class CudaBackend
{
    internal bool AdaptivePrefill { get; }
    internal double PrefillCalibrationMs { get; private set; }
    private long prefillSkipped, prefillReused, prefillReusedAssignments;
    private AdaptivePrefill? pairedOwner;
    private WeightMatrix? pairedLayer;

    // Calibration runs during LoadCuda before normal inference or monitoring.
    // Exclude its synthetic work just like the initial model upload.
    internal void Calibrated(double ms)
    {
        PrefillCalibrationMs = ms;
        launches = uploads = downloads = deviceAssignments = hostAssignments = 0;
        streamedBytes = streamedExperts = streamedAssignments = 0;
    }

    internal void SavePairedSlots(AdaptivePrefill owner, WeightMatrix key) =>
        (pairedOwner, pairedLayer) = (owner, key);

    internal bool TakePairedSlots(AdaptivePrefill owner, WeightMatrix key)
    {
        var hit = ReferenceEquals(pairedOwner, owner) && ReferenceEquals(pairedLayer, key);
        pairedOwner = null;
        pairedLayer = null;
        return hit;
    }

    internal void SkipPrefill(int count) => Interlocked.Add(ref prefillSkipped, count);

    internal PrefillSlot ReusePrefill(long offset, WeightMatrix gate, WeightMatrix up, WeightMatrix down, int assignments)
    {
        if (offset < 0 || offset > PrefillBytes - AlignedBytes(gate) - AlignedBytes(up) - AlignedBytes(down))
            throw new InvalidOperationException("Invalid paired CUDA prefill slot.");
        var first = prefillArena + (ulong)offset;
        var second = first + (ulong)AlignedBytes(gate);
        Interlocked.Increment(ref prefillReused);
        Interlocked.Add(ref prefillReusedAssignments, assignments);
        return new(first, second, second + (ulong)AlignedBytes(up));
    }
}
