namespace Switchyard;

internal readonly record struct ExpertChoice(int Id, float Weight);
internal delegate void RouteObserver(int layer, int position, ReadOnlySpan<ExpertChoice> choices);

internal static class ExpertRouting
{
    public static void Select(ReadOnlySpan<float> scores, Span<ExpertChoice> choices)
    {
        if (!TryRank(scores, choices))
            throw new InvalidDataException("Non-finite expert router logit.");

        // Softmax over the selected logits is equivalent to renormalizing
        // the selected probabilities from a full softmax.
        var maximum = choices[0].Weight;
        var total = 0f;
        foreach (ref var choice in choices)
        {
            choice = new ExpertChoice(choice.Id, MathF.Exp(choice.Weight - maximum));
            total += choice.Weight;
        }
        foreach (ref var choice in choices)
            choice = new ExpertChoice(choice.Id, choice.Weight / total);
    }

    internal static bool TryRank(ReadOnlySpan<float> scores, Span<ExpertChoice> choices)
    {
        if (choices.IsEmpty || choices.Length > scores.Length)
            throw new ArgumentException("Invalid number of active experts.");

        // Select on the original FP32 logits. Strict comparisons preserve the
        // lower expert ID on ties. The active set is small (eight for Coder).
        for (var id = 0; id < scores.Length; id++)
        {
            var score = scores[id];
            if (!float.IsFinite(score))
                return false;
            var rank = Math.Min(id, choices.Length);
            while (rank > 0 && score > choices[rank - 1].Weight)
            {
                if (rank < choices.Length)
                    choices[rank] = choices[rank - 1];
                rank--;
            }
            if (rank < choices.Length)
                choices[rank] = new ExpertChoice(id, score);
        }
        return true;
    }
}

internal sealed partial class TransformerModel
{
    // Diagnostic hook. The session reuses the choice span after this callback.
    internal RouteObserver? OnRoute { get; set; }

    private readonly record struct Assignment(int Token, int Rank);

    private sealed class ExpertGroups(TransformerModel model)
    {
        private readonly int[] ends = new int[model.expertCount];
        private readonly int[] active = new int[model.expertCount];
        private int used;
        private bool single;
        public ReadOnlySpan<int> Active => active.AsSpan(0, used);
        public PrefillPlan? Prefill;
        public bool OnDevice(Expert expert, int id) => expert.Resident || Prefill?.Slots[id].Active == true;
        private readonly Assignment[] assignments = new Assignment[checked(model.Cpu.BatchSize * model.expertsUsed)];

        // Counting sort by expert. Routing rank is kept with each token so the
        // final reduction order is independent of grouping and device placement.
        public void Group(ReadOnlySpan<Lane> tokens)
        {
            Prefill?.Reset();
            used = 0;
            single = tokens.Length == 1;
            if (single)
            {
                // Top-k contains distinct IDs. Index these assignments by
                // rank instead of clearing and scanning the entire router.
                foreach (var choice in tokens[0].Choices)
                {
                    active[used] = choice.Id;
                    assignments[used] = new Assignment(0, used);
                    ends[choice.Id] = ++used;
                }
                return;
            }
            Array.Clear(ends);
            foreach (var lane in tokens)
                foreach (var choice in lane.Choices)
                    ends[choice.Id]++;
            var offset = 0;
            for (var i = 0; i < ends.Length; i++)
            {
                var count = ends[i];
                if (count != 0) active[used++] = i;
                ends[i] = offset;
                offset += count;
            }
            for (var token = 0; token < tokens.Length; token++)
            {
                var choices = tokens[token].Choices;
                for (var rank = 0; rank < choices.Length; rank++)
                    assignments[ends[choices[rank].Id]++] = new Assignment(token, rank);
            }
        }

        public ReadOnlySpan<Assignment> For(int id) =>
            single ? assignments.AsSpan(ends[id] - 1, 1) : assignments.AsSpan()[(id == 0 ? 0 : ends[id - 1])..ends[id]];
    }

    private sealed partial class State
    {
        private ExpertGroups? expertGroups;
        private ExpertSchedule? schedule;
        private DecodeSubmission? decodeSubmission;

        // One callback per session. The thread holding the CUDA context
        // submits the GPU tiles while workers read disjoint host experts.
        private sealed class DecodeSubmission(State state, CudaBackend gpu, ExpertGroups groups)
        {
            private Layer layer = null!;
            private CancellationToken cancellation;
            private Action? submit;
            private int selected;
            private long submitted;

            public (int Selected, long Submitted) Run(ExpertSchedule schedule, Layer current, CancellationToken token)
            {
                layer = current;
                cancellation = token;
                schedule.Run(layer, [state], groups, token, submit ??= Submit);
                return (selected, submitted);
            }

            private void Submit()
            {
                selected = state.EnqueueExperts(gpu, layer, [state], groups, cancellation);
                submitted = gpu.Submitted();
            }
        }

        public void EvaluateExperts(Layer layer, ReadOnlySpan<Lane> tokens, int start, CancellationToken cancellation,
            PromptBatch? next = null, Span<ExpertChoice> deferred = default, int prefillLayer = -1)
        {
            for (var t = 0; t < tokens.Length; t++)
            {
                var lane = tokens[t];
                ExpertRouting.Select(lane.RouterScores, lane.Choices);
                if (deferred.IsEmpty)
                    owner.OnRoute?.Invoke(layer.Id, start + t, lane.Choices);
                else
                    lane.Choices.CopyTo(deferred[(t * owner.expertsUsed)..]);
                Observations?.Observe(layer.Id, start + t, lane.Choices);
            }

            var groups = expertGroups ??= new ExpertGroups(owner);
            groups.Group(tokens);
            if (owner.Cuda is { } gpu)
            {
                using var scope = gpu.Enter();
                var hasDeviceWork = false;
                var hasHostWork = false;
                foreach (var id in groups.Active)
                {
                    if (layer.Experts[id].Resident)
                        hasDeviceWork = true;
                    else
                        hasHostWork = true;
                    if (hasDeviceWork && hasHostWork)
                        break;
                }
                bool stream = prefillLayer >= 0 && (gpu.PrefillBytes > 0 || gpu.KvExperts) &&
                    tokens.Length >= PrefillPlan.MinimumUses;
                if (!hasDeviceWork && !stream && next == null)
                {
                    gpu.Routed(0, tokens.Length * owner.expertsUsed);
                    CpuExperts(layer, tokens, groups, cancellation);
                    ReduceExperts(tokens);
                    return;
                }
                var begin = gpu.BeginExperts();
                long submitted = 0, wait = 0;
                int selected;
                bool full;
                int attention = -1;
                try
                {
                    if (hasDeviceWork && hasHostWork && gpu.GraphsEnabled && owner.workers.Count > 1 &&
                        tokens.Length == 1 && ReferenceEquals(tokens[0], this) && next == null)
                    {
                        schedule ??= new ExpertSchedule(owner);
                        decodeSubmission ??= new DecodeSubmission(this, gpu, groups);
                        (selected, submitted) = decodeSubmission.Run(schedule, layer, cancellation);
                        full = false;
                    }
                    else
                    {
                        if (stream && gpu.KvExperts)
                            CacheKvExperts(gpu, layer, groups, prefillLayer, start + tokens.Length, cancellation);
                        else if (stream)
                            StagePrefillExperts(gpu, layer, groups, next, cancellation);
                        selected = EnqueueExperts(gpu, layer, tokens, groups, cancellation);
                        submitted = gpu.Submitted();
                        full = selected == tokens.Length * owner.expertsUsed;
                        if (!full)
                        {
                            if (next != null)
                                attention = owner.QueueAttention(owner.layers[next.Index], next.Index, Cache[next.Index],
                                    next.Lanes, next.Start, selected == 0 ? 0 : expertResult + (selected - mixed!.Prefix.Saved) * owner.width);
                            CpuExperts(layer, tokens, groups, cancellation);
                        }
                    }
                }
                finally
                {
                    if (gpu.Profiling)
                        wait = System.Diagnostics.Stopwatch.GetTimestamp();
                    gpu.Finish();
                }
                if (selected > 0)
                    gpu.RecordTimes(begin, submitted, wait, !full);
                if (attention >= 0 && next != null)
                {
                    owner.CollectAttention(next.Index, Cache[next.Index], next.Lanes, next.Start, attention);
                    next.Ready = true;
                }
                if (selected > 0)
                {
                    CollectExperts(gpu, tokens, full);
                    return;
                }
            }
            else
                CpuExperts(layer, tokens, groups, cancellation);

            ReduceExperts(tokens);
        }

        private void CpuExperts(Layer layer, ReadOnlySpan<Lane> tokens, ExpertGroups groups, CancellationToken cancellation)
        {
            schedule ??= new ExpertSchedule(owner);
            schedule.Run(layer, tokens, groups, cancellation);
        }

        private void ReduceExperts(ReadOnlySpan<Lane> tokens)
        {
            foreach (var lane in tokens)
            {
                Array.Clear(lane.Projected);
                for (var rank = 0; rank < lane.Choices.Length; rank++)
                {
                    var weight = lane.Choices[rank].Weight;
                    var slice = lane.ExpertOutputs.AsSpan(rank * owner.width, owner.width);
                    Accumulate(lane.Projected, slice, weight);
                }
            }
        }
    }
}
