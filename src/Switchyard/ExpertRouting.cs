namespace Switchyard;

internal readonly record struct ExpertChoice(int Id, float Weight);
internal delegate void RouteObserver(int layer, int position, ReadOnlySpan<ExpertChoice> choices);

internal static class ExpertRouting
{
    public static void Select(ReadOnlySpan<float> scores, Span<ExpertChoice> choices)
    {
        if (choices.IsEmpty || choices.Length > scores.Length)
            throw new ArgumentException("Invalid number of active experts.");

        // Select on the original FP32 logits. Strict comparisons preserve the
        // lower expert ID on ties. The active set is small (eight for Coder).
        for (var id = 0; id < scores.Length; id++)
        {
            var score = scores[id];
            if (!float.IsFinite(score))
                throw new InvalidDataException("Non-finite expert router logit.");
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
}

internal sealed partial class DenseModel
{
    // Diagnostic hook. The session reuses the choice span after this callback.
    internal RouteObserver? OnRoute { get; set; }

    private readonly record struct Assignment(int Token, int Rank);

    private sealed class ExpertGroups(DenseModel model)
    {
        private readonly int[] ends = new int[model.expertCount];
        private readonly Assignment[] assignments = new Assignment[checked(model.Cpu.BatchSize * model.expertsUsed)];
        public CpuMatVec[] Products { get; } = new CpuMatVec[model.Cpu.BatchSize];

        // Counting sort by expert. Routing rank is kept with each token so the
        // final reduction order is independent of grouping and device placement.
        public void Group(ReadOnlySpan<Lane> tokens)
        {
            Array.Clear(ends);
            foreach (var lane in tokens)
                foreach (var choice in lane.Choices)
                    ends[choice.Id]++;
            var offset = 0;
            for (var i = 0; i < ends.Length; i++)
            {
                var count = ends[i];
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
            assignments.AsSpan()[(id == 0 ? 0 : ends[id - 1])..ends[id]];
    }

    private sealed partial class State
    {
        private ExpertGroups? expertGroups;

        public void EvaluateExperts(Layer layer, ReadOnlySpan<Lane> tokens, int start, CancellationToken cancellation)
        {
            for (var t = 0; t < tokens.Length; t++)
            {
                var lane = tokens[t];
                ExpertRouting.Select(lane.RouterScores, lane.Choices);
                owner.OnRoute?.Invoke(layer.Id, start + t, lane.Choices);
            }

            var groups = expertGroups ??= new ExpertGroups(owner);
            groups.Group(tokens);
            if (owner.Cuda is { } gpu)
            {
                using var scope = gpu.Enter();
                try
                {
                    EnqueueExperts(gpu, layer, tokens, groups, cancellation);
                    CpuExperts(layer, tokens, groups, cancellation);
                }
                finally
                {
                    gpu.Finish();
                }
                CollectExperts(gpu, layer, tokens, groups);
            }
            else
                CpuExperts(layer, tokens, groups, cancellation);

            ReduceExperts(tokens);
        }

        private void CpuExperts(Layer layer, ReadOnlySpan<Lane> tokens, ExpertGroups groups, CancellationToken cancellation)
        {
            for (var id = 0; id < layer.Experts.Length; id++)
            {
                var group = groups.For(id);
                if (group.IsEmpty || layer.Experts[id].Gate.Device != null)
                    continue;
                cancellation.ThrowIfCancellationRequested();
                var expert = layer.Experts[id];
                for (var i = 0; i < group.Length; i++)
                {
                    var lane = tokens[group[i].Token];
                    groups.Products[i] = lane.MatVec;
                    lane.MatVec.Prepare(lane.Normalized, new(expert.Gate, lane.Gate), new(expert.Up, lane.Up));
                }
                CpuMatVec.ProjectBatch(groups.Products, group.Length);
                foreach (var assignment in group)
                {
                    var lane = tokens[assignment.Token];
                    Activate(lane);
                    var slice = lane.ExpertOutputs.AsMemory(assignment.Rank * owner.width, owner.width);
                    lane.MatVec.Prepare(lane.Gate, new CpuMatVec.Projection(expert.Down, slice));
                }
                CpuMatVec.ProjectBatch(groups.Products, group.Length);
            }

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
                    for (var i = 0; i < slice.Length; i++)
                        lane.Projected[i] += weight * slice[i];
                }
            }
        }
    }
}
