using System.Runtime.InteropServices;

namespace Switchyard;

internal interface IPlacementTracker
{
    void Observe(int layer, ReadOnlySpan<ExpertChoice> choices);
    ReadOnlySpan<RollingRouting.Swap> Advance(Func<int, int, bool> resident, ReadOnlySpan<long> sizes);
}

// Per-session decode observations. Each refresh sees full layers and the same
// number of tokens per layer. Slots are exchanged only within their own layer.
internal sealed class RollingRouting(int layers, int experts, double[]? benefitPerByte = null,
    bool smoothed = false) : IPlacementTracker
{
    public const int Interval = 16;
    public const int MaxSwaps = 8;
    internal const int SmoothedInterval = 8;
    private const int MinGain = 5;
    // Eight fractional bits retain sparse observations through multiple
    // refreshes. Keep ordinary rolling and cost scores in whole hits.
    private readonly int unit = smoothed ? 256 : 1;
    public const long ByteBudget = 24L << 20;

    internal readonly record struct Swap(int Layer, int Outgoing, int Incoming, int Gain);

    private readonly int[] scores = new int[checked(layers * experts)];
    private readonly (int Score, int Id)[] order = new (int, int)[experts];
    private readonly List<Swap> candidates = [];
    private int steps, next;
    private double Benefit(Swap swap) => swap.Gain * (benefitPerByte?[swap.Layer] ?? 1);

    public void Observe(int layer, ReadOnlySpan<ExpertChoice> choices)
    {
        var offset = layer * experts;
        foreach (var choice in choices)
            scores[offset + choice.Id] += unit;
    }

    // Sort from coldest to hottest within each layer. An idle expert
    // cannot displace a resident. Require a margin to avoid churn on ties.
    public ReadOnlySpan<Swap> Advance(Func<int, int, bool> resident, ReadOnlySpan<long> sizes)
    {
        if (++steps == (smoothed ? SmoothedInterval : Interval))
        {
            candidates.Clear();
            steps = next = 0;
            for (var layer = 0; layer < layers; layer++)
            {
                var row = scores.AsSpan(layer * experts, experts);
                for (var i = 0; i < experts; i++)
                {
                    order[i] = (row[i], i);
                    // Floor at each refresh so stale scores reach zero.
                    row[i] = smoothed ? row[i] * 7 >> 3 : row[i] >> 1;
                }
                Array.Sort(order);
                int low = 0, high = experts - 1;
                while (low < high)
                {
                    while (low < high && !resident(layer, order[low].Id)) low++;
                    while (low < high && resident(layer, order[high].Id)) high--;
                    var gain = order[high].Score - order[low].Score;
                    if (gain < MinGain * unit)
                        break;
                    candidates.Add(new Swap(layer, order[low++].Id, order[high--].Id, gain));
                }
            }
            candidates.Sort((a, b) =>
            {
                var score = Benefit(b).CompareTo(Benefit(a));
                if (score != 0) return score;
                var layer = a.Layer.CompareTo(b.Layer);
                return layer != 0 ? layer : a.Incoming.CompareTo(b.Incoming);
            });
        }

        // Spread the most useful replacements over subsequent tokens.
        // Allow one whole expert even when it exceeds the transfer target.
        var first = next;
        var left = ByteBudget;
        while (next < candidates.Count && next - first < MaxSwaps)
        {
            var bytes = sizes[candidates[next].Layer];
            if (next != first && bytes > left)
                break;
            left -= bytes;
            next++;
        }
        return CollectionsMarshal.AsSpan(candidates)[first..next];
    }
}

internal sealed partial class TransformerModel
{
    private long[]? rollingCosts;
    private double[]? rollingBenefit;
    private Func<int, int, bool>? isResident;
    private sealed partial class State
    {
        public IPlacementTracker? Rolling { get; set; }
    }

    private void RefreshExperts(IPlacementTracker routing, CancellationToken cancellation)
    {
        var gpu = Cuda!;
        var moves = routing.Advance(isResident ??= (i, id) => layers[i].Experts[id].Resident, rollingCosts!);
        if (moves.IsEmpty)
            return;
        using var scope = gpu.Enter();
        if (!gpu.BeginExpertTransfers(moves.Length, rollingCosts!))
            return;
        foreach (var move in moves)
        {
            cancellation.ThrowIfCancellationRequested();
            var layer = layers[move.Layer];
            var old = layer.Experts[move.Outgoing];
            var next = layer.Experts[move.Incoming];
            if (!old.Resident || next.Resident)
                continue;
            gpu.Replace([old.Gate, old.Up, old.Down], [next.Gate, next.Up, next.Down]);
            if (routing is PredictiveRouting forecast)
                forecast.Uploaded(move);
        }
    }
}
