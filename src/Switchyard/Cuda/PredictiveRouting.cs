using System.Numerics;
using Swap = Switchyard.RollingRouting.Swap;

namespace Switchyard;

// One bit per completed decode step, including only the first pass through
// a repeated layer. Predictions never participate in the router's top-k.
internal sealed class PredictiveRouting(int layers, int experts, Action<bool> recordResult) : IPlacementTracker
{
    private readonly uint[] history = new uint[checked(layers * experts)];
    private readonly int[] predicted = new int[layers];
    private readonly Swap[] candidates = new Swap[layers];

    public void Observe(int layer, ReadOnlySpan<ExpertChoice> choices)
    {
        var row = history.AsSpan(layer * experts, experts);
        for (var i = 0; i < row.Length; i++)
            row[i] <<= 1;
        foreach (var choice in choices)
            row[choice.Id] |= 1;
        if (predicted[layer] != 0)
        {
            recordResult((row[predicted[layer] - 1] & 1) != 0);
            predicted[layer] = 0;
        }
    }

    public void Uploaded(Swap move) => predicted[move.Layer] = move.Incoming + 1;

    public ReadOnlySpan<Swap> Advance(Func<int, int, bool> resident, ReadOnlySpan<long> sizes)
    {
        var count = 0;
        for (var layer = 0; layer < layers; layer++)
        {
            if (sizes[layer] > RollingRouting.ByteBudget)
                continue;
            var row = history.AsSpan(layer * experts, experts);
            // Demand on this step and at least two of the preceding three.
            // Keep the strongest forecast, at most one exchange per layer.
            int incoming = -1, high = 3;
            for (var id = 0; id < row.Length; id++)
            {
                var bits = row[id];
                if ((bits & 1) == 0 || BitOperations.PopCount(bits & 15) < 3)
                    continue;
                var hits = BitOperations.PopCount(bits);
                if (hits > high && !resident(layer, id))
                    (incoming, high) = (id, hits);
            }
            if (incoming < 0)
                continue;

            // Protect recently used slots and require four additional hits
            // in the last 32 steps, even when the resident is cold.
            int outgoing = -1, low = high - 3;
            for (var id = 0; id < row.Length; id++)
            {
                var hits = BitOperations.PopCount(row[id]);
                if ((row[id] & 15) == 0 && hits < low && resident(layer, id))
                {
                    (outgoing, low) = (id, hits);
                    if (hits == 0)
                        break;
                }
            }
            if (outgoing >= 0)
                candidates[count++] = new Swap(layer, outgoing, incoming, high - low);
        }

        var moves = candidates.AsSpan(0, count);
        moves.Sort(static (a, b) => a.Gain != b.Gain ? b.Gain.CompareTo(a.Gain) : a.Layer.CompareTo(b.Layer));
        var left = RollingRouting.ByteBudget;
        var selected = 0;
        foreach (var move in moves)
        {
            var bytes = sizes[move.Layer];
            if (bytes > left)
                continue;
            left -= bytes;
            moves[selected++] = move;
            if (selected == RollingRouting.MaxSwaps)
                break;
        }
        return moves[..selected];
    }
}
