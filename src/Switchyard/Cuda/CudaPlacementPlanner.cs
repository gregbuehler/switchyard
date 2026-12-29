namespace Switchyard;

internal enum CudaPlacement { RoundRobin, Contiguous, Frequency, Balanced, Adaptive, Rolling, Prefetch, Cost, Smoothed }

internal static class CudaPlacementPlanner
{
    public static CudaPlacement Parse(string name) => name switch
    {
        "round-robin" => CudaPlacement.RoundRobin,
        "contiguous" => CudaPlacement.Contiguous,
        "frequency" => CudaPlacement.Frequency,
        "balanced" => CudaPlacement.Balanced,
        "adaptive" => CudaPlacement.Adaptive,
        "rolling" => CudaPlacement.Rolling,
        "smoothed" => CudaPlacement.Smoothed,
        "prefetch" => CudaPlacement.Prefetch,
        "cost" => CudaPlacement.Cost,
        _ => throw new ArgumentException("Use --cuda-placement round-robin, contiguous, frequency, balanced, adaptive, rolling, smoothed, prefetch or cost.")
    };

    public static string Name(CudaPlacement policy) => policy == CudaPlacement.RoundRobin
        ? "round-robin" : policy.ToString().ToLowerInvariant();

    // Each candidate represents the entire gate, up and down group. Always
    // return all candidates so the allocator can skip groups that do not fit.
    public static (int LayerIndex, int ExpertId)[] Order(CudaOptions options, int[] layerIds,
        int expertCount, long[]? expertBytes = null)
    {
        if (expertCount == 0)
            return [];
        if (expertBytes != null && (expertBytes.Length != layerIds.Length || expertBytes.Any(n => n <= 0)))
            throw new ArgumentException("Expected one positive expert size per layer.");

        var policy = options.Placement;
        if (policy is CudaPlacement.Rolling or CudaPlacement.Smoothed or CudaPlacement.Prefetch)
            policy = options.Calibration == null ? CudaPlacement.RoundRobin : CudaPlacement.Balanced;
        if (policy == CudaPlacement.Adaptive)
            policy = options.Calibration == null ? CudaPlacement.RoundRobin : CudaPlacement.Frequency;

        var layers = Enumerable.Range(0, layerIds.Length);
        var experts = Enumerable.Range(0, expertCount);
        if (policy == CudaPlacement.Contiguous)
            return layers.SelectMany(i => experts.Select(id => (i, id))).ToArray();
        if (policy == CudaPlacement.RoundRobin)
            return experts.SelectMany(id => layers.Select(i => (i, id))).ToArray();
        if (policy is not (CudaPlacement.Frequency or CudaPlacement.Balanced or CudaPlacement.Cost))
            throw new ArgumentException("Unsupported CUDA placement policy.");

        var trace = options.Calibration ?? throw new ArgumentException("Calibration is required for this placement.");
        trace.CheckLayout(layerIds, expertCount);

        if (policy == CudaPlacement.Cost)
        {
            var savings = options.SavingsUs;
            if (savings == null || savings.Length != layerIds.Length || expertBytes == null ||
                savings.Any(x => x < 0 || !double.IsFinite(x)) || expertBytes.Any(n => n <= 0))
                throw new ArgumentException("Cost placement needs measured times and sizes for each layer.");
            // Seed up to top-k slots per layer for rolling exchanges. Then
            // prefer estimated microseconds saved per resident byte. Balance
            // unobserved / tied experts across layers to avoid dead slots.
            return layers.SelectMany(i => experts.OrderByDescending(id => trace.Counts[i][id])
                    .Select((id, rank) => (Layer: i, Id: id, Rank: rank,
                        Benefit: trace.Counts[i][id] * savings[i] / expertBytes[i])))
                .OrderBy(e => Math.Min(trace.TopK, e.Rank))
                .ThenByDescending(e => e.Benefit).ThenBy(e => e.Rank).ThenBy(e => e.Layer)
                .Select(e => (e.Layer, e.Id)).ToArray();
        }

        // Frequency maximizes observed selections per resident byte greedily.
        // Balanced first takes one hot expert per layer, then a second, etc.
        // Stable ties reduce to round-robin when counts and sizes are uniform.
        IEnumerable<int> Priority(int i) => policy == CudaPlacement.Balanced
            ? experts.OrderByDescending(id => trace.Counts[i][id]) : experts;
        return layers.SelectMany(i => Priority(i)
            .Select((id, rank) => (Layer: i, Id: id, Rank: rank,
                Density: (decimal)trace.Counts[i][id] / (expertBytes?[i] ?? 1L))))
            .OrderBy(e => policy == CudaPlacement.Balanced ? e.Rank : 0)
            .ThenByDescending(e => e.Density)
            .ThenBy(e => e.Id)
            .ThenBy(e => e.Layer)
            .Select(e => (e.Layer, e.Id))
            .ToArray();
    }
}
