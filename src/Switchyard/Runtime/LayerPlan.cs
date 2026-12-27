namespace Switchyard;

// Layer IDs always refer to the GGUF. Skips compact both weight storage and KV slots.
internal sealed record LayerPlan(int[] Layers, LayerPlan.Loop? Repeat)
{
    public sealed record Loop(int First, int Last, int Passes);
    public int Steps => checked(Layers.Length + (Repeat is { } r ? (r.Last - r.First + 1) * (r.Passes - 1) : 0));

    public static LayerPlan Create(int depth, string? skip = null, string? loop = null, int? iterations = null)
    {
        if (depth <= 0)
            throw new InvalidDataException("The model has no decoder layers.");
        if (loop == null && iterations != null)
            throw new ArgumentException("--iterations requires --loop-layers.");
        if (skip != null && loop != null)
            throw new ArgumentException("Choose one layer experiment at a time.");

        int ParseId(string text) => int.TryParse(text, out var id) && id >= 0 && id < depth
            ? id : throw new ArgumentException($"Layer '{text}' must be between 0 and {depth - 1}.");

        var omitted = new HashSet<int>();
        if (skip != null)
        {
            foreach (var id in skip.Split(',').Select(ParseId))
                if (!omitted.Add(id))
                    throw new ArgumentException($"Layer {id} occurs twice.");
            if (omitted.Count == depth)
                throw new ArgumentException("Keep at least one layer.");
        }

        Loop? repeat = null;
        if (loop != null)
        {
            var range = loop.Split('-');
            if (range.Length != 2 || iterations is < 2)
                throw new ArgumentException("Use an inclusive range such as 1-3 and at least two passes.");
            repeat = new(ParseId(range[0]), ParseId(range[1]), iterations ?? 2);
            if (repeat.Last < repeat.First)
                throw new ArgumentException("The loop range must be in ascending order.");
        }
        return new(Enumerable.Range(0, depth).Where(i => !omitted.Contains(i)).ToArray(), repeat);
    }
}
