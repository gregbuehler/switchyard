namespace Switchyard;

// Only leading ranks can be summed on the device before a CPU contribution
// without reassociating the FP32 reduction. Pick the common prefix length
// that avoids the most full-width vectors in one reduce_ranks launch.
internal readonly record struct RankPrefix(int Tokens, int Ranks)
{
    public int Inputs => Tokens * Ranks;
    public int Saved => Inputs - Tokens;

    public static RankPrefix Choose(ReadOnlySpan<int> histogram, int width)
    {
        RankPrefix best = default;
        var eligible = 0;
        for (var ranks = histogram.Length - 1; ranks >= 2; ranks--)
        {
            eligible += histogram[ranks];
            var candidate = new RankPrefix(eligible, ranks);
            if (candidate.Saved > best.Saved)
                best = candidate;
        }
        // Keep small transfers on the original two-kernel path.
        return (long)best.Saved * width * sizeof(float) >= 64 * 1024 ? best : default;
    }
}
