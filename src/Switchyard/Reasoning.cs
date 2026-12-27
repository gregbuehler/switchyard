namespace Switchyard;

// Effort is local policy. The Qwen3 template itself only switches thinking
// on or off. Keep the old boolean as an uncapped control for comparisons.
internal readonly record struct Reasoning(bool? Enabled = null, string? Effort = null)
{
    public bool? Mode => Effort == null ? Enabled : Effort != "none";

    public int? Limit(int total)
    {
        if (Effort == null)
            return null;
        if (Enabled != null)
            throw new ArgumentException("Choose one of effort or the legacy thinking switch.", "reasoning_effort");
        var eighths = Effort switch
        {
            "none" => 0,
            "minimal" => 1,
            "low" => 2,
            "medium" => 4,
            "high" => 6,
            "xhigh" => 7,
            _ => throw new ArgumentException("Use none, minimal, low, medium, high or xhigh.", "reasoning_effort")
        };
        if (eighths == 0)
            return null;
        if (total < 3)
            throw new ArgumentException("Reasoning needs space for two markers and an answer token.", "reasoning_effort");
        return Math.Max(2, (int)((long)total * eighths / 8));
    }
}
