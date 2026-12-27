using System.Diagnostics;

namespace Switchyard;

// One profile per timed completion. Attached after the first token so prefill
// and first-token sampling never enter the decode windows.
internal sealed class DecodeProfile
{
    internal readonly record struct Window(int First, int Last, double TotalMs, double ProjectionsMs,
        double AttentionMs, double FeedForwardMs, double OutputMs)
    {
        public int Count => Last - First + 1;
        public double Rate => 1000 * Count / TotalMs;
    }

    private const int WindowSize = 64;
    private readonly List<Window> windows = [];
    private long start, projections, attention, feedForward, output;
    private double elapsed;
    private int steps;

    public IReadOnlyList<Window> Windows => windows;

    public void Start() => start = Stopwatch.GetTimestamp();

    public void Projections() => Record(ref projections);
    public void Attention() => Record(ref attention);
    public void FeedForward() => Record(ref feedForward);
    public void Output() => Record(ref output);

    private void Record(ref long ticks)
    {
        var now = Stopwatch.GetTimestamp();
        ticks += now - start;
        start = now;
    }

    public void Step(double gapMs, bool finished)
    {
        elapsed += gapMs;
        steps++;
        if (steps % WindowSize != 0 && !finished)
            return;

        var offset = windows.Count * WindowSize;
        windows.Add(new Window(offset + 1, steps, elapsed,
            Ms(projections), Ms(attention), Ms(feedForward), Ms(output)));
        projections = attention = feedForward = output = 0;
        elapsed = 0;

        static double Ms(long ticks) => ticks * 1000.0 / Stopwatch.Frequency;
    }

    public void Print(int run)
    {
        foreach (var w in windows)
        {
            Console.WriteLine(FormattableString.Invariant(
                $"Profile {run}     steps {w.First}-{w.Last} · {w.Rate:F2} tok/s · ms/step: proj {w.ProjectionsMs / w.Count:F3} · attention {w.AttentionMs / w.Count:F3} · ffn {w.FeedForwardMs / w.Count:F3} · output {w.OutputMs / w.Count:F3}"));
        }
    }
}
