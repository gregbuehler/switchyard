using System.Diagnostics;

namespace Switchyard;

// One profile per timed completion. Attached after the first token so prefill
// and first-token sampling never enter the decode windows.
internal sealed class DecodeProfile
{
    internal readonly record struct DeviceTotals(long DeviceSelections, long CpuSelections, long Kernels, long UploadBytes,
        long Replacements, double SubmitMs, double WaitMs, long ProjectionCalls,
        double ProjectionSubmitMs, double ProjectionWaitMs, double QkvWaitMs)
    {
        public double Coverage => DeviceSelections + CpuSelections == 0 ? 0 :
            100.0 * DeviceSelections / (DeviceSelections + CpuSelections);

        public static DeviceTotals operator -(DeviceTotals end, DeviceTotals start) =>
            new(end.DeviceSelections - start.DeviceSelections, end.CpuSelections - start.CpuSelections,
                end.Kernels - start.Kernels, end.UploadBytes - start.UploadBytes,
                end.Replacements - start.Replacements, end.SubmitMs - start.SubmitMs, end.WaitMs - start.WaitMs,
                end.ProjectionCalls - start.ProjectionCalls, end.ProjectionSubmitMs - start.ProjectionSubmitMs,
                end.ProjectionWaitMs - start.ProjectionWaitMs, end.QkvWaitMs - start.QkvWaitMs);
    }

    internal readonly record struct Window(int First, int Last, double TotalMs, double ProjectionsMs,
        double AttentionMs, double FeedForwardMs, double OutputMs, double P95Ms, double MaxMs, double PlacementMs, DeviceTotals Device)
    {
        public int Count => Last - First + 1;
        public double Rate => 1000 * Count / TotalMs;
    }

    private const int WindowSize = 64;
    private readonly List<Window> windows = [];
    private long start, projections, attention, feedForward, output;
    private int steps;
    private double elapsed;
    private long placement;
    private readonly double[] gaps = new double[WindowSize];
    private DeviceTotals previous;
    private Func<DeviceTotals>? snapshot;

    // Bind after the first sample. Read cumulative device counters once
    // per window, excluding previous runs, prefill and the first sample.
    public void TrackDevice(Func<DeviceTotals> read)
    {
        snapshot = read;
        previous = read();
    }

    public IReadOnlyList<Window> Windows => windows;

    public void Start() => start = Stopwatch.GetTimestamp();

    public void Projections() => Record(ref projections);
    public void Attention() => Record(ref attention);
    public void FeedForward() => Record(ref feedForward);
    public void Output() => Record(ref output);
    public void Placement() => Record(ref placement);

    private void Record(ref long ticks)
    {
        var now = Stopwatch.GetTimestamp();
        ticks += now - start;
        start = now;
    }

    public void Step(double gapMs, bool finished)
    {
        gaps[steps % WindowSize] = gapMs;
        elapsed += gapMs;
        steps++;
        if (steps % WindowSize != 0 && !finished)
            return;

        var offset = windows.Count * WindowSize;
        var size = steps - offset;
        var windowGaps = gaps.AsSpan(0, size);
        windowGaps.Sort();
        var current = snapshot?.Invoke() ?? default;
        windows.Add(new Window(offset + 1, steps, elapsed,
            Ms(projections), Ms(attention), Ms(feedForward), Ms(output),
            windowGaps[(int)Math.Ceiling(size * 0.95) - 1], windowGaps[^1], Ms(placement), current - previous));
        previous = current;
        projections = attention = feedForward = output = placement = 0;
        elapsed = 0;

        static double Ms(long ticks) => ticks * 1000.0 / Stopwatch.Frequency;
    }

    public void Print(int run)
    {
        foreach (var w in windows)
        {
            Console.WriteLine(FormattableString.Invariant(
                $"Profile {run}     steps {w.First}-{w.Last} · {w.Rate:F2} tok/s · ms/step: proj {w.ProjectionsMs / w.Count:F3} · attention {w.AttentionMs / w.Count:F3} · ffn {w.FeedForwardMs / w.Count:F3} · output {w.OutputMs / w.Count:F3} · p95 {w.P95Ms:F1} · max {w.MaxMs:F1}"));
            var d = w.Device;
            if (d.ProjectionCalls > 0)
                Console.WriteLine(FormattableString.Invariant(
                    $"Projection {run}  steps {w.First}-{w.Last} · {d.ProjectionCalls / (double)w.Count:F1} syncs/step · {d.ProjectionSubmitMs / w.Count:F2} ms submit/step · {d.ProjectionWaitMs / w.Count:F2} ms wait/step including {d.QkvWaitMs / w.Count:F2} ms QKV"));
            if (d.DeviceSelections + d.CpuSelections > 0)
                Console.WriteLine(FormattableString.Invariant(
                    $"Window {run}      steps {w.First}-{w.Last} · {d.Coverage:F1}% experts on GPU · {d.Kernels / (double)w.Count:F1} kernels/step · {d.SubmitMs / w.Count:F2} ms submit/step · {d.WaitMs / w.Count:F2} ms wait/step · {d.UploadBytes / 1048576.0:F1} MiB sent · {d.Replacements} swaps · {w.PlacementMs / w.Count:F2} ms placement/step"));
        }
    }
}
