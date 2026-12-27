using System.Diagnostics;
using System.Text;

namespace Switchyard;

internal static class Benchmark
{
    public static void Run(string path, Options options)
    {
        using var file = new Gguf(path);
        var config = new DenseConfig(file);
        var plan = LayerPlan.Create(config.Depth, options.Skip, options.Loop, options.Iterations);
        var variant = options.Skip != null || options.Loop != null ? "experimental" : "original";
        var backend = options.MetalOutput ? "CPU + experimental Metal output" : "CPU";
        var sampling = options.Sampling.Resolve();
        var mode = options.Tasks == null ? sampling.ToString() : "chat";
        Console.WriteLine($"{Path.GetFileName(path)} · {variant} · {backend} · {mode}");
        Console.WriteLine($"Layers        {string.Join(", ", plan.Layers)}");
        if (plan.Repeat is { } loop)
            Console.WriteLine($"Loop          {loop.First}-{loop.Last} · {loop.Passes} damped passes · first-pass KV");
        Console.WriteLine($"Block steps   {plan.Steps} per token");
        Console.WriteLine($"CPU           {options.Cpu}");
        var bytes = config.WeightBytes(file, plan, options.Cpu);
        var cache = KvCache.BytesPerPosition(config.KvWidth, plan.Layers.Length, options.Cpu.HalfCache);
        Console.WriteLine($"Estimated     {bytes / 1048576.0:F2} MiB weights · {cache} KV bytes per position");
        if (options.Command == "plan")
            return;

        if (options.Tasks != null)
            QwenTurn.RequireTemplate(file);
        var prompt = options.Prompt ?? "Once upon a time";
        var clock = Stopwatch.StartNew();
        using var model = new DenseModel(file, plan, options.Cpu, options.MetalOutput);
        var loadMs = clock.Elapsed.TotalMilliseconds;
        Console.WriteLine($"Load          {loadMs:F1} ms after reading metadata");
        if (model.Metal is { } gpu)
            Console.WriteLine($"Metal         {gpu.Device} · vocabulary projection only · {gpu.WeightBytes / 1048576.0:F2} MiB extra weights");
        if (options.DraftModel != null)
        {
            DraftBenchmark.Run(file, model, prompt, options);
            return;
        }
        if (options.Tasks != null)
        {
            AnswerBenchmark.Run(model, Path.GetFileName(path), options, loadMs);
            return;
        }

        var runs = options.Runs;
        var times = new double[runs];
        var firstTimes = new double[runs];
        var speeds = new double[runs];
        var gaps = new List<double>();
        var sample = new StringBuilder();
        for (var i = -1; i < times.Length; i++)
        {
            var profile = options.Profile && i >= 0 ? new DecodeProfile() : null;
            clock.Restart();
            var session = model.CreateSession(prompt, options.Limit, sampling: sampling);
            session.Prefill(default);
            var first = session.Decode(default);
            var firstTime = clock.Elapsed;
            session.Profile = profile;
            var previous = firstTime;
            if (i == -1)
                sample.Append(first.Text);
            while (session.FinishReason == null)
            {
                var token = session.Decode(default);
                var now = clock.Elapsed;
                if (i >= 0)
                {
                    var gap = (now - previous).TotalMilliseconds;
                    gaps.Add(gap);
                    profile?.Step(gap, session.FinishReason != null);
                }
                previous = now;
                if (i == -1)
                    sample.Append(token.Text);
            }
            var total = previous;
            if (i == -1)
            {
                Console.WriteLine($"Warm-up       {session.PromptTokens} prompt · {session.CompletionTokens} generated · {session.FinishReason}");
                Console.WriteLine($"Completion    {sample}");
                continue;
            }

            times[i] = total.TotalMilliseconds;
            firstTimes[i] = firstTime.TotalMilliseconds;
            var interval = (total - firstTime).TotalSeconds;
            speeds[i] = interval > 0 ? (session.CompletionTokens - 1) / interval : double.NaN;
            Console.WriteLine($"Run {i + 1}         {Format(firstTimes[i], speeds[i], times[i])}");
            profile?.Print(i + 1);
        }
        Array.Sort(times);
        Array.Sort(firstTimes);
        Array.Sort(speeds);
        static double Median(double[] sorted) => (sorted[(sorted.Length - 1) / 2] + sorted[sorted.Length / 2]) / 2;
        Console.WriteLine($"Median        {Format(Median(firstTimes), Median(speeds), Median(times))}");
        if (gaps.Count > 0)
        {
            gaps.Sort();
            Console.WriteLine($"p95 gap       {gaps[(int)Math.Ceiling(0.95 * gaps.Count) - 1]:F1} ms");
        }
    }

    private static string Format(double first, double speed, double total)
    {
        var rate = double.IsNaN(speed) ? "—" : $"{speed:F2} tok/s";
        return $"{first:F1} ms first · {rate} decode · {total:F1} ms total";
    }
}
