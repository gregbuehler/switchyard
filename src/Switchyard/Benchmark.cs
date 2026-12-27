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
        Console.WriteLine($"{Path.GetFileName(path)} · {variant} · CPU · greedy");
        Console.WriteLine($"Layers        {string.Join(", ", plan.Layers)}");
        if (plan.Repeat is { } loop)
            Console.WriteLine($"Loop          {loop.First}-{loop.Last} · {loop.Passes} damped passes · first-pass KV");
        Console.WriteLine($"Block steps   {plan.Steps} per token");
        DescribeMemory(file, config, plan);
        if (options.Command == "plan")
            return;

        var prompt = options.Prompt ?? "Once upon a time";
        var clock = Stopwatch.StartNew();
        var model = new DenseModel(file, plan);
        Console.WriteLine($"Load          {clock.Elapsed.TotalMilliseconds:F1} ms after reading metadata");

        const int runs = 5;
        var times = new double[runs];
        var firstTimes = new double[runs];
        var speeds = new double[runs];
        var gaps = new List<double>();
        var sample = new StringBuilder();
        for (var i = -1; i < times.Length; i++)
        {
            clock.Restart();
            var session = model.CreateSession(prompt, options.Limit);
            session.Prefill(default);
            var first = session.Decode(default);
            var firstTime = clock.Elapsed;
            var previous = firstTime;
            if (i == -1)
                sample.Append(first.Text);
            while (session.FinishReason == null)
            {
                var token = session.Decode(default);
                var now = clock.Elapsed;
                if (i >= 0)
                    gaps.Add((now - previous).TotalMilliseconds);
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
        }
        Array.Sort(times);
        Array.Sort(firstTimes);
        Array.Sort(speeds);
        Console.WriteLine($"Median        {Format(firstTimes[runs / 2], speeds[runs / 2], times[runs / 2])}");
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

    // Estimates for this runner's dense FP32 arrays, excluding overhead and scratch.
    private static void DescribeMemory(Gguf file, DenseConfig config, LayerPlan plan)
    {
        checked
        {
            long width = config.Width;
            long kv = config.KvWidth;
            long query = config.QueryWidth;
            var vocab = file.Get<string[]>("tokenizer.ggml.tokens").Length;
            var fixedWeights = width + width * vocab * (file.HasTensor("output.weight") ? 2 : 1);
            var perLayer = width * (2 + 2 * query + 2 * kv + 3L * config.Hidden)
                + (config.IsQwen3 ? 2L * config.HeadWidth : 0);
            var bytes = (fixedWeights + perLayer * plan.Layers.Length) * sizeof(float);
            var cache = 2 * kv * plan.Layers.Length * sizeof(float);
            Console.WriteLine($"Estimated     {bytes / 1048576.0:F2} MiB FP32 weights · {cache} KV bytes per position");
        }
    }
}
