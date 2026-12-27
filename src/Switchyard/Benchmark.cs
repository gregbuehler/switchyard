using System.Diagnostics;
using System.Text;

namespace Switchyard;

internal static class Benchmark
{
    public static void Run(string path, Options options)
    {
        using var file = new Gguf(path);
        var plan = LlamaModel.Plan(file, options.Skip, options.Loop, options.Iterations);
        var variant = options.Skip != null || options.Loop != null ? "experimental" : "original";
        Console.WriteLine($"{Path.GetFileName(path)} · {variant} · CPU · greedy");
        Console.WriteLine($"Layers        {string.Join(", ", plan.Layers)}");
        if (plan.Repeat is { } loop)
            Console.WriteLine($"Loop          {loop.First}-{loop.Last} · {loop.Passes} damped passes · first-pass KV");
        Console.WriteLine($"Block steps   {plan.Steps} per token");
        DescribeMemory(file, plan);
        if (options.Command == "plan")
            return;

        var prompt = options.Prompt ?? "Once upon a time";
        var clock = Stopwatch.StartNew();
        var model = new LlamaModel(file, plan);
        Console.WriteLine($"Load          {clock.Elapsed.TotalMilliseconds:F1} ms after reading metadata");

        var times = new double[5];
        var sample = new StringBuilder();
        for (var i = -1; i < times.Length; i++)
        {
            clock.Restart();
            var session = model.CreateSession(prompt, options.Limit);
            session.Prefill(default);
            var first = session.Decode(default);
            var firstTime = clock.Elapsed;
            if (i == -1)
                sample.Append(first.Text);
            while (session.FinishReason == null)
            {
                var token = session.Decode(default);
                if (i == -1)
                    sample.Append(token.Text);
            }
            var total = clock.Elapsed;
            if (i == -1)
            {
                Console.WriteLine($"Warm-up       {session.PromptTokens} prompt · {session.CompletionTokens} generated · {session.FinishReason}");
                Console.WriteLine($"Completion    {sample}");
                continue;
            }

            times[i] = total.TotalMilliseconds;
            var interval = (total - firstTime).TotalSeconds;
            var speed = session.CompletionTokens > 1 && interval > 0
                ? $"{(session.CompletionTokens - 1) / interval:F1} tok/s" : "—";
            Console.WriteLine($"Run {i + 1}         {firstTime.TotalMilliseconds:F1} ms first · {speed} decode · {total.TotalMilliseconds:F1} ms total");
        }
        Array.Sort(times);
        Console.WriteLine($"Median        {times[times.Length / 2]:F1} ms total");
    }

    // Estimates for this runner's dense FP32 arrays, excluding overhead and scratch.
    private static void DescribeMemory(Gguf file, LayerPlan plan)
    {
        checked
        {
            long width = file.Get<uint>("llama.embedding_length");
            var heads = file.Get<uint>("llama.attention.head_count");
            if (heads == 0 || width % heads != 0)
                throw new InvalidDataException("Unsupported head count.");
            var kv = width / heads * file.Get("llama.attention.head_count_kv", heads);
            var hidden = file.Get<uint>("llama.feed_forward_length");
            var vocab = file.Get<string[]>("tokenizer.ggml.tokens").Length;
            var fixedWeights = width + width * vocab * (file.HasTensor("output.weight") ? 2 : 1);
            var perLayer = width * (2 + 2 * width + 2 * kv + 3 * hidden);
            var bytes = (fixedWeights + perLayer * plan.Layers.Length) * sizeof(float);
            var cache = 2 * kv * plan.Layers.Length * sizeof(float);
            Console.WriteLine($"Estimated     {bytes / 1048576.0:F2} MiB FP32 weights · {cache} KV bytes per position");
        }
    }
}
