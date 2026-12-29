using System.Diagnostics;

namespace Switchyard;

internal sealed partial class TransformerModel
{
    private const string TuningPrompt =
        "A train left the station at noon. It stopped twice for ten minutes and arrived at three. " +
        "Explain how to calculate the time it spent moving, then give the answer in minutes.\n";

    private sealed record Probe(int PromptTokens, int[] Ids, double FirstMs, double TotalMs);

    // This command owns the only model and runs one session at a time. Keep
    // the loaded weights and their layout fixed while trying worker teams.
    public static TuningProfile Tune(string path, Options options, string directory)
    {
        var prompt = options.Prompt ?? TuningPrompt;
        var key = TuningKey.Create(path, options.Cuda);
        Console.WriteLine($"Tuning        {key.Cpu} · {key.Processors} logical processors · {CpuOptions.Native}");
        using var file = new Gguf(path);
        if (options.Cuda?.Placement == CudaPlacement.Contiguous && file.Config.ExpertCount == 0)
            throw new ArgumentException("Contiguous placement requires an MoE model.");
        using var model = new TransformerModel(file, cuda: options.Cuda);
        if (model.Cuda != null)
            Console.WriteLine(model.Cuda);
        if (options.Prompt == null && (!model.Tokenizer.CanFit(prompt, model.ContextLength) ||
            model.Tokenizer.Encode(prompt).Count > model.ContextLength - options.Limit))
            prompt = "The answer is";

        var baseline = model.Cpu;
        var reference = RunProbe();
        Console.WriteLine($"Workload      {reference.PromptTokens} prompt · {reference.Ids.Length} generated · greedy · uncached");
        Console.WriteLine($"Trials        1 warm-up and {options.Runs} timed runs each · median first token and total time");
        var trials = new List<TuningTrial>();
        int[] threads = [baseline.Threads, 1, 2, 8, key.Processors / 2, key.Processors];
        Sweep(false);
        var q8 = new CpuOptions(quantize: true);
        if (!model.HasPackedProjection())
            Console.WriteLine("Q8            skipped because all projections use FP32 weights");
        else if (model.Cuda == null && q8.InterleaveRows != baseline.InterleaveRows)
            Console.WriteLine("Q8            skipped because this CPU requires a different packed layout");
        else
            Sweep(true);

        var profile = new TuningProfile(key, model.Cuda?.Residency, options.Runs,
            reference.PromptTokens, reference.Ids.Length, trials.ToArray());
        var saved = profile.Save(directory);
        PrintChoice(false, "--tuned");
        if (trials.Any(t => t.Matched && t.Quantize))
            PrintChoice(true, "--tuned --activations q8 (approximate)");
        Console.WriteLine($"Saved         {saved}");
        return profile;

        void PrintChoice(bool quantize, string flags)
        {
            var cpu = profile.Select(quantize);
            var ms = trials.Single(t => t.Threads == cpu.Threads && t.BatchSize == cpu.BatchSize && t.Quantize == quantize).TotalMs;
            Console.WriteLine($"{flags} · {cpu} · {ms:F2} ms · {trials[0].TotalMs / ms:F2}× baseline speed");
        }

        void Sweep(bool quantize)
        {
            foreach (var count in threads.Distinct())
                if (count > 0 && count <= key.Processors)
                    Measure(new CpuOptions(threads: count, quantize: quantize));

            // Device scratch buffers and residency depend on the batch size.
            // For CPU prefill, refine only the best matching worker count.
            var best = trials.Where(t => t.Matched && t.Quantize == quantize).MinBy(t => t.TotalMs);
            if (best == null || model.Cuda != null || model.hybrid)
                return;
            if (reference.PromptTokens > 8)
                Measure(new CpuOptions(threads: best.Threads, quantize: quantize, batchSize: 8));
            if (reference.PromptTokens > CpuOptions.DefaultBatchSize)
                Measure(new CpuOptions(threads: best.Threads, quantize: quantize, batchSize: 64));
            if (reference.PromptTokens > 64)
                Measure(new CpuOptions(threads: best.Threads, quantize: quantize, batchSize: 128));
        }

        void Measure(CpuOptions cpu)
        {
            if (cpu.Kernel != baseline.Kernel || cpu.Packed != baseline.Packed || cpu.KvPrecision != baseline.KvPrecision ||
                (model.Cuda == null ? cpu.InterleaveRows != baseline.InterleaveRows : cpu.BatchSize != baseline.BatchSize))
                throw new ArgumentException("Tuning trial requires different weight or device storage.");
            if (model.Cpu.Threads != cpu.Threads)
            {
                model.workers.Dispose();
                model.workers = new CpuWorkers(cpu.Threads);
            }
            model.Cpu = cpu;

            var first = new double[options.Runs];
            var total = new double[options.Runs];
            var matched = true;
            for (var i = -1; i < options.Runs; i++)
            {
                var sample = RunProbe();
                matched &= sample.Ids.AsSpan().SequenceEqual(reference.Ids);
                if (i < 0)
                    continue;
                first[i] = sample.FirstMs;
                total[i] = sample.TotalMs;
            }
            var trial = new TuningTrial(cpu.Threads, cpu.BatchSize, cpu.Quantize, Median(first), Median(total), matched);
            trials.Add(trial);
            var mode = cpu.Quantize ? "Q8" : "FP32";
            var verdict = matched ? "match" : "excluded (different tokens)";
            Console.WriteLine($"{mode,-4} {cpu.Threads,3} threads · batch {cpu.BatchSize,3} · {trial.FirstMs:F2} ms first · {trial.TotalMs:F2} ms total · {verdict}");
        }

        Probe RunProbe()
        {
            var ids = new List<int>();
            var start = Stopwatch.GetTimestamp();
            var session = model.CreateSession(prompt, options.Limit);
            session.Prefill(default);
            ids.Add(session.Decode(default).Id);
            var first = Stopwatch.GetElapsedTime(start);
            while (session.FinishReason == null)
                ids.Add(session.Decode(default).Id);
            var total = Stopwatch.GetElapsedTime(start);
            return new Probe(session.PromptTokens, ids.ToArray(), first.TotalMilliseconds, total.TotalMilliseconds);
        }

        static double Median(double[] values)
        {
            Array.Sort(values);
            return (values[(values.Length - 1) / 2] + values[values.Length / 2]) / 2;
        }
    }

    private bool HasPackedProjection() => output.Packed || layers.Any(layer =>
        layer.Full is { } full && (full.Query.Packed || full.Key.Packed || full.Value.Packed || full.Output.Packed) ||
        layer.Experts.Any(e => e.Gate.Packed || e.Up.Packed || e.Down.Packed));
}
