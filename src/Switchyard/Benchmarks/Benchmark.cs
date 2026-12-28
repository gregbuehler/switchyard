using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

namespace Switchyard;

internal static class Benchmark
{
    public static void Run(string path, Options options)
    {
        var name = Path.GetFileName(path);
        using var monitor = options.Monitor ? new BenchmarkMonitor(name, options.Port) : null;
        if (options.ExpertMap != null)
            monitor?.Step("validating expert map and source hashes");
        var verification = Stopwatch.StartNew();
        using var file = new Gguf(path, options.ExpertMap);
        verification.Stop();
        if (file.Map != null)
            name += "-" + file.Map.Id;
        monitor?.Load(name);
        var config = file.Config;
        var plan = LayerPlan.Create(config.Depth, options.Skip, options.Loop, options.Iterations);
        var variant = file.Map?.Id ?? (options.Skip != null || options.Loop != null ? "experimental" : "original");
        var backend = options.Cuda != null ? "CPU + experimental CUDA" : options.MetalOutput ? "CPU + experimental Metal output" : "CPU";
        var sampling = options.Sampling.Resolve();
        var mode = options.Tasks == null ? sampling.ToString() : "chat";
        Console.WriteLine($"{Path.GetFileName(path)} · {variant} · {backend} · {mode}");
        if (file.Map is { } map)
        {
            Console.WriteLine($"Expert map    donor layers {string.Join(", ", map.DonorLayers)} · {verification.Elapsed.TotalSeconds:F2} s {(options.ExpertMap == null ? "open packed GGUF" : "open and verify")}");
            Console.WriteLine($"Source hashes base {map.BaseSha256} · donor {map.DonorSha256}");
        }
        Console.WriteLine($"Layers        {string.Join(", ", plan.Layers)}");
        if (plan.Repeat is { } loop)
            Console.WriteLine($"Loop          {loop.First}-{loop.Last} · {loop.Passes} damped passes · first-pass KV");
        Console.WriteLine($"Block steps   {plan.Steps} per token");
        Console.WriteLine($"CPU           {options.Cpu}");
        var bytes = config.WeightBytes(file, plan, options.Cpu);
        var cache = KvCache.BytesPerPosition(config.KvWidth, plan.Layers.Length, options.Cpu.KvPrecision, config.KvHeads);
        Console.WriteLine($"Estimated     {bytes / 1048576.0:F2} MiB weights · {cache} KV bytes per position");
        if (config.ExpertCount > 0)
        {
            var routed = config.ExpertBytes(file, plan, options.Cpu);
            Console.WriteLine($"Experts       {config.ExpertsUsed} of {config.ExpertCount} per token per layer · {config.Hidden} hidden");
            Console.WriteLine($"Weights       {(bytes - routed) / 1048576.0:F2} MiB shared · {routed / 1048576.0:F2} MiB routed · {routed / 1048576.0 * config.ExpertsUsed / config.ExpertCount:F2} MiB routed per token");
        }
        var (cuda, capture, evaluation) = RoutingTrace.Configure(options, file, config, plan);
        if (cuda != null)
        {
            var budget = cuda.WeightLimit is long cap ? $"{cap / 1048576} MiB weight cap" : "automatic weight budget";
            var policy = CudaPlacementPlanner.Name(cuda.Placement);
            var graphs = cuda.Graphs ? " · CUDA graphs" : "";
            var kvBytes = CudaBackend.KvReservation(cuda, config, plan, options.Cpu);
            var kv = kvBytes == 0 ? "host KV" : $"host KV + {kvBytes / 1048576.0:F2} MiB device KV ({cuda.KvTokens} positions)";
            if (kvBytes != 0 && cuda.WeightLimit != null)
                budget = $"{cuda.WeightLimit / 1048576} MiB weights + KV cap";
            Console.WriteLine($"Placement     CUDA device {cuda.Device} · {budget} · {policy}{graphs} · CPU retains all weights · {kv}");
            if (options.Command == "plan" && cuda.WeightLimit != null)
                CudaPlacementPreview.Create(file, config, plan, options.Cpu, cuda)
                    .Print(config, plan, cuda.Calibration, evaluation);
        }
        var capacity = options.CacheTokens(cache, config.Context);
        if (capacity > 0)
        {
            Console.WriteLine($"Prompt cache  {options.PromptCacheEntries} entries · {capacity} tokens · up to {checked(capacity * cache) / 1048576.0:F2} MiB additional KV");
        }
        if (options.Command == "plan")
            return;

        if (options.MeasureCosts != null && config.ExpertCount == 0)
            throw new ArgumentException("Expert timing requires an MoE model.");
        if (options.ExpertSweep != null)
        {
            TransformerModel.SweepExperts(file, options, monitor);
            return;
        }
        if (options.Tasks != null)
            file.Text.RequireChat();
        var prompt = options.Prompt ?? "Once upon a time";
        var clock = Stopwatch.StartNew();
        using var model = new TransformerModel(file, plan, options.Cpu, options.MetalOutput, cuda);
        var loadMs = clock.Elapsed.TotalMilliseconds;
        monitor?.Attach(model);
        Console.WriteLine($"Load          {loadMs:F1} ms after reading metadata");
        if (model.Cuda != null)
        {
            model.Cuda.Profiling = options.Profile;
            Console.WriteLine(model.Cuda);
        }
        if (options.MeasureCosts != null)
        {
            model.MeasureExpertCosts(RoutingTrace.Create(file, config, plan), cuda!.Device, options.MeasureCosts, monitor);
            return;
        }
        if (model.Metal is { } gpu)
            Console.WriteLine($"Metal         {gpu.Device} · vocabulary projection only · {gpu.WeightBytes / 1048576.0:F2} MiB extra weights");
        if (options.DraftModel != null)
        {
            DraftBenchmark.Run(file, model, prompt, options);
            return;
        }
        void StartCapture()
        {
            if (capture != null)
                model.OnRoute += capture.Observe;
        }

        void SaveCapture()
        {
            if (capture == null)
                return;
            if (capture.Selections == 0)
                throw new InvalidDataException("No fresh MoE assignments in measured runs. Try --prompt-cache 0 or generate more tokens.");
            capture.Save(options.SaveRoutes!);
            Console.WriteLine($"Calibration   {capture.Selections} measured assignments saved to {options.SaveRoutes}");
        }

        if (options.Tasks != null)
        {
            AnswerBenchmark.Run(model, name, options, loadMs, StartCapture, monitor, file.Map);
            SaveCapture();
            return;
        }

        var runs = options.Runs;
        var promptCache = model.CreatePromptCache(capacity, options.PromptCacheEntries);
        var routes = new HashSet<(int Layer, int Expert)>();
        long selections = 0;
        if (config.ExpertCount > 0 && options.Profile)
            model.OnRoute += (layer, _, choices) =>
            {
                selections += choices.Length;
                foreach (var choice in choices)
                    routes.Add((layer, choice.Id));
            };
        var prefillTimes = new double[runs];
        int cached = 0, fresh = 0;
        long privateKvBytes = 0;
        var times = new double[runs];
        var firstTimes = new double[runs];
        var speeds = new double[runs];
        var gaps = new List<double>();
        var sample = new StringBuilder();
        // A placement change may alter FP32 rounding. Check the measured
        // greedy trajectory against the printed warm-up after each timer stops.
        List<int>? tokenIds = options.Profile && sampling.Temperature == 0 ? [] : null;
        int[] reference = [];
        long timedKernels = 0, timedSteps = 0;
        for (var i = -1; i < times.Length; i++)
        {
            if (i == 0)
                StartCapture();
            var profile = options.Profile && i >= 0 ? new DecodeProfile() : null;
            monitor?.Step(i < 0 ? "warm-up" : $"run {i + 1}/{runs}");
            tokenIds?.Clear();
            clock.Restart();
            var session = model.CreateSession(prompt, options.Limit, sampling: sampling);
            // Keep the unmeasured pass from training rolling placement on the test prompt.
            session.LearnDuringDecode = i >= 0;
            var start = clock.Elapsed;
            monitor?.Prefill(session.PromptTokens);
            session.Prefill(default, promptCache);
            var prefill = clock.Elapsed - start;
            var first = session.Decode(default);
            var firstTime = clock.Elapsed;
            monitor?.Decoded(session);
            tokenIds?.Add(first.Id);
            session.Profile = profile;
            if (model.Cuda is { } accelerator)
                profile?.TrackDevice(accelerator.DecodeCounters);
            var previous = firstTime;
            var startLaunches = profile == null ? null : model.Cuda?.Stats.Launches;
            if (i == -1)
                sample.Append(first.Text);
            while (session.FinishReason == null)
            {
                var token = session.Decode(default);
                var now = clock.Elapsed;
                monitor?.Decoded(session);
                tokenIds?.Add(token.Id);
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
            if (startLaunches is long before)
            {
                timedKernels += model.Cuda!.Stats.Launches - before;
                timedSteps += session.CompletionTokens - 1;
            }
            var total = previous;
            if (i == -1)
            {
                Console.WriteLine($"Warm-up       {session.PromptTokens} prompt · {session.CompletionTokens} generated · {session.FinishReason}");
                Console.WriteLine($"Completion    {sample}");
                if (tokenIds != null)
                    reference = tokenIds.ToArray();
                continue;
            }

            prefillTimes[i] = prefill.TotalMilliseconds;
            cached = session.CachedTokens;
            privateKvBytes = session.PrivateKvBytes;
            fresh = session.PromptTokens - cached;
            times[i] = total.TotalMilliseconds;
            firstTimes[i] = firstTime.TotalMilliseconds;
            var interval = (total - firstTime).TotalSeconds;
            speeds[i] = interval > 0 ? (session.CompletionTokens - 1) / interval : double.NaN;
            Console.WriteLine($"Run {i + 1}         {Format(firstTimes[i], speeds[i], times[i])}");
            if (tokenIds != null)
            {
                var common = reference.AsSpan().CommonPrefixLength(CollectionsMarshal.AsSpan(tokenIds));
                Console.WriteLine(common == reference.Length && common == tokenIds.Count
                    ? $"Tokens {i + 1}      all {common} IDs match warm-up"
                    : $"Tokens {i + 1}      differs from warm-up at token {common + 1} · {tokenIds.Count} generated vs {reference.Length}");
            }
            profile?.Print(i + 1);
        }
        Array.Sort(prefillTimes);
        Array.Sort(times);
        Array.Sort(firstTimes);
        Array.Sort(speeds);
        static double Median(double[] sorted) => (sorted[(sorted.Length - 1) / 2] + sorted[sorted.Length / 2]) / 2;
        Console.WriteLine($"Median        {Format(Median(firstTimes), Median(speeds), Median(times))}");
        var ms = Median(prefillTimes);
        var rate = fresh == 0 || ms <= 0 ? "" : $" · {fresh * 1000 / ms:F1} tok/s";
        Console.WriteLine($"Prefill       {ms:F1} ms · {fresh} evaluated · {cached} cached{rate}");
        if (options.Profile && promptCache != null)
            Console.WriteLine($"Host KV       {cached * model.KvBytesPerToken / 1048576.0:F2} MiB shared · {privateKvBytes / 1048576.0:F2} MiB private capacity");
        SaveCapture();
        if (config.ExpertCount > 0 && options.Profile)
            Console.WriteLine($"Routing       {selections} selections · {routes.Count} distinct layer/expert pairs including warm-up");
        if (model.Cuda?.Stats is { } stats)
        {
            Console.WriteLine($"CUDA work     {stats.Launches} launches · {stats.UploadedBytes / 1048576.0:F2} MiB sent · {stats.DownloadedBytes / 1048576.0:F2} MiB received including warm-up");
            if (stats.DeviceAssignments + stats.HostAssignments > 0)
                Console.WriteLine($"Expert work   {stats.DeviceAssignments} GPU · {stats.HostAssignments} CPU token/expert pairs including warm-up");
            if (stats.KvBytes > 0)
                Console.WriteLine($"GPU attention {stats.AttentionTokens} token/layer pairs including warm-up · combined attention and projection times in proj");
            if (stats.Placement == "prefetch")
                Console.WriteLine($"Prefetch      {stats.ExpertReplacements} uploads · {stats.PrefetchBytes / 1048576.0:F2} MiB · {stats.PrefetchHits}/{stats.PrefetchEvaluated} next-token hits · {stats.PrefetchSkipped} skipped while busy");
        }
        if (timedSteps > 0)
            Console.WriteLine($"CUDA decode   {(double)timedKernels / timedSteps:F1} kernel launches per step over {timedSteps} measured steps");
        if (options.Profile && model.Cuda is { } device)
            Console.WriteLine(device.TimingSummary);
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
