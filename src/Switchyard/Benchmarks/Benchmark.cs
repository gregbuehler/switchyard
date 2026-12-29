using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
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
        if (options.Mtp && (file.ArchitectureId != "qwen35moe" || config.MtpDepth != 1))
            throw new NotSupportedException("--mtp requires a qwen35moe GGUF with one prediction layer.");
        if (config.Hybrid && (options.Lookup || options.DraftModel != null))
            throw new NotSupportedException("Hybrid models support only native single-token MTP verification.");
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
        var bytes = config.WeightBytes(file, plan, options.Cpu, includePrediction: options.Mtp);
        var cache = config.KvBytesPerToken(plan, options.Cpu);
        if (config.Hybrid)
        {
            if (options.Cuda != null || options.MetalOutput)
                throw new NotSupportedException("Hybrid recurrent models currently require CPU inference.");
            if (options.AutoCache || options.PromptCacheTokens > 0 || options.PromptCacheMiB > 0)
                throw new NotSupportedException("Prompt caching for hybrid models requires a recurrent state snapshot.");
            if (options.ExpertSweep != null)
                throw new NotSupportedException("Expert sweeps require batched scoring, unavailable on hybrid recurrent models.");
            Console.WriteLine($"Hybrid        {config.RecurrentBytes(plan) / 1048576.0:F2} MiB recurrent state per session · serial prefill · prediction layers {config.MtpDepth}");
            if (options.Mtp)
            {
                var extra = bytes - config.WeightBytes(file, plan, options.Cpu);
                var kv = KvCache.BytesPerPosition(config.KvWidth, 1, options.Cpu.KvPrecision, config.KvHeads);
                cache = checked(cache + kv);
                Console.WriteLine($"MTP overhead  {extra / 1048576.0:F2} MiB weights · {kv} KV bytes per position · {config.RecurrentBytes(plan) / 1048576.0:F2} MiB checkpoint");
            }
        }
        Console.WriteLine($"Estimated     {bytes / 1048576.0:F2} MiB weights · {cache} KV bytes per position");
        if (config.ExpertCount > 0)
        {
            var routed = config.ExpertBytes(file, plan, options.Cpu, includePrediction: options.Mtp);
            Console.WriteLine($"Experts       {config.ExpertsUsed} of {config.ExpertCount} per token per layer · {config.Hidden} hidden");
            Console.WriteLine($"Weights       {(bytes - routed) / 1048576.0:F2} MiB shared · {routed / 1048576.0:F2} MiB routed · {routed / 1048576.0 * config.ExpertsUsed / config.ExpertCount:F2} MiB routed per token");
        }
        var (cuda, capture, evaluation) = RoutingTrace.Configure(options, file, config, plan);
        if (cuda != null)
        {
            DeviceRouter.Validate(cuda, config);
            var budget = cuda.WeightLimit is long cap ? $"{cap / 1048576} MiB weight cap" : "automatic weight budget";
            var policy = CudaPlacementPlanner.Name(cuda.Placement);
            var graphs = cuda.Graphs ? " · CUDA graphs" : "";
            var kvBytes = CudaBackend.KvReservation(cuda, config, plan, options.Cpu);
            var staging = CudaBackend.PrefillReservation(cuda, config, options.Cpu, kvBytes);
            var kv = kvBytes == 0 ? "host KV" : $"host KV + {kvBytes / 1048576.0:F2} MiB device KV ({cuda.KvTokens} positions)";
            if (kvBytes != 0 && cuda.WeightLimit != null)
                budget = $"{cuda.WeightLimit / 1048576} MiB weights + KV cap";
            if (MoeShape.Create(cuda, config, options.Cpu) is { } moe)
            {
                MoeShape.ValidateWeights(file, config, plan);
                kv += $" · MoE {moe.Precision} batch {moe.Batch} · {2.0 * moe.BankBytes / 1048576:F1} MiB double buffer";
            }
            if (cuda.TensorPrefill)
                kv += " · FP16 Tensor Core prefill";
            if (cuda.KvExperts)
                kv += " · KV expert cache";
            if (staging != 0)
            {
                budget = cuda.WeightLimit is long limit ? $"{limit / 1048576} MiB combined cap" : "automatic combined budget";
                kv += $" · {staging / 1048576} MiB prefill slots";
                if (cuda.AdaptivePrefill)
                    kv += " · adaptive prefill";
            }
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
            if (options.Profile && model.PrefillCosts != null)
                foreach (var (format, cost) in model.PrefillCosts)
                    Console.WriteLine(FormattableString.Invariant(
                        $"Prefill costs {format.Gate}/{format.Up}/{format.Down} · µs/assignment CPU {cost.Cpu:F2} GPU {cost.Gpu:F2} · µs/expert pack {cost.Pack:F1} transfer {cost.Transfer:F1}"));
        }
        if (options.Fidelity != null)
        {
            model.MeasureFidelity(path, options);
            return;
        }
        if (options.MeasureCosts != null)
        {
            model.MeasureExpertCosts(RoutingTrace.Create(file, config, plan), cuda!.Device, options.MeasureCosts, monitor);
            return;
        }
        if (model.Metal is { } gpu)
            Console.WriteLine($"Metal         {gpu.Device} · vocabulary projection only · {gpu.WeightBytes / 1048576.0:F2} MiB extra weights");
        if (options.DraftModel != null || options.Lookup || options.Mtp)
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
                {
                    reference = tokenIds.ToArray();
                    var ids = MemoryMarshal.AsBytes(reference.AsSpan());
                    Console.WriteLine($"Token SHA256  {Convert.ToHexStringLower(SHA256.HashData(ids))}");
                }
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
            if (stats.KvExperts)
                Console.WriteLine($"KV experts    {stats.KvExpertBytes / 1048576.0:F2} MiB borrowed · {stats.PrefillReused} slot hits · {stats.PrefillReusedAssignments} assignments reused");
            if (stats.PrefillBytes > 0 || stats.KvExperts)
                Console.WriteLine($"Streaming     {stats.StreamedExperts} expert uploads · {stats.StreamedAssignments} assignments · {stats.StreamedBytes / 1048576.0:F2} MiB including warm-up");
            if (stats.AdaptivePrefill)
                Console.WriteLine($"Adaptive      {stats.PrefillSkipped} candidates skipped · {stats.PrefillReused} slot hits · {stats.PrefillReusedAssignments} assignments reused including warm-up");
            if (stats.ExpertGraphReplays > 0 || stats.AttentionGraphReplays > 0 || stats.DeviceRoutes > 0)
                Console.WriteLine($"GPU dispatch  {stats.AttentionGraphReplays} attention graph replays · {stats.ExpertGraphReplays} expert graph replays · {stats.DeviceRoutes} device routes including warm-up");
            if (stats.KvBytes > 0)
                Console.WriteLine($"GPU attention {stats.AttentionTokens} token/layer pairs including warm-up · {stats.GroupedAttentionTokens} grouped · {stats.TensorPrefillTokens} Tensor Core · {stats.FlashTokens} Flash · combined attention and projection times in proj");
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
