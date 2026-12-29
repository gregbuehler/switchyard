using System.Globalization;

namespace Switchyard;

internal sealed class Options
{
    public const string Help = $"""
        Switchyard · local GGUF inference
          switchyard --version
          {HuggingFace.SearchHelp}
          {HuggingFace.PullHelp}
          switchyard list
          switchyard inspect <model>
          switchyard run [model] [prompt] [--chat] [--effort LEVEL] [--format integer|time | --json-schema FILE] [--max-tokens N] [--stats] [--remote name-or-URL]
          switchyard plan <model> [layer options]
          switchyard tune <model> [prompt] [--max-tokens N] [--runs N] [--cuda-mib N]
          switchyard pack <model> --expert-map map.json --output mixed.gguf
          switchyard bench <model> --expert-map candidates.json --expert-sweep texts.json --select-layers N --output map.json
          switchyard bench [model] [prompt] [--max-tokens N] [--profile] [--monitor] [layer options]
          switchyard bench <model> --cuda-mib N --measure-costs costs.json
          switchyard bench <model> --expert-map map.json --expert-sweep texts.json [--report scores.json]
          switchyard bench <model> --expert-map ref.json --expert-sweep heldout.json --compare-maps a.json,b.json
          switchyard bench [model] --fidelity capture.bin [--report results.json]
          switchyard bench [model] --tasks cases.json [--effort LEVEL] [--constrain] [--report results.json]
          switchyard compare <baseline.json> <candidate.json>
          switchyard bench <target> [prompt] (--draft-model <draft> | --lookup | --adaptive-lookup | --mtp) [--draft-tokens N]
          switchyard serve <model> [--model-id ID] [--port PORT] [--monitor] [--queue-size N]
          switchyard remote add <name> <URL> | list | remove <name>
          switchyard status [--remote name-or-URL] [--json]
          switchyard top [--remote name-or-URL]
          switchyard <model.gguf> <prompt> [max-new-tokens]

        Search public Hugging Face repos. Use pull <owner/repo> --list to see files and sizes.
        For --remote, use a saved name, an HTTP(S) root or ssh+http://user@host:8080.
        Use bench --monitor [--port N] to follow progress with status or top.
        Use a GGUF path or a name from ./models. Run without a prompt to type
        independent prompts or read stdin. Greedy decoding defaults to 24 tokens.
        Bench prefers the reference fixture when present. Otherwise it uses model selection.
        Use run --chat for conversation history (/clear resets it). --effort implies chat.
        Use none, minimal, low, medium, high or xhigh for effort.
        Chat and task runs default to 256 generated tokens including thinking.
        Task runs compare both modes by default. Raw bench uses --runs 5.
        Run and bench sampling options (chat uses sampling presets, 0 temperature is greedy)
          --temperature 0..2   --top-k N   --top-p P   --min-p P   --repeat-penalty R   --seed N
          --rng dotnet|mt19937              sampling random stream (default dotnet)
        The service listens on 127.0.0.1:8080 by default. --queue-size accepts 0 (default) to 128 waiting requests.
        Local execution options for run, serve, plan and bench
          --lookup                         propose from repeated suffixes on greedy raw run or bench
          --adaptive-lookup                pause costly matches and retry periodically
          --draft-tokens N                 maximum lookup proposal length (1 to 7, default 3)
          --tuned                          reuse measured settings for this model and hardware
                                           add --activations q8 to opt into matching approximate trials
          --threads N                      maximum workers (default up to 4)
          --batch-size N                   prompt tokens per batch (1 to 512, default 32)
          --prompt-cache N|auto            total retained prefix tokens (0 disables)
          --cache-continuations            keep completed direct chat prefixes in that budget
          --prompt-cache-mib N             alternatively limit retained KV by MiB
          --prompt-cache-entries N         maximum cached prompts (default 16)
          --cuda                           offload projections to NVIDIA (experimental)
          --cuda-device N                  select device ordinal (default 0, implies --cuda)
          --cuda-mib N                     cap device weights, KV and prefill staging in MiB (implies --cuda)
          --cuda-kv N                      keep N FP32 or FP16 KV positions on CUDA for compatible models
          --cuda-kv-experts                cache hot prefill experts in unused --cuda-kv space (experimental)
          --cuda-prefill-mib N             reserve temporary GPU expert slots for prompt batches
          --cuda-prefill-adaptive          choose uploads by measured cost and reuse paired slots (requires --cuda-prefill-mib)
          --cuda-routing                   experimental on-device routing for fully resident layers
          --cuda-moe-prefill N             experimental streamed Q4_K experts, 128–8192 tokens, multiple of 32
          --cuda-moe-precision q8|f16      streamed projection arithmetic (default q8)
          --cuda-moe-min N                 override measured crossover for streamed prefill
          --cuda-tensor-prefill            experimental FP16 Tensor Core attention with --cuda-kv and --kv-cache f16
          --cuda-flash                     experimental Flash-Decoding with --cuda-kv (changes FP32 reduction order)
          --cuda-graphs                    replay decode projections, device attention and experts (implies --cuda)
          --cuda-placement MODE            enable CUDA with round-robin (default), contiguous,
                                           frequency, balanced, adaptive, rolling, smoothed, prefetch or cost placement
          --cuda-routes FILE               required for frequency, balanced and cost, optional for adaptive, rolling, smoothed or prefetch
          --cuda-costs FILE                use measured expert costs with --cuda-placement cost
          --measure-costs FILE             time routed expert groups on CPU and CUDA (bench)
          --expert-map FILE                load a pinned second GGUF for the listed MoE layers
          --expert-sweep FILE              CPU bench of donor layers on a JSON array of texts
          --select-layers N               greedily promote up to N candidates on the sweep texts
          --output FILE                    create a selected map (.json) or packed model (.gguf)
          --compare-maps FILE1,FILE2       score whole maps and the base on the sweep texts
          --save-routes FILE               write measured MoE counts to a new file (bench, CPU or CUDA)
          --eval-routes FILE               estimate held-out assignment coverage (plan with --cuda-mib)
          --kernel auto|scalar|neon|avx2    default auto
          --weights packed|f32              keep quantized weights packed by default
          --activations f32|q8              Q8 is approximate and requires packed weights
          --kv-cache f32|f16|q8             store prior keys and values in FP32 (default), FP16 or Q8
          --tiled-attention                 bound CPU score scratch using online softmax (experimental)
        Experimental layer options for plan and bench only, numbered from zero
          --skip-layers 1,3    or    --loop-layers 1-3 [--iterations 2]
        """;

    public string Command { get; private init; } = "";
    public string? Model { get; private set; }
    public string? Prompt { get; private set; }
    public string? ModelId { get; private set; }
    public int? Limit { get; private set; }
    public int Port { get; private set; } = 8080;
    public int QueueSize { get; private set; }
    public bool Tuned { get; private set; }
    public string? JsonSchema { get; private set; }
    public string? Remote { get; private set; }
    public bool Stats { get; private set; }
    public bool Profile { get; private set; }
    public bool CacheContinuations { get; private set; }
    public bool AutoCache { get; private set; }
    public int? PromptCacheTokens { get; private set; }
    public int? PromptCacheMiB { get; private set; }
    public int PromptCacheEntries { get; private set; } = 16;
    public CudaOptions? Cuda { get; private set; }
    public string? CudaCosts { get; private set; }
    public string? MeasureCosts { get; private set; }
    public string? CudaRoutes { get; private set; }
    public string? ExpertMap { get; private set; }
    public string? Output { get; private set; }
    public int? SelectLayers { get; private set; }
    public string? ExpertSweep { get; private set; }
    public string[]? CompareMaps { get; private set; }
    public string? SaveRoutes { get; private set; }
    public string? EvalRoutes { get; private set; }

    public int CacheTokens(long bytesPerToken, int context, bool interactiveChat = false)
    {
        if (bytesPerToken == 0)
        {
            if (AutoCache || PromptCacheTokens > 0 || PromptCacheMiB > 0)
                throw new ArgumentException("This model has no cacheable attention history.");
            return 0;
        }
        if (AutoCache)
        {
            // Bound a single conversation by a fraction of the runtime's
            // memory limit. This is an upper bound, not a reservation.
            var bytes = Math.Min(512L << 20, GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / 64);
            if (bytes < bytesPerToken)
                throw new ArgumentException("The automatic prompt cache cannot fit a single KV position.");
            return (int)Math.Min(context, bytes / bytesPerToken);
        }
        var tokens = PromptCacheTokens ?? (PromptCacheMiB is int mib
            ? (int)Math.Min(int.MaxValue, (mib * 1048576L) / bytesPerToken)
            : interactiveChat ? (int)Math.Min(512, 128L * 1048576 / bytesPerToken) : 0);
        if (tokens == 0 && PromptCacheMiB > 0)
            throw new ArgumentException("The requested cache cannot fit a single KV position.");
        return TransformerModel.PromptCacheCapacity(tokens, context, PromptCacheEntries);
    }

    public Reasoning Reasoning { get; private set; }
    public bool? Thinking => Reasoning.Mode;
    public bool Chat { get; private set; }
    public SamplingOptions Sampling { get; private set; } = new();
    public string? Report { get; private set; }
    public int Runs { get; private set; } = 5;
    public bool Mtp { get; private set; }
    public bool Lookup { get; private set; }
    public bool AdaptiveLookup { get; private set; }
    public string? DraftModel { get; private set; }
    public int DraftTokens { get; private set; } = 2;
    public bool Constrain { get; private set; }
    public string? AnswerFormat { get; private set; }
    public string? Fidelity { get; private set; }
    public string? Tasks { get; private set; }
    public bool MetalOutput { get; private set; }
    public bool Monitor { get; private set; }
    public bool Json { get; private set; }
    public string? Skip { get; private set; }
    public string? Loop { get; private set; }
    public int? Iterations { get; private set; }
    public CpuOptions Cpu { get; private set; } = Defaults;
    private static readonly CpuOptions Defaults = new();

    public void ApplyTuning(TuningProfile profile)
    {
        Cpu = profile.Select(Cpu.Quantize);
        if (Cuda != null)
            Cuda = Cuda with { ExpectedResidency = profile.Residency };
    }

    public static Options Parse(string[] args)
    {
        static int LimitOf(string value) => int.TryParse(value, out var n) && n > 0
            ? n : throw new ArgumentException("The token limit must be a positive integer.");

        if (args[0] is not ("run" or "list" or "inspect" or "serve" or "status" or "top" or "bench" or "plan" or "pack" or "tune"))
        {
            if (args.Length is < 2 or > 3 || args[0].StartsWith('-'))
                throw new ArgumentException("Unknown command or missing prompt.");
            return new Options
            {
                Command = "legacy",
                Model = args[0],
                Prompt = args[1],
                Limit = args.Length == 3 ? LimitOf(args[2]) : TransformerModel.DefaultLimit
            };
        }

        var options = new Options { Command = args[0] };
        var tuning = options.Command == "tune";
        if (tuning)
        {
            options.Limit = 16;
            options.Runs = 3;
        }
        var positional = new List<string>();
        int? threads = null;
        var kernel = CpuKernel.Auto;
        var packed = true;
        var quantize = false;
        bool? moeHalf = null;
        var kvPrecision = KvPrecision.Float32;
        var tiledAttention = false;
        var batchSize = CpuOptions.DefaultBatchSize;
        var cpuCommand = options.Command is "run" or "serve" or "plan" or "bench";
        var seen = new HashSet<string>();
        for (var i = 1; i < args.Length; i++)
        {
            var flag = args[i];
            if (flag == "--")
            {
                positional.AddRange(args[(i + 1)..]);
                break;
            }
            if (!flag.StartsWith('-'))
            {
                positional.Add(flag);
                continue;
            }
            if (!seen.Add(flag))
                throw new ArgumentException($"Duplicate option {flag}.");
            string Value() => ++i < args.Length && !string.IsNullOrWhiteSpace(args[i]) && !args[i].StartsWith("--")
                ? args[i] : throw new ArgumentException($"Missing value for {flag}.");
            double Number() => double.TryParse(Value(), NumberStyles.Float, CultureInfo.InvariantCulture, out var number)
                ? number : throw new ArgumentException($"Expected a number for {flag}.");
            int Integer() => int.TryParse(Value(), NumberStyles.Integer, CultureInfo.InvariantCulture, out var number)
                ? number : throw new ArgumentException($"Expected an integer for {flag}.");

            var generation = options.Command is "run" or "bench";
            var sampling = options.Sampling;
            switch (flag)
            {
                case "--tuned" when cpuCommand: options.Tuned = true; break;
                case "--tiled-attention" when cpuCommand: tiledAttention = true; break;
                case "--batch-size" when cpuCommand: batchSize = Integer(); break;
                case "--cuda" when cpuCommand || tuning: options.Cuda ??= new(); break;
                case "--cuda-kv" when cpuCommand:
                    options.Cuda = (options.Cuda ?? new CudaOptions()) with { KvTokens = Integer() };
                    if (options.Cuda.KvTokens <= 0)
                        throw new ArgumentException("Use a positive CUDA KV position count.");
                    break;
                case "--cuda-kv-experts" when cpuCommand:
                    options.Cuda = (options.Cuda ?? new CudaOptions()) with { KvExperts = true };
                    break;
                case "--cuda-prefill-mib" when cpuCommand:
                    var mib = Integer();
                    if (mib <= 0)
                        throw new ArgumentException("Expected a positive --cuda-prefill-mib budget.");
                    options.Cuda = (options.Cuda ?? new CudaOptions()) with { PrefillBytes = (long)mib << 20 };
                    break;
                case "--cuda-prefill-adaptive" when cpuCommand:
                    options.Cuda = (options.Cuda ?? new CudaOptions()) with { AdaptivePrefill = true };
                    break;
                case "--cuda-routing" when cpuCommand:
                    options.Cuda = (options.Cuda ?? new CudaOptions()) with { DeviceRouting = true };
                    break;
                case "--cuda-moe-prefill" when cpuCommand:
                    var batch = Integer();
                    if (batch is < 128 or > 8192 || batch % 32 != 0)
                        throw new ArgumentException("Use --cuda-moe-prefill with a multiple of 32 from 128 to 8192.");
                    options.Cuda = (options.Cuda ?? new CudaOptions()) with { MoeBatch = batch, TensorPrefill = true };
                    break;
                case "--cuda-moe-precision" when cpuCommand:
                    moeHalf = Value() switch
                    {
                        "q8" => false,
                        "f16" => true,
                        _ => throw new ArgumentException("Use --cuda-moe-precision q8 or f16.")
                    };
                    break;
                case "--cuda-moe-min" when cpuCommand:
                    var minimum = Integer();
                    if (minimum < 32)
                        throw new ArgumentException("Use --cuda-moe-min with at least 32 tokens.");
                    options.Cuda = (options.Cuda ?? new CudaOptions()) with { MoeMinimum = minimum };
                    break;
                case "--cuda-tensor-prefill" when cpuCommand:
                    options.Cuda = (options.Cuda ?? new CudaOptions()) with { TensorPrefill = true };
                    break;
                case "--cuda-flash" when cpuCommand:
                    options.Cuda = (options.Cuda ?? new CudaOptions()) with { FlashDecode = true };
                    break;
                case "--cuda-graphs" when cpuCommand || tuning:
                    options.Cuda = (options.Cuda ?? new CudaOptions()) with { Graphs = true };
                    break;
                case "--cuda-placement" when cpuCommand || tuning:
                    options.Cuda = (options.Cuda ?? new CudaOptions()) with { Placement = CudaPlacementPlanner.Parse(Value()) };
                    break;
                case "--measure-costs" when options.Command == "bench": options.MeasureCosts = Value(); break;
                case "--cuda-costs" when cpuCommand: options.CudaCosts = Value(); break;
                case "--cuda-routes" when cpuCommand:
                    options.Cuda ??= new CudaOptions();
                    options.CudaRoutes = Value();
                    break;
                case "--output" when options.Command is "pack" or "bench": options.Output = Value(); break;
                case "--select-layers" when options.Command == "bench": options.SelectLayers = Integer(); break;
                case "--expert-map" when cpuCommand || options.Command == "pack": options.ExpertMap = Value(); break;
                case "--compare-maps" when options.Command == "bench": options.CompareMaps = Value().Split(','); break;
                case "--expert-sweep" when options.Command == "bench": options.ExpertSweep = Value(); break;
                case "--save-routes" when options.Command == "bench": options.SaveRoutes = Value(); break;
                case "--eval-routes" when options.Command == "plan": options.EvalRoutes = Value(); break;
                case "--cuda-device" when cpuCommand || tuning:
                    options.Cuda = (options.Cuda ?? new CudaOptions()) with { Device = Integer() };
                    if (options.Cuda.Device < 0)
                        throw new ArgumentException("Expected a nonnegative CUDA device ordinal.");
                    break;
                case "--cuda-mib" when cpuCommand || tuning:
                    options.Cuda = (options.Cuda ?? new CudaOptions()) with { WeightLimit = (long)Integer() << 20 };
                    if (options.Cuda.WeightLimit <= 0)
                        throw new ArgumentException("Expected a positive CUDA weight budget in MiB.");
                    break;
                case "--cache-continuations" when cpuCommand:
                    options.CacheContinuations = true;
                    break;
                case "--prompt-cache" when cpuCommand && i + 1 < args.Length && args[i + 1] == "auto":
                    i++;
                    options.AutoCache = true;
                    break;
                case "--prompt-cache-entries" when cpuCommand:
                    options.PromptCacheEntries = Integer();
                    if (options.PromptCacheEntries is < 1 or > 1024)
                        throw new ArgumentException("Use 1 to 1024 prompt cache entries.");
                    break;
                case "--prompt-cache-mib" when cpuCommand:
                    options.PromptCacheMiB = Integer();
                    if (options.PromptCacheMiB < 0)
                        throw new ArgumentException("Use a nonnegative prompt cache size in MiB.");
                    break;
                case "--prompt-cache" when cpuCommand:
                    options.PromptCacheTokens = Integer();
                    if (options.PromptCacheTokens < 0)
                        throw new ArgumentException("Use a nonnegative prompt cache size in tokens.");
                    break;
                case "--temperature" when generation: options.Sampling = sampling with { Temperature = Number() }; break;
                case "--top-k" when generation: options.Sampling = sampling with { TopK = Integer() }; break;
                case "--top-p" when generation: options.Sampling = sampling with { TopP = Number() }; break;
                case "--min-p" when generation: options.Sampling = sampling with { MinP = Number() }; break;
                case "--repeat-penalty" when generation: options.Sampling = sampling with { RepetitionPenalty = Number() }; break;
                case "--rng" when generation: options.Sampling = sampling with { Rng = Value() }; break;
                case "--seed" when generation: options.Sampling = sampling with { Seed = Integer() }; break;
                case "--chat" when options.Command == "run": options.Chat = true; break;
                case "--effort" when generation: options.Reasoning = options.Reasoning with { Effort = Value() }; break;
                case "--report" when options.Command == "bench": options.Report = Value(); break;
                case "--mtp" when options.Command == "bench": options.Mtp = true; break;
                case "--lookup" when options.Command is "run" or "bench": options.Lookup = true; break;
                case "--adaptive-lookup" when options.Command is "run" or "bench":
                    options.Lookup = options.AdaptiveLookup = true;
                    break;
                case "--draft-model" when options.Command == "bench": options.DraftModel = Value(); break;
                case "--draft-tokens" when options.Command is "run" or "bench": options.DraftTokens = LimitOf(Value()); break;
                case "--runs" when options.Command is "bench" or "tune":
                    options.Runs = Integer();
                    if (options.Runs is < 1 or > 1000)
                        throw new ArgumentException("Use 1 to 1000 timed runs.");
                    break;
                case "--threads" when cpuCommand:
                    threads = int.TryParse(Value(), out var n) ? n : throw new ArgumentException("Expected a CPU thread count.");
                    break;
                case "--kernel" when cpuCommand:
                    kernel = Value() switch
                    {
                        "auto" => CpuKernel.Auto,
                        "scalar" => CpuKernel.Scalar,
                        "neon" => CpuKernel.Neon,
                        "avx2" => CpuKernel.Avx2,
                        _ => throw new ArgumentException("Use --kernel auto, scalar, neon or avx2.")
                    };
                    break;
                case "--weights" when cpuCommand:
                    packed = Value() switch
                    {
                        "packed" => true,
                        "f32" => false,
                        _ => throw new ArgumentException("Use --weights packed or f32.")
                    };
                    break;
                case "--activations" when cpuCommand:
                    quantize = Value() switch
                    {
                        "f32" => false,
                        "q8" => true,
                        _ => throw new ArgumentException("Use --activations f32 or q8.")
                    };
                    break;
                case "--kv-cache" when cpuCommand:
                    kvPrecision = Value() switch
                    {
                        "f32" => KvPrecision.Float32,
                        "f16" => KvPrecision.Float16,
                        "q8" => KvPrecision.Q8,
                        _ => throw new ArgumentException("Use --kv-cache f32, f16 or q8.")
                    };
                    break;
                case "--stats" when options.Command == "run": options.Stats = true; break;
                case "--thinking" when generation:
                    var enabled = Value() switch
                    {
                        "on" => true,
                        "off" => false,
                        _ => throw new ArgumentException("Use --thinking on or off.")
                    };
                    options.Reasoning = options.Reasoning with { Enabled = enabled };
                    break;
                case "--format" when options.Command == "run":
                    options.AnswerFormat = Value();
                    options.Chat = true;
                    break;
                case "--json-schema" when options.Command == "run":
                    options.JsonSchema = Value();
                    options.Chat = true;
                    break;
                case "--constrain" when options.Command == "bench": options.Constrain = true; break;
                case "--fidelity" when options.Command == "bench": options.Fidelity = Value(); break;
                case "--tasks" when options.Command == "bench": options.Tasks = Value(); break;
                case "--profile" when options.Command == "bench": options.Profile = true; break;
                case "--metal-output" when options.Command == "bench": options.MetalOutput = true; break;
                case "--max-tokens" when options.Command is "run" or "bench" or "tune": options.Limit = LimitOf(Value()); break;
                case "--skip-layers" when options.Command is "plan" or "bench": options.Skip = Value(); break;
                case "--loop-layers" when options.Command is "plan" or "bench": options.Loop = Value(); break;
                case "--iterations" when options.Command is "plan" or "bench":
                    options.Iterations = int.TryParse(Value(), out var passes) && passes >= 2
                        ? passes : throw new ArgumentException("Use at least two iterations.");
                    break;
                case "--model-id" when options.Command == "serve": options.ModelId = Value(); break;
                case "--queue-size" when options.Command == "serve":
                    options.QueueSize = Integer();
                    if (options.QueueSize is < 0 or > 128)
                        throw new ArgumentException("Use --queue-size 0 to 128.");
                    break;
                case "--monitor" when options.Command is "serve" or "bench": options.Monitor = true; break;
                case "--json" when options.Command == "status": options.Json = true; break;
                case "--port" when options.Command is "serve" or "bench":
                    options.Port = int.TryParse(Value(), out var port) && port is >= 0 and <= 65535
                        ? port : throw new ArgumentException("Use a port between 0 and 65535.");
                    break;
                case "--remote" when options.Command is "run" or "status" or "top":
                    options.Remote = Value();
                    break;
                default: throw new ArgumentException($"Unsupported option {flag} for {options.Command}.");
            }
        }

        if (options.JsonSchema != null && (options.Remote != null || options.Thinking == true || options.AnswerFormat != null))
            throw new ArgumentException("Use --json-schema for direct local chat without --format.");
        if (moeHalf.HasValue)
        {
            if (options.Cuda is not { MoeBatch: > 0 })
                throw new ArgumentException("--cuda-moe-precision requires --cuda-moe-prefill.");
            options.Cuda = options.Cuda with { MoeHalf = moeHalf.Value };
        }
        if (options.Cuda is { } mode && (mode.MoeMinimum > mode.MoeBatch ||
            mode.MoeBatch > 0 && (!quantize || mode.KvTokens < mode.MoeBatch || mode.KvExperts || mode.PrefillBytes != 0 || mode.DeviceRouting)))
            throw new ArgumentException("Use --cuda-moe-prefill with Q8 activations, enough CUDA KV slots, no other expert staging or device routing and a minimum within the batch.");
        if (options.Cuda is { TensorPrefill: true } tensor && (tensor.KvTokens <= 128 || kvPrecision != KvPrecision.Float16 || batchSize < 16))
            throw new ArgumentException("--cuda-tensor-prefill requires --kv-cache f16, --cuda-kv > 128 and --batch-size >= 16.");
        if (options.Cuda is { FlashDecode: true, KvTokens: <= CudaBackend.SplitThreshold })
            throw new ArgumentException($"--cuda-flash requires --cuda-kv greater than {CudaBackend.SplitThreshold}.");
        if (tiledAttention && options.Cuda?.KvTokens > 0)
            throw new ArgumentException("--tiled-attention requires host attention. Remove --cuda-kv.");
        if (options.Cuda is { KvExperts: true } elastic && (elastic.KvTokens <= 0 || elastic.PrefillBytes != 0 || batchSize < PrefillPlan.MinimumUses))
            throw new ArgumentException("--cuda-kv-experts requires --cuda-kv, --batch-size >= 16 and no separate --cuda-prefill-mib.");
        if (options.Cuda is { AdaptivePrefill: true, PrefillBytes: 0 })
            throw new ArgumentException("--cuda-prefill-adaptive requires --cuda-prefill-mib.");
        if (options.Cuda is { PrefillBytes: > 0 } stage && (batchSize < 16 || stage.PrefillBytes >= stage.WeightLimit))
            throw new ArgumentException("Expert streaming requires --batch-size of at least 16 and space for permanent weights.");
        if (options.Tuned && (options.Remote != null || options.ExpertMap != null || options.MetalOutput ||
            options.DraftModel != null || options.Lookup || options.Cuda is { PrefillBytes: > 0 } or { DeviceRouting: true } || options.Skip != null || options.Loop != null || options.Cuda?.KvTokens > 0 ||
            seen.Overlaps(["--threads", "--batch-size", "--kernel", "--weights", "--kv-cache", "--tiled-attention"])))
            throw new ArgumentException("Use --tuned with the original local model and no manual CPU or KV settings except --activations.");
        if ((tuning || options.Tuned) && options.Cuda is { } gpu &&
            (gpu.WeightLimit == null || gpu.Placement is not (CudaPlacement.RoundRobin or CudaPlacement.Contiguous)))
            throw new ArgumentException("GPU tuning requires --cuda-mib and round-robin or contiguous placement.");
        if (options.Command == "pack" && (options.ExpertMap == null || options.Output == null ||
            !options.Output.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase)))
            throw new ArgumentException("Use pack MODEL --expert-map MAP --output NEW.gguf.");
        if (options.Command == "bench" && (options.Output != null || options.SelectLayers != null) &&
            (options.ExpertSweep == null || options.CompareMaps != null || options.SelectLayers is not > 0 ||
                options.Output == null || !options.Output.EndsWith(".json", StringComparison.OrdinalIgnoreCase)))
            throw new ArgumentException("Use --expert-sweep TEXTS --select-layers N --output NEW.json without --compare-maps.");
        if (options.Output != null && (File.Exists(options.Output) || options.Report != null &&
            Path.GetFullPath(options.Output).Equals(Path.GetFullPath(options.Report), StringComparison.OrdinalIgnoreCase)))
            throw new ArgumentException("Choose a new output file distinct from the report.");
        var cacheOption = seen.Overlaps(["--prompt-cache", "--prompt-cache-mib", "--prompt-cache-entries"]);
        if (seen.Contains("--prompt-cache") && options.PromptCacheMiB != null)
            throw new ArgumentException("Choose either --prompt-cache or --prompt-cache-mib.");
        if (options.CacheContinuations && (!options.AutoCache && options.PromptCacheTokens is not > 0 && options.PromptCacheMiB is not > 0 ||
            options.Command == "bench" && options.Tasks == null || options.Command == "run" && !options.Chat && options.Thinking == null))
            throw new ArgumentException("Use --cache-continuations with a positive prompt cache budget and chat, serve or task benchmarks.");
        if (seen.Contains("--prompt-cache-entries") && !seen.Contains("--prompt-cache") && options.PromptCacheMiB == null)
            throw new ArgumentException("Set a token or MiB budget with --prompt-cache-entries.");
        if (options.MeasureCosts != null && (options.Cuda == null || !packed || positional.Count != 1 ||
            seen.Except(["--measure-costs", "--cuda-mib", "--cuda-device", "--cuda", "--threads", "--kernel",
                "--activations", "--kv-cache", "--batch-size", "--expert-map", "--monitor", "--port"]).Any() ||
            File.Exists(options.MeasureCosts)))
            throw new ArgumentException("Use bench MODEL --cuda-mib N --measure-costs NEWFILE with packed CPU options.");
        if ((options.Cuda?.Placement == CudaPlacement.Cost) != (options.CudaCosts != null) ||
            options.CudaCosts != null && (options.CudaRoutes == null || !packed))
            throw new ArgumentException("Use --cuda-placement cost with --cuda-costs FILE, --cuda-routes FILE and packed weights.");
        if (options.Cuda?.Placement is (CudaPlacement.Frequency or CudaPlacement.Balanced) && options.CudaRoutes == null)
            throw new ArgumentException("Frequency and balanced placement require --cuda-routes FILE.");
        if (options.CudaRoutes != null && options.Cuda?.Placement is (CudaPlacement.RoundRobin or CudaPlacement.Contiguous))
            throw new ArgumentException("Use --cuda-routes with frequency, balanced, adaptive, rolling, smoothed, prefetch or cost placement.");
        if (options.EvalRoutes != null && options.Cuda?.WeightLimit == null)
            throw new ArgumentException("Use --eval-routes with an explicit --cuda-mib budget.");
        if (options.SaveRoutes != null && options.DraftModel != null)
            throw new ArgumentException("Draft benchmarks cannot record routing calibration.");
        if (options.SaveRoutes != null && options.Report != null &&
            Path.GetFullPath(options.SaveRoutes) == Path.GetFullPath(options.Report))
            throw new ArgumentException("Choose distinct files for --save-routes and --report.");
        if (options.Cuda != null && options.MetalOutput)
            throw new ArgumentException("Choose either CUDA or Metal.");
        if (options.Command == "bench" && seen.Contains("--port") && !options.Monitor)
            throw new ArgumentException("Use --monitor with --port when benchmarking.");
        if (options.Monitor && options.DraftModel != null)
            throw new ArgumentException("Draft benchmarks do not publish monitor snapshots.");
        if (options.ExpertMap != null && (options.Skip != null || options.Loop != null || options.DraftModel != null))
            throw new ArgumentException("Use --expert-map with the original layer schedule and no draft.");
        if (options.CompareMaps != null && (options.ExpertSweep == null || options.CompareMaps.Any(string.IsNullOrWhiteSpace)))
            throw new ArgumentException("Use --compare-maps MAP1,MAP2 with --expert-sweep and a held-out corpus.");
        if (options.ExpertSweep != null && (options.ExpertMap == null || positional.Count != 1 ||
            seen.Except(["--expert-sweep", "--select-layers", "--output", "--compare-maps", "--expert-map", "--report", "--threads", "--kernel",
                "--activations", "--kv-cache", "--tiled-attention", "--batch-size", "--monitor", "--port"]).Any()))
            throw new ArgumentException("Use bench MODEL --expert-map MAP --expert-sweep CORPUS with CPU options and optional --report.");
        if (options.Remote != null && (options.Cuda != null || options.ExpertMap != null || cacheOption ||
            seen.Overlaps(["--threads", "--kernel", "--weights", "--activations", "--kv-cache", "--tiled-attention", "--batch-size"])))
            throw new ArgumentException("Configure execution options on the server when using --remote.");
        if (options.AnswerFormat is { } format && (!NumericVocabulary.SupportsFormat(format) || options.Thinking == true || options.Remote != null))
            throw new ArgumentException("Use --format integer or time for direct local chat.");
        if (options.Constrain && (options.Tasks == null || options.Thinking != false))
            throw new ArgumentException("Use --constrain with --tasks and --effort none.");
        options.Sampling.Validate();
        var greedyDraft = options.Sampling.Temperature is null or 0 &&
            options.Sampling == new SamplingOptions(Temperature: options.Sampling.Temperature);
        if (options.Fidelity != null && (positional.Count > 1 ||
            seen.Except(["--fidelity", "--report", "--threads", "--kernel", "--weights", "--activations", "--kv-cache",
                "--batch-size", "--tiled-attention", "--cuda", "--cuda-mib", "--cuda-device", "--cuda-graphs",
                "--cuda-kv", "--cuda-kv-experts", "--cuda-flash", "--cuda-tensor-prefill", "--cuda-moe-prefill", "--cuda-moe-precision", "--cuda-moe-min", "--cuda-placement", "--cuda-routes",
                "--cuda-prefill-mib", "--cuda-prefill-adaptive", "--metal-output"]).Any()))
            throw new ArgumentException("Use --fidelity with a reference file and local execution settings only.");
        if (options.Mtp)
        {
            if (!greedyDraft || seen.Contains("--draft-tokens") && options.DraftTokens != 1 ||
                seen.Except(["--mtp", "--temperature", "--draft-tokens", "--threads", "--kernel", "--weights", "--activations",
                    "--kv-cache", "--max-tokens", "--runs", "--batch-size"]).Any())
                throw new ArgumentException("Use --mtp on a raw greedy CPU benchmark with one draft token.");
            options.DraftTokens = 1;
        }
        else if (options.Lookup)
        {
            if (!seen.Contains("--draft-tokens"))
                options.DraftTokens = 3;
            if (options.AdaptiveLookup && seen.Contains("--lookup") || options.Chat || options.Thinking != null ||
                options.Remote != null || options.DraftModel != null || options.DraftTokens > 7 || batchSize < 2 || options.Tasks != null || options.Profile ||
                options.Monitor || options.MetalOutput || options.Skip != null || options.Loop != null || cacheOption ||
                options.SaveRoutes != null || options.ExpertMap != null || !greedyDraft ||
                options.Cuda is
            {
                Placement: not (CudaPlacement.RoundRobin or CudaPlacement.Contiguous or
                    CudaPlacement.Frequency or CudaPlacement.Balanced)
            } or { FlashDecode: true } or
            { PrefillBytes: > 0 } or { DeviceRouting: true })
                throw new ArgumentException("Choose --lookup or --adaptive-lookup with raw greedy run or bench, fixed placement and 1 to 7 draft tokens.");
            if (options.Cuda != null)
                options.Cuda = options.Cuda with { Verification = true };
        }
        else if (options.DraftModel == null && seen.Contains("--draft-tokens"))
            throw new ArgumentException("--draft-tokens requires --draft-model, --lookup or --adaptive-lookup.");
        if (options.DraftModel != null && (cacheOption || options.Cuda != null || options.Tasks != null || options.Profile || options.MetalOutput ||
            options.Skip != null || options.Loop != null || !greedyDraft))
            throw new ArgumentException("Use --draft-model with a raw greedy CPU benchmark and unmodified layers.");
        if (options.Command == "bench" && options.Tasks == null && options.ExpertSweep == null && options.Fidelity == null && (options.Report != null || options.Thinking != null))
            throw new ArgumentException("Use --report with --tasks, --fidelity or --expert-sweep, and --effort with --tasks.");
        if (options.Tasks != null && (positional.Count > 1 || seen.Contains("--runs")))
            throw new ArgumentException("Use --tasks without a positional prompt or --runs.");
        if (options.Tasks != null && options.Profile && options.Cuda == null)
            throw new ArgumentException("Task profiling requires CUDA.");
        options.Chat |= options.Thinking != null;
        // A request with no explicit limit can shrink to fit after tokenizing
        // its history. Task comparisons require the same cap on every case.
        if (options.Tasks != null)
            options.Limit ??= TransformerModel.ChatLimit;
        options.Reasoning.Limit(options.Limit ?? TransformerModel.ChatLimit);
        options.Cpu = new CpuOptions(kernel, threads, packed, quantize, kvPrecision, batchSize, tiledAttention);
        if (options.MetalOutput && !packed)
            throw new ArgumentException("--metal-output requires packed Q8_0 vocabulary weights.");
        if (options.Command is "status" or "top")
            options.Remote ??= "http://127.0.0.1:8080/";
        var valid = options.Command switch
        {
            "run" or "bench" => positional.Count <= 2,
            "tune" => positional.Count is 1 or 2,
            "inspect" or "serve" or "plan" or "pack" => positional.Count == 1,
            _ => positional.Count == 0
        };
        if (!valid)
            throw new ArgumentException($"Unexpected number of arguments for {options.Command}.");
        options.Model = positional.ElementAtOrDefault(0);
        options.Prompt = positional.ElementAtOrDefault(1);
        return options;
    }
}
