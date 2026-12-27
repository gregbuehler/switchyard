namespace Switchyard;

internal sealed class Options
{
    public const string Help = """
        Switchyard · local GGUF inference
          switchyard list
          switchyard inspect <model>
          switchyard run [model] [prompt] [--max-tokens N] [--stats] [--remote name-or-URL]
          switchyard plan <model> [layer options]
          switchyard bench [model] [prompt] [--max-tokens N] [--profile] [--metal-output] [layer options]
          switchyard serve <model> [--model-id ID] [--port PORT] [--monitor]
          switchyard remote add <name> <URL> | list | remove <name>
          switchyard status [--remote name-or-URL] [--json]
          switchyard top [--remote name-or-URL]
          switchyard <model.gguf> <prompt> [max-new-tokens]

        Use a GGUF path or a name from ./models. Run without a prompt to type
        independent prompts or read stdin. Greedy decoding defaults to 24 tokens.
        Bench defaults to Qwen3-0.6B-Q8_0 in ./models. See README for the download.
        For local Qwen3 single-turn chat use run --thinking on|off.
        Compare both modes with bench --tasks cases.json. Both options default
        to a shared limit of 256 tokens for thinking and the final answer.
        The service listens on 127.0.0.1:8080 by default. Use a service root URL.
        CPU options for local run, serve, plan and bench
          --threads N                      maximum workers (default up to 4)
          --kernel auto|scalar|neon|avx2    default auto
          --weights packed|f32              keep Q8_0 packed by default
          --activations f32|q8              Q8 is approximate and requires packed weights
          --kv-cache f32|f16                store prior keys and values in FP32 (default) or FP16
        Experimental layer options for plan and bench only, numbered from zero
          --skip-layers 1,3    or    --loop-layers 1-3 [--iterations 2]
        """;

    public string Command { get; private init; } = "";
    public string? Model { get; private set; }
    public string? Prompt { get; private set; }
    public string? ModelId { get; private set; }
    public int? Limit { get; private set; }
    public int Port { get; private set; } = 8080;
    public string? Remote { get; private set; }
    public bool Stats { get; private set; }
    public bool Profile { get; private set; }
    public bool? Thinking { get; private set; }
    public string? Tasks { get; private set; }
    public bool MetalOutput { get; private set; }
    public bool Monitor { get; private set; }
    public bool Json { get; private set; }
    public string? Skip { get; private set; }
    public string? Loop { get; private set; }
    public int? Iterations { get; private set; }
    public CpuOptions Cpu { get; private set; } = Defaults;
    private static readonly CpuOptions Defaults = new();

    public static Options Parse(string[] args)
    {
        static int LimitOf(string value) => int.TryParse(value, out var n) && n > 0
            ? n : throw new ArgumentException("The token limit must be a positive integer.");

        if (args[0] is not ("run" or "list" or "inspect" or "serve" or "status" or "top" or "bench" or "plan"))
        {
            if (args.Length is < 2 or > 3 || args[0].StartsWith('-'))
                throw new ArgumentException("Unknown command or missing prompt.");
            return new Options
            {
                Command = "legacy",
                Model = args[0],
                Prompt = args[1],
                Limit = args.Length == 3 ? LimitOf(args[2]) : DenseModel.DefaultLimit
            };
        }

        var options = new Options { Command = args[0] };
        var positional = new List<string>();
        int? threads = null;
        var kernel = CpuKernel.Auto;
        var packed = true;
        var quantize = false;
        var halfCache = false;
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

            switch (flag)
            {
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
                    halfCache = Value() switch
                    {
                        "f32" => false,
                        "f16" => true,
                        _ => throw new ArgumentException("Use --kv-cache f32 or f16.")
                    };
                    break;
                case "--stats" when options.Command == "run": options.Stats = true; break;
                case "--thinking" when options.Command == "run":
                    options.Thinking = Value() switch
                    {
                        "on" => true,
                        "off" => false,
                        _ => throw new ArgumentException("Use --thinking on or off.")
                    };
                    break;
                case "--tasks" when options.Command == "bench": options.Tasks = Value(); break;
                case "--profile" when options.Command == "bench": options.Profile = true; break;
                case "--metal-output" when options.Command == "bench": options.MetalOutput = true; break;
                case "--max-tokens" when options.Command is "run" or "bench": options.Limit = LimitOf(Value()); break;
                case "--skip-layers" when options.Command is "plan" or "bench": options.Skip = Value(); break;
                case "--loop-layers" when options.Command is "plan" or "bench": options.Loop = Value(); break;
                case "--iterations" when options.Command is "plan" or "bench":
                    options.Iterations = int.TryParse(Value(), out var passes) && passes >= 2
                        ? passes : throw new ArgumentException("Use at least two iterations.");
                    break;
                case "--model-id" when options.Command == "serve": options.ModelId = Value(); break;
                case "--monitor" when options.Command == "serve": options.Monitor = true; break;
                case "--json" when options.Command == "status": options.Json = true; break;
                case "--port" when options.Command == "serve":
                    options.Port = int.TryParse(Value(), out var port) && port is >= 0 and <= 65535
                        ? port : throw new ArgumentException("Use a port between 0 and 65535.");
                    break;
                case "--remote" when options.Command is "run" or "status" or "top":
                    options.Remote = Value();
                    break;
                default: throw new ArgumentException($"Unsupported option {flag} for {options.Command}.");
            }
        }

        if (options.Remote != null && seen.Overlaps(["--threads", "--kernel", "--weights", "--activations", "--kv-cache"]))
            throw new ArgumentException("Configure CPU options on the server when using --remote.");
        if (options.Thinking != null && options.Remote != null)
            throw new ArgumentException("--thinking is only supported for local Qwen3 runs.");
        if (options.Tasks != null && (positional.Count > 1 || options.Profile))
            throw new ArgumentException("Use --tasks without a positional prompt or --profile.");
        if (options.Thinking != null || options.Tasks != null)
            options.Limit ??= 256;
        options.Cpu = new CpuOptions(kernel, threads, packed, quantize, halfCache);
        if (options.MetalOutput && !packed)
            throw new ArgumentException("--metal-output requires packed Q8_0 vocabulary weights.");
        if (options.Command is "status" or "top")
            options.Remote ??= "http://127.0.0.1:8080/";
        var valid = options.Command switch
        {
            "run" or "bench" => positional.Count <= 2,
            "inspect" or "serve" or "plan" => positional.Count == 1,
            _ => positional.Count == 0
        };
        if (!valid)
            throw new ArgumentException($"Unexpected number of arguments for {options.Command}.");
        options.Model = positional.ElementAtOrDefault(0);
        if (options.Command == "bench")
            options.Model ??= "Qwen3-0.6B-Q8_0";
        options.Prompt = positional.ElementAtOrDefault(1);
        return options;
    }
}
