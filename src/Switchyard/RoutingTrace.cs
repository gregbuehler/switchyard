using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Switchyard;

// A trace contains aggregate assignments for active layers. Neither input IDs,
// routing order, router logits nor generated text enter the file.
internal sealed record RoutingTrace(int Version, string RouterDigest, int[] Layers,
    int ExpertCount, int TopK, long[][] Counts)
{
    private static readonly JsonSerializerOptions Json = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        AllowDuplicateProperties = false,
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow,
        RespectNullableAnnotations = true,
        RespectRequiredConstructorParameters = true,
        MaxDepth = 6
    };

    [JsonIgnore]
    public long Selections => Counts.Sum(row => row.Sum());

    public void Observe(int layer, int position, ReadOnlySpan<ExpertChoice> choices)
    {
        var row = Counts[Array.BinarySearch(Layers, layer)];
        foreach (var choice in choices)
            checked { row[choice.Id]++; }
    }

    public static RoutingTrace Create(Gguf file, ModelConfig config, LayerPlan plan)
    {
        if (config.ExpertCount == 0)
            throw new ArgumentException("Routing traces require an MoE model.");
        if (plan.Repeat != null)
            throw new ArgumentException("Use routing traces without layer repetition.");

        // Router identity can be verified without reading the routed experts.
        // Full GGUF integrity requires a separate artifact check.
        using var digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        digest.AppendData(JsonSerializer.SerializeToUtf8Bytes(new
        {
            architecture = config.Architecture.Id,
            config.Depth,
            config.Width,
            config.Hidden,
            config.ExpertCount,
            config.ExpertsUsed,
            plan.Layers
        }));
        foreach (var id in plan.Layers)
        {
            var spec = config.Layer(id).Router!.Value;
            var router = file.ReadTensor(spec.Name, spec.Columns, spec.Rows);
            digest.AppendData(MemoryMarshal.AsBytes(router.AsSpan()));
        }
        return new RoutingTrace(1, Convert.ToHexString(digest.GetHashAndReset()), plan.Layers,
            config.ExpertCount, config.ExpertsUsed, plan.Layers.Select(_ => new long[config.ExpertCount]).ToArray());
    }

    public void CheckLayout(int[] layerIds, int expertCount)
    {
        if (ExpertCount != expertCount || Layers == null || !Layers.SequenceEqual(layerIds) ||
            Counts == null || Counts.Length != layerIds.Length || Counts.Any(row => row == null || row.Length != expertCount))
            throw new InvalidDataException("Routing trace layers or expert dimensions do not match this plan.");
    }

    private void CheckCounts()
    {
        if (Version != 1 || ExpertCount < 1 || TopK < 1 || TopK > ExpertCount || Layers.Length == 0)
            throw new InvalidDataException("Unsupported routing trace format.");
        CheckLayout(Layers, ExpertCount);
        long? expected = null;
        long total = 0;
        foreach (var row in Counts)
        {
            long sum = 0;
            foreach (var count in row)
            {
                if (count < 0 || count > long.MaxValue - sum)
                    throw new InvalidDataException("Invalid routing count.");
                sum += count;
            }
            expected ??= sum;
            if (sum == 0 || sum > long.MaxValue - total || sum != expected || sum % TopK != 0 ||
                row.Any(count => count > sum / TopK))
                throw new InvalidDataException("Expected complete, nonempty routing counts for every layer.");
            total += sum;
        }
    }

    public RoutingTrace Load(string path)
    {
        using var input = File.OpenRead(path);
        if (input.Length > 4096L + Layers.Length * (64L + 32L * ExpertCount))
            throw new InvalidDataException("Routing trace exceeds the expected size for this model.");
        var trace = JsonSerializer.Deserialize<RoutingTrace>(input, Json) ??
            throw new InvalidDataException("Empty routing trace.");
        if (trace.Version != Version || trace.RouterDigest != RouterDigest || trace.TopK != TopK)
            throw new InvalidDataException("Incompatible routing trace version, router weights or active expert count.");
        trace.CheckLayout(Layers, ExpertCount);
        trace.CheckCounts();
        return trace;
    }

    public void Save(string path)
    {
        CheckCounts();
        using var output = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None);
        JsonSerializer.Serialize(output, this, Json);
    }

    // Resolve against the actual model before loading all weights or touching CUDA.
    public static (CudaOptions? Cuda, RoutingTrace? Capture, RoutingTrace? Evaluation) Configure(
        Options options, Gguf file, ModelConfig config, LayerPlan plan)
    {
        var cuda = options.Cuda;
        if (config.ExpertCount == 0 && cuda != null && cuda.Placement != CudaPlacement.RoundRobin)
            throw new ArgumentException("Expert placement requires an MoE model.");
        if (options.SaveRoutes == null && options.CudaRoutes == null && options.EvalRoutes == null)
            return (cuda, null, null);

        var identity = Create(file, config, plan);
        if (options.CudaRoutes != null)
            cuda = cuda! with { Calibration = identity.Load(options.CudaRoutes) };
        if (options.CudaCosts != null)
        {
            var costs = ExpertCosts.Load(options.CudaCosts);
            cuda = cuda! with { SavingsUs = costs.Resolve(file, identity, options.Cpu, cuda!.Device), MeasuredDevice = costs.Device };
        }
        if (options.SaveRoutes != null && File.Exists(options.SaveRoutes))
            throw new IOException("The routing output already exists. Choose a new --save-routes file.");
        return (cuda, options.SaveRoutes == null ? null : identity,
            options.EvalRoutes == null ? null : identity.Load(options.EvalRoutes));
    }
}

// Each session gets a fresh tracker seeded with the model's previous scores.
// Only completed requests update placement.
internal sealed class AdaptiveRouting
{
    private const long Scale = 1_000_000;
    private readonly RoutingTrace current;
    private RoutingTrace? scores;

    public AdaptiveRouting(int[] layerIds, int expertCount, RoutingTrace? seed = null)
    {
        seed?.CheckLayout(layerIds, expertCount);
        current = new RoutingTrace(0, "", layerIds, expertCount, 0,
            layerIds.Select(_ => new long[expertCount]).ToArray());
        if (seed != null)
            scores = seed.Version == 0 ? seed : Blend(seed.Counts, null);
    }

    public void Observe(int layer, int position, ReadOnlySpan<ExpertChoice> choices) =>
        current.Observe(layer, position, choices);

    public RoutingTrace? EndRequest(bool completed = true)
    {
        try
        {
            // A complete prefix hit with one output token may have no routes.
            if (!completed || current.Selections == 0)
                return null;
            scores = Blend(current.Counts, scores);
            return scores;
        }
        finally
        {
            foreach (var row in current.Counts)
                Array.Clear(row);
        }
    }

    // Give a new request half the weight regardless of its prompt length.
    // Version zero is an in-memory score vector and cannot be loaded as a trace.
    private RoutingTrace Blend(long[][] counts, RoutingTrace? previous)
    {
        var next = new long[counts.Length][];
        for (var i = 0; i < counts.Length; i++)
        {
            var sum = counts[i].Sum();
            var row = next[i] = new long[counts[i].Length];
            for (var id = 0; id < row.Length; id++)
            {
                var score = sum == 0 ? 0 : (long)((decimal)counts[i][id] * Scale / sum);
                row[id] = previous == null ? score : (score + previous.Counts[i][id]) / 2;
            }
        }
        return current with { Counts = next };
    }
}
