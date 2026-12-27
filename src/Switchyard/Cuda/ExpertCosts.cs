using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Switchyard;

// Times cover a complete single-token group of top-k experts including
// scheduling, reduction and (on CUDA) transfers and synchronization.
internal sealed record ExpertCost(uint Gate, uint Up, uint Down, double CpuUs, double GpuUs);

internal sealed record ExpertCosts(int Version, string RouterDigest, int TopK, string Cpu, string Device,
    int Ordinal, ExpertCost[] Formats)
{
    private static readonly JsonSerializerOptions Json = new(JsonSerializerDefaults.Web)
    {
        AllowDuplicateProperties = false,
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow,
        RespectNullableAnnotations = true,
        RespectRequiredConstructorParameters = true,
        WriteIndented = true
    };

    public void Save(string path)
    {
        using var stream = new FileStream(path, FileMode.CreateNew, FileAccess.Write);
        JsonSerializer.Serialize(stream, this, Json);
    }

    public static ExpertCosts Load(string path)
    {
        using var stream = File.OpenRead(path);
        return JsonSerializer.Deserialize<ExpertCosts>(stream, Json) ?? throw new InvalidDataException("Missing expert costs.");
    }

    public double[] Resolve(Gguf file, RoutingTrace trace, CpuOptions options, int ordinal)
    {
        if (Version != 1 || RouterDigest != trace.RouterDigest || TopK != trace.TopK ||
            Cpu != options.ToString() || Ordinal != ordinal || string.IsNullOrWhiteSpace(Device) || !options.Packed)
            throw new InvalidDataException("Cost profile differs from the model, CPU configuration or CUDA device ordinal.");
        var savings = new Dictionary<(uint, uint, uint), double>();
        foreach (var row in Formats)
        {
            if (row == null || !double.IsFinite(row.CpuUs) || !double.IsFinite(row.GpuUs) ||
                row.CpuUs <= 0 || row.GpuUs <= 0 || !savings.TryAdd((row.Gate, row.Up, row.Down),
                    Math.Max(0, row.CpuUs - row.GpuUs) / TopK))
                throw new InvalidDataException("Expected unique expert formats with finite positive timings.");
        }
        return trace.Layers.Select(id =>
        {
            var source = file.ExpertSource(id);
            var ff = source.Config.Layer(id).FeedForward;
            uint Type(MatrixSpec spec) => source.TensorType(spec.Name);
            return savings.TryGetValue((Type(ff.Gate), Type(ff.Up), Type(ff.Down)), out var value)
                ? value : throw new InvalidDataException($"Missing measured format for layer {id}.");
        }).ToArray();
    }
}

internal sealed partial class TransformerModel
{
    public void MeasureExpertCosts(RoutingTrace trace, int ordinal, string path, BenchmarkMonitor? monitor)
    {
        var state = new State(this, 1);
        Lane[] tokens = [state];
        for (var i = 0; i < state.Normalized.Length; i++)
            state.Normalized[i] = MathF.Sin(i * 0.17f);
        var costs = new List<ExpertCost>();
        foreach (var group in layers.GroupBy(layer =>
        {
            var e = layer.Experts[0];
            return (Gate: e.Gate.Type, Up: e.Up.Type, Down: e.Down.Type);
        }))
        {
            var key = group.Key;
            monitor?.Step($"timing expert format {key.Gate}/{key.Up}/{key.Down}");
            var layer = group.FirstOrDefault(l => l.Experts.Count(e => e.Resident) >= expertsUsed &&
                l.Experts.Count(e => !e.Resident) >= expertsUsed)
                ?? throw new ArgumentException($"Need a layer with at least {expertsUsed} GPU and {expertsUsed} CPU experts for {key}. Adjust --cuda-mib.");
            int[] Ids(bool gpu) => Enumerable.Range(0, expertCount).Where(i => layer.Experts[i].Resident == gpu).ToArray();
            var host = Ids(false);
            var device = Ids(true);
            double Sample(int[] ids, int round)
            {
                Array.Clear(state.RouterScores);
                for (int i = 0; i < expertsUsed; i++)
                    state.RouterScores[ids[(round * expertsUsed + i) % ids.Length]] = 1;
                long start = Stopwatch.GetTimestamp();
                state.EvaluateExperts(layer, tokens, 0, default);
                return Stopwatch.GetElapsedTime(start).TotalMicroseconds;
            }
            var cpu = new List<double>();
            var gpu = new List<double>();
            for (int i = 0; i < 41; i++)
            {
                var a = Sample(host, i);
                var b = Sample(device, i);
                if (i >= 10)
                {
                    cpu.Add(a);
                    gpu.Add(b);
                }
            }
            var cost = new ExpertCost(key.Gate, key.Up, key.Down, cpu.Order().ElementAt(15), gpu.Order().ElementAt(15));
            costs.Add(cost);
            Console.WriteLine(FormattableString.Invariant($"Format {key} · {expertsUsed} experts · CPU {cost.CpuUs:F1} µs · CUDA {cost.GpuUs:F1} µs"));
        }
        new ExpertCosts(1, trace.RouterDigest, expertsUsed, Cpu.ToString(), Cuda!.Name, ordinal, [.. costs]).Save(path);
    }
}
