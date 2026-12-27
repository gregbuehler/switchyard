using System.Security.Cryptography;
using System.Text.Json;

namespace Switchyard;

// Offline layer trials never overlap. After restoring the reference layer,
// the next trial can overwrite the same packed buffers.
internal sealed class LayerScratch
{
    private readonly List<byte[]> buffers = [];
    private int index;
    public void Reset() => index = 0;
    public byte[] Next(int length)
    {
        if (index == buffers.Count)
            buffers.Add(GC.AllocateUninitializedArray<byte>(length));
        else if (buffers[index].Length != length)
            buffers[index] = GC.AllocateUninitializedArray<byte>(length);
        return buffers[index++];
    }
}

internal sealed partial class DenseModel
{
    // Only the offline CPU sweep owns this model. Each test substitutes
    // one complete layer, replays identical tokens with fresh KV and restores
    // the reference layer before the next test. No serving state is shared.
    private sealed record LayerScore(int Layer, long BytesSaved, double Loss, double DeltaLoss,
        double MeanKl, double OutputRmse, int ChangedTopK, int DownstreamGroups, int ChangedArgmax,
        int[] SelectionCounts, double[] RoutingWeightSums);

    private sealed record Observation(int[] Experts, float[] Output);
    private sealed record Reference(float[][] Logits, Observation[,]? Observations);
    private sealed record Comparison(string Id, int[] DonorLayers, double Loss, double DeltaLoss, double MeanKl, int ChangedArgmax);

    internal static void SweepExperts(Gguf file, Options options, BenchmarkMonitor? monitor)
    {
        var map = file.Map!;
        if (map.DonorLayers.Length == 0)
            throw new ArgumentException("Select at least one donor layer to sweep.");
        var bytes = File.ReadAllBytes(options.ExpertSweep!);
        var texts = JsonSerializer.Deserialize<string[]>(bytes);
        if (texts is not { Length: > 0 } || texts.Any(string.IsNullOrWhiteSpace))
            throw new InvalidDataException("Provide a JSON array of nonempty calibration texts.");
        var config = new DenseConfig(file);
        var candidates = options.CompareMaps?.Select(path => ExpertMap.Read(path, config.Depth)).ToArray();
        if (candidates != null && candidates.Any(m => m.BaseSha256 != map.BaseSha256 || m.DonorSha256 != map.DonorSha256
            || m.DonorLayers.Except(map.DonorLayers).Any()))
            throw new InvalidDataException("Compare maps must select a subset of the reference layers from the same pinned files.");
        var tokenizer = new QwenTokenizer(file);
        var corpus = texts.Select(s => tokenizer.Encode(s).ToArray()).ToArray();
        if (corpus.Any(ids => ids.Length < 2 || ids.Length > config.Context))
            throw new InvalidDataException("Each calibration text must have at least two tokens and fit the context.");
        if (options.SelectLayers > map.DonorLayers.Length)
            throw new ArgumentException("The layer limit exceeds the candidate count.");
        using var report = options.Report == null ? null : File.Open(options.Report, FileMode.CreateNew, FileAccess.Write);
        using var model = new DenseModel(file, null, options.Cpu, false, null, options.SelectLayers != null);
        monitor?.Attach(model);
        monitor?.Step(options.SelectLayers == null ? "scoring the reference" : "scoring the all-base model");

        int count = corpus.Sum(ids => ids.Length - 1);
        if (options.SelectLayers is int limit)
        {
            model.SelectExperts(file, map, corpus, bytes, count, limit, options.Output!, report, monitor);
            return;
        }
        var reference = new Reference(new float[count][], candidates == null ? new Observation[count, model.layers.Length] : null);
        var baseline = model.ScorePrefixes(corpus, reference, -1, 0, 0).Loss;
        Console.WriteLine(FormattableString.Invariant($"Reference     {count} next-token predictions · {baseline:F6} nats/token"));
        var scores = new List<LayerScore>();
        List<Comparison>? comparisons = null;
        if (candidates != null)
        {
            // Reuse the already verified files and keep only one set of expert
            // weights live. Recompute every prefix with an empty KV cache.
            comparisons = [];
            var current = map;
            foreach (var candidate in candidates.Prepend(map with { DonorLayers = [] }))
            {
                monitor?.Step($"comparing {comparisons.Count + 1}/{candidates.Length + 1} · {candidate.Id}");
                foreach (var id in map.DonorLayers)
                {
                    bool promote = candidate.DonorLayers.Contains(id);
                    if (promote == current.DonorLayers.Contains(id))
                        continue;
                    var source = promote ? file.ExpertSource(id) : file;
                    var replacement = model.LoadExperts(source, id, model.Cpu.InterleaveRows);
                    model.layers[id] = model.layers[id] with { Experts = replacement };
                }
                current = candidate;
                var row = model.ScorePrefixes(corpus, reference, -1, baseline, 0, compare: true);
                comparisons.Add(new(candidate.Id, [.. candidate.DonorLayers], row.Loss, row.DeltaLoss, row.MeanKl, row.ChangedArgmax));
                Console.WriteLine(FormattableString.Invariant(
                    $"Map {candidate.Id} · KL {row.MeanKl:F6} · loss {row.Loss:F6} · changed argmax {row.ChangedArgmax}/{count}"));
            }
        }
        else
        {
            var scratch = new LayerScratch();
            foreach (var id in map.DonorLayers)
            {
                monitor?.Step($"sensitivity {scores.Count + 1}/{map.DonorLayers.Length} · layer {id}");
                var layer = model.layers[id];
                scratch.Reset();
                var replacement = model.LoadExperts(file, id, model.Cpu.InterleaveRows, scratch);
                var saved = Storage(layer.Experts) - Storage(replacement);
                try
                {
                    model.layers[id] = layer with { Experts = replacement };
                    var score = model.ScorePrefixes(corpus, reference, id, baseline, saved);
                    scores.Add(score);
                    Console.WriteLine(FormattableString.Invariant(
                        $"Layer {id,3}     KL {score.MeanKl:F6} · loss change {score.DeltaLoss:+0.000000;-0.000000;0} · output RMSE {score.OutputRmse:F6} · changed top-k {score.ChangedTopK}/{score.DownstreamGroups} · saved {saved} bytes"));
                }
                finally
                {
                    model.layers[id] = layer;
                }
            }
        }
        if (report != null)
            JsonSerializer.Serialize(report, new
            {
                version = 1,
                map.Id,
                map.BaseSha256,
                map.DonorSha256,
                map.DonorLayers,
                corpusSha256 = Convert.ToHexStringLower(SHA256.HashData(bytes)),
                cpu = model.Cpu.ToString(),
                positions = count,
                referenceLoss = baseline,
                scores,
                comparisons
            }, new JsonSerializerOptions(JsonSerializerDefaults.Web) { WriteIndented = true });
    }

    private static long Storage(Expert[] experts) => experts.Sum(e =>
        (long)e.Gate.RawBytes.Length + e.Up.RawBytes.Length + e.Down.RawBytes.Length);

    private LayerScore ScorePrefixes(int[][] corpus, Reference? reference, int changedLayer, double baseline, long saved, bool compare = false)
    {
        int offset = 0, topK = 0, argmax = 0;
        var selections = new int[expertCount];
        var weights = new double[expertCount];
        double loss = 0, kl = 0, squared = 0;
        foreach (var ids in corpus)
        {
            var state = new State(this, ids.Length - 1) { ObserveExperts = reference?.Observations == null ? null : Observe };
            for (var start = 0; start < ids.Length - 1; start += Cpu.BatchSize)
            {
                var n = Math.Min(Cpu.BatchSize, ids.Length - start - 1);
                var block = state.ScoreBlock(ids.AsSpan(start, n), start, default);
                for (var t = 0; t < n; t++)
                {
                    var index = offset + start + t;
                    var logits = block[t];
                    if (reference == null)
                    {
                        loss += NextTokenLoss(logits, ids[start + t + 1]);
                        continue;
                    }
                    if (changedLayer < 0 && !compare)
                        reference.Logits[index] = logits.ToArray();
                    var scores = CompareLogits(reference.Logits[index], logits, ids[start + t + 1]);
                    loss += scores.Loss;
                    kl += scores.Kl;
                    if (scores.Changed)
                        argmax++;
                }
            }
            offset += ids.Length - 1;
        }

        return new LayerScore(changedLayer, saved, loss / offset, loss / offset - baseline, kl / offset,
            Math.Sqrt(squared / offset / width), topK, checked(offset * (layers.Length - changedLayer - 1)), argmax, selections, weights);

        void Observe(int layer, int position, Lane lane)
        {
            ref var old = ref reference!.Observations![offset + position, layer];
            if (changedLayer < 0)
                old = new Observation(lane.Choices.Select(c => c.Id).ToArray(), lane.Projected.ToArray());
            else if (layer == changedLayer)
            {
                // This layer sees the same prefix and router as the reference.
                foreach (var choice in lane.Choices)
                {
                    selections[choice.Id]++;
                    weights[choice.Id] += choice.Weight;
                }
                for (int j = 0; j < width; j++)
                {
                    double delta = lane.Projected[j] - old.Output[j];
                    squared += delta * delta;
                }
            }
            else if (layer > changedLayer)
            {
                foreach (var choice in lane.Choices)
                    if (!old.Experts.Contains(choice.Id))
                    {
                        topK++;
                        break;
                    }
            }
        }
    }

    // Forward selection needs no reference logits or KL accumulation.
    internal static double NextTokenLoss(ReadOnlySpan<float> logits, int next)
    {
        double max = float.NegativeInfinity;
        foreach (var value in logits)
            max = Math.Max(max, value);
        double sum = 0;
        foreach (var value in logits)
            sum += Math.Exp(value - max);
        var loss = Math.Log(sum) + max - logits[next];
        return double.IsFinite(loss) ? loss : throw new InvalidDataException("Non-finite calibration loss.");
    }

    // KL(reference || trial), using shifted logits to avoid overflow.
    internal static (double Loss, double Kl, bool Changed) CompareLogits(ReadOnlySpan<float> reference,
        ReadOnlySpan<float> trial, int next)
    {
        int a = 0, b = 0;
        for (var i = 1; i < trial.Length; i++)
        {
            if (reference[i] > reference[a]) a = i;
            if (trial[i] > trial[b]) b = i;
        }
        double maxA = reference[a], maxB = trial[b];
        double sumA = 0, sumB = 0, delta = 0;
        for (var i = 0; i < trial.Length; i++)
        {
            var x = reference[i] - maxA;
            var y = trial[i] - maxB;
            var p = Math.Exp(x);
            sumA += p;
            sumB += Math.Exp(y);
            delta += p * (x - y);
        }
        var loss = Math.Log(sumB) + maxB - trial[next];
        var kl = delta / sumA + Math.Log(sumB / sumA);
        if (!double.IsFinite(kl) || !double.IsFinite(loss))
            throw new InvalidDataException("Non-finite calibration scores.");
        return (loss, Math.Max(0, kl), a != b);
    }
}
