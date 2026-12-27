using System.Security.Cryptography;
using System.Text.Json;

namespace Switchyard;

internal sealed partial class TransformerModel
{
    internal sealed record Promotion(int Layer, long AddedBytes, double Loss, double Improvement)
    {
        public double GainPerMiB => Improvement * 1048576 / AddedBytes;
    }

    internal static Promotion? BestPromotion(IEnumerable<Promotion> trials) =>
        trials.Where(t => t.AddedBytes > 0 && t.Improvement > 0)
            .OrderByDescending(t => t.GainPerMiB).ThenBy(t => t.Layer).FirstOrDefault();

    private sealed record SelectionRound(double StartLoss, List<Promotion> Trials, int? Winner);

    // Greedy forward selection. Each round re-evaluates every remaining
    // candidate in the context of the winners from all preceding rounds.
    private void SelectExperts(Gguf file, ExpertMap map, int[][] corpus, byte[] bytes, int positions,
        int limit, string output, Stream? report, BenchmarkMonitor? monitor)
    {
        var scratch = new LayerScratch();
        var selected = new List<int>();
        var rounds = new List<SelectionRound>();
        double Score() => ScorePrefixes(corpus, null, -1, 0, 0).Loss;
        var baseline = Score();
        var current = baseline;
        Console.WriteLine(FormattableString.Invariant($"Base          {positions} predictions · loss {baseline:F6} nats/token"));
        while (selected.Count < limit)
        {
            var trials = new List<Promotion>();
            foreach (var id in map.DonorLayers.Except(selected))
            {
                monitor?.Step($"selection round {selected.Count + 1}/{limit} · testing layer {id}");
                var layer = layers[id];
                scratch.Reset();
                var experts = LoadExperts(file.ExpertSource(id), id, Cpu.InterleaveRows, scratch);
                var extra = Storage(experts) - Storage(layer.Experts);
                if (extra <= 0)
                    throw new InvalidDataException($"Layer {id} must use more packed bytes in the donor.");
                try
                {
                    layers[id] = layer with { Experts = experts };
                    var loss = Score();
                    trials.Add(new Promotion(id, extra, loss, current - loss));
                }
                finally
                {
                    layers[id] = layer;
                }
            }
            var best = BestPromotion(trials);
            rounds.Add(new(current, trials, best?.Layer));
            if (best == null)
                break;
            // Winners own their storage. Later trials overwrite the scratch.
            var winner = best.Layer;
            layers[winner] = layers[winner] with { Experts = LoadExperts(file.ExpertSource(winner), winner, Cpu.InterleaveRows) };
            selected.Add(winner);
            current = best.Loss;
            Console.WriteLine(FormattableString.Invariant($"Promoted      {winner} · loss {current:F6} · +{best.AddedBytes / 1048576.0:F2} MiB"));
        }

        var result = map with { DonorLayers = [.. selected.Order()] };
        result.Save(output);
        Console.WriteLine($"Selection     {result.Id} · {selected.Count} layers · {output}");
        if (report != null)
            JsonSerializer.Serialize(report, new
            {
                version = 1,
                objective = "lossReductionPerMiB",
                map.BaseSha256,
                map.DonorSha256,
                candidates = map.DonorLayers,
                limit,
                positions,
                corpusSha256 = Convert.ToHexStringLower(SHA256.HashData(bytes)),
                cpu = Cpu.ToString(),
                baseLoss = baseline,
                loss = current,
                rounds,
                result.Id,
                result.DonorLayers
            }, new JsonSerializerOptions(JsonSerializerDefaults.Web) { WriteIndented = true });
    }
}
