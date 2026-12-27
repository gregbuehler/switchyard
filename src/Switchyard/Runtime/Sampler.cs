namespace Switchyard;

internal readonly record struct SamplingDefaults(double Temperature, int TopK, double TopP);

// A null option inherits the profile for this request. Explicit zero temperature
// always selects the maximum logit, including when filters are configured.
internal sealed record SamplingOptions(double? Temperature = null, int? TopK = null,
    double? TopP = null, double? MinP = null, double RepetitionPenalty = 1, int? Seed = null, string? Rng = null)
{
    public void Validate()
    {
        if (Rng is not (null or "dotnet" or "mt19937"))
            throw new ArgumentException("Expected rng to be dotnet or mt19937.", "rng");
        if (Temperature is double t && !(t >= 0 && t <= 2))
            throw new ArgumentException("Expected temperature in [0, 2].", "temperature");
        if (TopK is < 0)
            throw new ArgumentException("Expected nonnegative top_k.", "top_k");
        if (TopP is double p && !(p > 0 && p <= 1))
            throw new ArgumentException("Expected top_p in (0, 1].", "top_p");
        if (MinP is double m && !(m >= 0 && m <= 1))
            throw new ArgumentException("Expected min_p in [0, 1].", "min_p");
        if (!(RepetitionPenalty > 0 && double.IsFinite(RepetitionPenalty)))
            throw new ArgumentException("Expected a finite positive repetition_penalty.", "repetition_penalty");
    }

    public Sampling Resolve(SamplingDefaults? defaults = null)
    {
        Validate();
        var raw = TopK > 0 || TopP < 1 || MinP > 0 ? 1 : 0;
        return new Sampling(Temperature ?? defaults?.Temperature ?? raw,
            TopK ?? defaults?.TopK ?? 0, TopP ?? defaults?.TopP ?? 1,
            MinP ?? 0, RepetitionPenalty, Seed, Rng ?? "dotnet");
    }
}

internal sealed record Sampling(double Temperature, int TopK, double TopP, double MinP, double RepetitionPenalty, int? Seed, string Rng = "dotnet")
{
    public static readonly Sampling Greedy = new(0, 0, 1, 0, 1, null);
    public override string ToString() => Temperature == 0 && RepetitionPenalty == 1 ? "greedy" :
        FormattableString.Invariant($"temperature {Temperature} · top-k {TopK} · top-p {TopP} · min-p {MinP} · repeat {RepetitionPenalty} · seed {Seed?.ToString() ?? "random"} · {Rng}");
}

internal sealed class Sampler
{
    private readonly Sampling settings;
    private readonly Func<double>? random;
    private readonly bool[]? seen;
    private readonly (double Score, int Id)[] candidates;
    private readonly PriorityQueue<int, (double Score, int Tie)>? best;

    public Sampler(Sampling settings, int vocabulary, IReadOnlyList<int> prompt)
    {
        this.settings = settings;
        if (settings.RepetitionPenalty != 1)
        {
            seen = new bool[vocabulary];
            foreach (var id in prompt)
                seen[id] = true;
        }

        candidates = [];
        if (settings.Temperature == 0 || settings.TopK == 1)
            return;
        random = settings.Rng == "mt19937"
            ? new Mt19937(settings.Seed ?? Random.Shared.Next()).NextDouble
            : (settings.Seed is int seed ? new Random(seed) : Random.Shared).NextDouble;
        if (settings.TopK > 0 && settings.TopK < vocabulary)
        {
            best = new(settings.TopK);
            candidates = new (double, int)[settings.TopK];
        }
        else
            candidates = new (double, int)[vocabulary];
    }

    public int Next(ReadOnlySpan<float> logits)
    {
        var token = random == null ? ArgMax(logits) : Draw(logits);
        Observe(token);
        return token;
    }

    public void Observe(int token)
    {
        if (seen != null)
            seen[token] = true;
    }

    private double Score(int id, double logit)
    {
        if (seen == null || !seen[id] || double.IsNegativeInfinity(logit))
            return logit;
        var adjusted = logit >= 0 ? logit / settings.RepetitionPenalty : logit * settings.RepetitionPenalty;
        return Math.Clamp(adjusted, double.MinValue, double.MaxValue);
    }

    private int ArgMax(ReadOnlySpan<float> logits)
    {
        var token = 0;
        if (seen == null)
        {
            for (var i = 1; i < logits.Length; i++)
                if (logits[i] > logits[token])
                    token = i;
            return token;
        }

        var maximum = Score(0, logits[0]);
        for (var i = 1; i < logits.Length; i++)
        {
            var score = Score(i, logits[i]);
            if (score > maximum)
                (maximum, token) = (score, i);
        }
        return token;
    }

    private int Select(ReadOnlySpan<float> logits, out double maximum)
    {
        var count = 0;
        maximum = double.NegativeInfinity;
        for (var i = 0; i < logits.Length; i++)
        {
            var score = Score(i, logits[i]);
            if (!double.IsFinite(score))
                continue;
            if (score > maximum)
                maximum = score;
            if (best == null)
                candidates[count++] = (score, i);
            else if (best.Count < candidates.Length)
                best.Enqueue(i, (score, -i));
            else if (best.TryPeek(out _, out var worst) && score > worst.Score)
                best.DequeueEnqueue(i, (score, -i));
        }
        if (best == null)
        {
            // Sampling the full vocabulary needs no ranking without a nucleus cutoff.
            if (settings.TopP < 1)
                candidates.AsSpan(0, count).Sort(static (a, b) =>
                    a.Score == b.Score ? a.Id.CompareTo(b.Id) : b.Score.CompareTo(a.Score));
            return count;
        }

        // Pop the worst first, breaking ties in favor of lower token IDs.
        count = best.Count;
        while (best.TryDequeue(out var id, out var priority))
            candidates[best.Count] = (priority.Score, id);
        return count;
    }

    private int Draw(ReadOnlySpan<float> logits)
    {
        var selected = Select(logits, out var maximum);
        if (selected == 0)
            throw new InvalidDataException("No finite token logits.");
        var total = 0.0;
        var count = 0;
        for (var i = 0; i < selected; i++)
        {
            var weight = Math.Exp((candidates[i].Score - maximum) / settings.Temperature);
            if (weight < settings.MinP || weight == 0)
                continue;
            total += weight;
            candidates[count++] = (total, candidates[i].Id);
        }

        var threshold = settings.TopP * total;
        while (count > 1 && candidates[count - 2].Score >= threshold)
            count--;
        var draw = random!() * candidates[count - 1].Score;
        for (var i = 0; i < count - 1; i++)
            if (draw < candidates[i].Score)
                return candidates[i].Id;
        return candidates[count - 1].Id;
    }
}
