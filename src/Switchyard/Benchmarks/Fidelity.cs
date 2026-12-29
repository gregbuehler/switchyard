using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace Switchyard;

// Offline diagnostics. Scores are computed against a fixed target stream,
// never against each engine's own continuation.
internal sealed class FidelityScores
{
    private int rows, matches, topFive, first, shared, groups, assignments;
    private double referenceLoss, loss, kl, maxKl, largestFlip;
    private int worstPosition;
    private readonly List<double> divergences = [];

    public void Add(int position, ReadOnlySpan<float> reference, ReadOnlySpan<float> actual, int target)
    {
        if (reference.Length != actual.Length || (uint)target >= actual.Length || actual.Length < 5)
            throw new InvalidDataException("Invalid vocabulary or target.");
        var scores = TransformerModel.CompareLogits(reference, actual, target);
        referenceLoss += TransformerModel.NextTokenLoss(reference, target);
        loss += scores.Loss;
        kl += scores.Kl;
        divergences.Add(scores.Kl);
        if (rows == 0 || scores.Kl > maxKl)
            (maxKl, worstPosition) = (scores.Kl, position);
        rows++;

        Span<int> a = stackalloc int[5], b = stackalloc int[5];
        Top(reference, a);
        Top(actual, b);
        if (a[0] == b[0])
            matches++;
        else
            largestFlip = Math.Max(largestFlip, (double)reference[a[0]] - reference[a[1]]);
        foreach (var id in a)
            if (b.Contains(id))
                topFive++;
    }

    // Stable ties, lowest token ID first.
    private static void Top(ReadOnlySpan<float> logits, Span<int> ids)
    {
        for (int i = 0; i < logits.Length; ++i)
        {
            int k = Math.Min(i, ids.Length);
            if (k == ids.Length && logits[i] <= logits[ids[^1]])
                continue;
            while (k > 0 && logits[i] > logits[ids[k - 1]])
            {
                if (k < ids.Length)
                    ids[k] = ids[k - 1];
                k--;
            }
            ids[k] = i;
        }
    }

    public void AddRoutes(ReadOnlySpan<int> reference, ReadOnlySpan<int> actual, int experts)
    {
        if (reference.IsEmpty || reference.Length != actual.Length)
            throw new InvalidDataException("Inconsistent expert counts.");
        groups++;
        assignments += reference.Length;
        if (reference[0] == actual[0])
            first++;
        for (var i = 0; i < reference.Length; i++)
        {
            if ((uint)reference[i] >= experts || (uint)actual[i] >= experts ||
                reference[..i].Contains(reference[i]) || actual[..i].Contains(actual[i]))
                throw new InvalidDataException("Missing, duplicate or out-of-range expert ID.");
            if (actual.Contains(reference[i]))
                shared++;
        }
    }

    public void Merge(FidelityScores window)
    {
        if (rows == 0 || window.maxKl > maxKl)
            (maxKl, worstPosition) = (window.maxKl, window.worstPosition);
        rows += window.rows;
        matches += window.matches;
        topFive += window.topFive;
        first += window.first;
        shared += window.shared;
        groups += window.groups;
        assignments += window.assignments;
        referenceLoss += window.referenceLoss;
        loss += window.loss;
        kl += window.kl;
        largestFlip = Math.Max(largestFlip, window.largestFlip);
        divergences.AddRange(window.divergences);
    }

    internal sealed record Metrics(int Rows, double ReferencePerplexity, double Perplexity, double DeltaNll,
        double MeanKl, double P95Kl, double MaxKl, int WorstPosition, double Top1, double Top5Overlap,
        double LargestDisagreementMargin, double? ExpertOverlap, double? FirstExpert);

    public Metrics Finish()
    {
        if (rows == 0)
            throw new InvalidDataException("No reference rows.");
        divergences.Sort();
        return new(rows, Math.Exp(referenceLoss / rows), Math.Exp(loss / rows), (loss - referenceLoss) / rows,
            kl / rows, divergences[(int)Math.Ceiling(0.95 * rows) - 1], maxKl, worstPosition,
            (double)matches / rows, topFive / (5.0 * rows), largestFlip,
            assignments == 0 ? null : (double)shared / assignments, groups == 0 ? null : (double)first / groups);
    }
}

internal sealed partial class TransformerModel
{
    internal void MeasureFidelity(string path, Options options)
    {
        if (options.Report != null && File.Exists(options.Report))
            throw new IOException("Fidelity report must be a new file.");
        using var reference = File.OpenRead(options.Fidelity!);
        using var model = File.OpenRead(path);
        var hash = Convert.ToHexStringLower(SHA256.HashData(model));
        var result = ReadFidelity(reference, hash);
        var report = new
        {
            version = 1,
            modelSha256 = hash,
            captureSha256 = result.Hash,
            cpu = Cpu.ToString(),
            cuda = options.Cuda?.Placement.ToString(),
            device = Cuda?.Stats,
            metal = Metal != null,
            windows = result.Windows,
            overall = result.Total
        };
        var json = JsonSerializer.Serialize(report, new JsonSerializerOptions(JsonSerializerDefaults.Web) { WriteIndented = true });
        if (options.Report != null)
        {
            using var output = File.Open(options.Report, FileMode.CreateNew, FileAccess.Write);
            output.Write(Encoding.UTF8.GetBytes(json));
        }
        Console.WriteLine(json);
    }

    internal (string Hash, Dictionary<int, FidelityScores.Metrics> Windows, FidelityScores.Metrics Total)
        ReadFidelity(Stream source, string hash)
    {
        // SYF1 is produced by tests/fidelity/reference.c. Check the
        // model identity and validate all token IDs before allocating KV.
        if (!BitConverter.IsLittleEndian)
            throw new NotSupportedException("Fidelity captures require a little-endian host.");
        if (!source.CanSeek)
            throw new NotSupportedException("Fidelity replay needs a seekable capture.");
        long origin = source.Position;
        using var digest = SHA256.Create();
        using var stream = new CryptoStream(source, digest, CryptoStreamMode.Read, leaveOpen: true);
        using var reader = new BinaryReader(stream);
        if (!reader.ReadBytes(4).AsSpan().SequenceEqual("SYF1"u8) ||
            !hash.Equals(Encoding.ASCII.GetString(reader.ReadBytes(64)), StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Expected a SYF1 capture for this GGUF.");
        int vocab = reader.ReadInt32(), depth = reader.ReadInt32(), ranks = reader.ReadInt32();
        int bytes = reader.ReadInt32(), tokens = reader.ReadInt32(), windows = reader.ReadInt32(), count = reader.ReadInt32();
        if (depth != layers.Length || ranks != expertsUsed || vocab != Tokenizer.Count ||
            bytes is < 1 or > 16777216 || tokens < 2 || windows < 1 || count < 1 ||
            (long)windows * count > ContextLength || (long)windows * count >= tokens)
            throw new InvalidDataException("Incompatible reference dimensions.");
        var text = new UTF8Encoding(false, true).GetString(reader.ReadBytes(bytes));
        var ids = Tokenizer.Encode(text);
        if (tokens != ids.Count)
            throw new InvalidDataException($"Token count mismatch, expected {tokens}, received {ids.Count}.");
        for (int i = 0; i < tokens; i++)
            if (reader.ReadInt32() != ids[i])
                throw new InvalidDataException($"Reference token mismatch at position {i}.");

        // The raw corpus can extend far beyond the final window. Read that
        // offset up front so a short comparison only reserves the KV it uses.
        long stride = checked(4L + 4L * count * (vocab + (long)depth * ranks));
        const int header = 4 + 64 + 7 * sizeof(int);
        long length = checked(origin + header + bytes + 4L * tokens + windows * stride);
        if (source.Length < length)
            throw new EndOfStreamException("Truncated reference capture.");
        if (source.Length != length)
            throw new InvalidDataException("Unexpected trailing reference data.");
        long resume = source.Position;
        source.Position = length - stride;
        Span<byte> final = stackalloc byte[4];
        source.ReadExactly(final);
        source.Position = resume;
        int last = BitConverter.ToInt32(final);
        if (last < 0 || last > Math.Min(ContextLength, tokens - 1) - count)
            throw new InvalidDataException("Invalid final window.");
        var state = new State(this, last + count);
        var routes = new int[checked(depth * ranks)];
        var expected = new int[routes.Length];
        var logits = new float[vocab];
        var total = new FidelityScores();
        var results = new Dictionary<int, FidelityScores.Metrics>();
        int pos = 0;
        void Observe(int layer, int position, ReadOnlySpan<ExpertChoice> choices)
        {
            for (int i = 0; i < choices.Length; i++)
                routes[layer * ranks + i] = choices[i].Id;
        }
        for (int w = 0; w < windows; w++)
        {
            int start = reader.ReadInt32();
            if (start < pos || start > last)
                throw new InvalidDataException("Overlapping or out-of-range reference window.");
            state.Prefill(ids, pos, start, default);
            var scores = new FidelityScores();
            OnRoute += Observe;
            try
            {
                for (pos = start; pos < start + count; pos++)
                {
                    stream.ReadExactly(MemoryMarshal.AsBytes(expected.AsSpan()));
                    stream.ReadExactly(MemoryMarshal.AsBytes(logits.AsSpan()));
                    Array.Fill(routes, -1);
                    Forward(state, ids[pos], pos, default);
                    ProjectLogits(state);
                    scores.Add(pos, logits, state.Logits, ids[pos + 1]);
                    for (int i = 0; i < routes.Length; i += ranks)
                    {
                        scores.AddRoutes(expected.AsSpan(i, ranks), routes.AsSpan(i, ranks), expertCount);
                    }
                }
            }
            finally { OnRoute -= Observe; }
            total.Merge(scores);
            results.Add(start, scores.Finish());
            Console.WriteLine($"Scored {count} positions starting at {start}");
        }
        if (stream.ReadByte() != -1)
            throw new InvalidDataException("Unexpected trailing reference data.");
        return (Convert.ToHexStringLower(digest.Hash!), results, total.Finish());
    }
}
