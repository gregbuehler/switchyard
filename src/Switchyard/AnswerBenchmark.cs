using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace Switchyard;

internal static class AnswerBenchmark
{
    internal sealed record Case(string Prompt, string? Expected = null, string[]? Matches = null, string[]? Rejects = null);
    internal readonly record struct Result(string Status, int Prompt, int Generated, int Thinking,
        double? FirstAnswerMs, double TotalMs, int Answer = 0, double FirstTokenMs = 0, bool Capped = false);

    public static void Run(DenseModel model, string name, Options options, double loadMs)
    {
        var cases = Parse(File.ReadAllText(options.Tasks!));
        var limit = options.Limit!.Value;
        var sampling = options.Sampling with { Seed = options.Sampling.Seed ?? 42 };
        bool[] modes = options.Thinking is bool mode ? [mode] : [false, true];
        var results = modes.ToDictionary(enabled => enabled, _ => new List<Result>());
        Reasoning Mode(bool enabled) => options.Thinking == null ? new Reasoning(enabled) : options.Reasoning;
        using var report = options.Report == null ? null : new FileStream(options.Report, FileMode.CreateNew, FileAccess.Write);
        Console.WriteLine($"Tasks         {cases.Length} tasks · {limit} generated tokens per attempt");
        foreach (var enabled in modes)
        {
            Console.WriteLine($"Thinking {(enabled ? "on " : "off")}  {sampling.Resolve(enabled)}");
            if (Mode(enabled).Limit(limit) is int cap)
                Console.WriteLine($"Effort        {options.Reasoning.Effort} · {cap} thinking tokens maximum");
            Measure(model, new Case("Reply with OK.", "OK"), Mode(enabled), Math.Min(limit, 8), sampling);
        }

        // Alternate which mode goes first. Keep tests out of the prompt and
        // record only counters and verdicts, never model text or reasoning.
        for (var i = 0; i < cases.Length; i++)
        {
            for (var pass = 0; pass < modes.Length; pass++)
            {
                var enabled = modes[(i + pass) % modes.Length];
                var item = Measure(model, cases[i], Mode(enabled), limit, sampling);
                results[enabled].Add(item);
                var first = item.FirstAnswerMs is double ms
                    ? FormattableString.Invariant($"{ms:F1} ms first answer") : "no answer text";
                Console.WriteLine(FormattableString.Invariant(
                    $"Task {i + 1} · thinking {(enabled ? "on" : "off")} · {item.Status} · {item.Prompt} prompt · {item.Generated} generated · {item.Thinking} thinking · {item.Answer} answer · {first} · {item.TotalMs:F1} ms total"));
            }
        }
        foreach (var (enabled, attempts) in results)
            Console.WriteLine($"Thinking {(enabled ? "on " : "off")}  {Summary(attempts)}");
        var peakBytes = PeakBytes();
        Console.WriteLine(peakBytes > 0 ? $"Peak RSS      {peakBytes / 1048576.0:F1} MiB" : "Peak RSS      unavailable");
        if (report != null)
        {
            JsonSerializer.Serialize(report, new
            {
                model = name,
                tasks = Path.GetFileName(options.Tasks),
                limit,
                cpu = model.Cpu.ToString(),
                metalOutput = model.Metal?.Device,
                options.Skip,
                options.Loop,
                options.Iterations,
                loadMs,
                peakBytes,
                modes = modes.Select(enabled => new
                {
                    thinking = enabled,
                    effort = Mode(enabled).Effort,
                    thinkingLimit = Mode(enabled).Limit(limit),
                    sampling = sampling.Resolve(enabled),
                    metrics = Metrics(results[enabled]),
                    attempts = results[enabled]
                })
            }, new JsonSerializerOptions(JsonSerializerDefaults.Web) { WriteIndented = true });
        }
    }

    // Process.PeakWorkingSet64 returns zero on macOS. Darwin's 64-bit rusage
    // starts with two timeval records followed by 14 longs. ru_maxrss is bytes.
    [StructLayout(LayoutKind.Explicit, Size = 144)]
    private struct DarwinUsage
    {
        [FieldOffset(32)] public long MaximumResidentBytes;
    }

    [DllImport("libSystem.dylib", EntryPoint = "getrusage")]
    private static extern int GetUsage(int who, out DarwinUsage usage);

    private static long? PeakBytes()
    {
        using var process = Process.GetCurrentProcess();
        var peak = process.PeakWorkingSet64;
        if (peak == 0 && OperatingSystem.IsMacOS() && GetUsage(0, out var usage) == 0)
            peak = usage.MaximumResidentBytes;
        return peak > 0 ? peak : null;
    }

    internal static Case[] Parse(string json)
    {
        var cases = JsonSerializer.Deserialize<Case[]>(json, new JsonSerializerOptions
        {
            PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
            UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow
        });
        static bool Valid(string[]? inputs) => inputs is { Length: > 0 } && inputs.All(s => s != null);
        if (cases == null || cases.Length == 0 || cases.Any(c => c == null ||
            string.IsNullOrWhiteSpace(c.Prompt) || (c.Expected != null
                ? string.IsNullOrWhiteSpace(c.Expected) || c.Matches != null || c.Rejects != null
                : !Valid(c.Matches) || !Valid(c.Rejects))))
            throw new InvalidDataException("Each task needs a prompt and either an expected answer or both matches and rejects arrays.");
        return cases;
    }

    private static Result Measure(DenseModel model, Case task, Reasoning reasoning, int limit, SamplingOptions sampling)
    {
        var timer = Stopwatch.StartNew();
        var session = model.CreateChat([new ChatMessage("user", task.Prompt)], reasoning, sampling, limit);
        var turn = session.Turn!;
        var answer = new StringBuilder();
        double? first = null;
        double firstToken = 0;
        session.Prefill(default);
        while (session.FinishReason == null)
        {
            var text = session.Decode(default).Text;
            if (session.CompletionTokens == 1)
                firstToken = timer.Elapsed.TotalMilliseconds;
            if (text.Length == 0)
                continue;
            first ??= timer.Elapsed.TotalMilliseconds;
            answer.Append(text);
        }
        var status = Score(session.FinishReason, turn, answer.ToString(), task);
        return new Result(status, session.PromptTokens, session.CompletionTokens, turn.ThinkingTokens,
            first, timer.Elapsed.TotalMilliseconds, turn.AnswerTokens, firstToken, turn.Capped);
    }

    internal static string Score(string finish, QwenTurn turn, string answer, Case task)
    {
        if (finish == "length")
            return "truncated";
        if (turn.Unfinished)
            return "unfinished";
        var result = answer.Trim();
        var correct = task.Expected is string expected
            ? result == expected.Trim() : PassesTests(result, task.Matches!, task.Rejects!);
        return correct ? "correct" : "wrong";
    }

    // Execute only bounded, non-backtracking regular expressions. Never launch
    // a compiler, shell or interpreter on generated source.
    private static bool PassesTests(string pattern, string[] matches, string[] rejects)
    {
        if (pattern.Length is 0 or > 256)
            return false;
        try
        {
            var regex = new Regex(pattern, RegexOptions.NonBacktracking | RegexOptions.CultureInvariant,
                TimeSpan.FromMilliseconds(100));
            return matches.All(s => regex.IsMatch(s)) && !rejects.Any(s => regex.IsMatch(s));
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException or RegexMatchTimeoutException)
        {
            return false;
        }
    }

    internal sealed record Totals(int Correct, int Truncated, double TotalMs, long Generated, long Thinking,
        long Answer, double CorrectPerMinute, double? MsPerCorrect, double? TokensPerCorrect);

    internal static Totals Metrics(IReadOnlyList<Result> runs)
    {
        var correct = runs.Count(r => r.Status == "correct");
        var elapsed = runs.Sum(r => r.TotalMs);
        var generated = runs.Sum(r => (long)r.Generated);
        return new Totals(correct, runs.Count(r => r.Status == "truncated"), elapsed, generated,
            runs.Sum(r => (long)r.Thinking), runs.Sum(r => (long)r.Answer), elapsed > 0 ? 60000.0 * correct / elapsed : 0,
            correct == 0 ? null : elapsed / correct, correct == 0 ? null : (double)generated / correct);
    }

    internal static string Summary(IReadOnlyList<Result> runs)
    {
        var m = Metrics(runs);
        var cost = m.Correct == 0 ? "no correct answers" : FormattableString.Invariant(
            $"{m.MsPerCorrect:F1} ms/correct · {m.TokensPerCorrect:F1} generated tokens/correct");
        return FormattableString.Invariant(
            $"{m.Correct}/{runs.Count} correct · {m.Truncated} truncated · {m.TotalMs:F1} ms total · {m.Generated} generated · {cost} · {m.CorrectPerMinute:F2} correct/min");
    }
}
