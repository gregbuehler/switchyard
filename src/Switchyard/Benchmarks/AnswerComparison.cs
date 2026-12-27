using System.Text.Json;

namespace Switchyard;

// Compare individual verdicts. A new pass elsewhere cannot erase a regression.
internal static class AnswerComparison
{
    private sealed record Report(string TasksSha256, int Limit, bool Constrain, Mode[] Modes);
    private sealed record Mode(bool Thinking, string? Effort, Sampling Sampling, AnswerBenchmark.Result[] Attempts);

    private static Report Read(string json)
    {
        var report = JsonSerializer.Deserialize<Report>(json, new JsonSerializerOptions(JsonSerializerDefaults.Web)
        {
            AllowDuplicateProperties = false
        });
        if (report?.TasksSha256 is not { Length: 64 } || !report.TasksSha256.All(char.IsAsciiHexDigit) ||
            report.Limit <= 0 || report.Modes is not { Length: 1 or 2 } ||
            report.Modes.Any(m => m?.Sampling == null || m.Attempts is not { Length: > 0 } ||
                m.Attempts.Any(a => string.IsNullOrWhiteSpace(a.Status) || a.TotalMs <= 0 || a.Generated < 0)))
            throw new InvalidDataException("Expected a task benchmark report with per-task verdicts and timing.");
        return report;
    }

    public static bool Compare(string baseline, string candidate, TextWriter output)
    {
        var a = Read(baseline);
        var b = Read(candidate);
        if (a.TasksSha256 != b.TasksSha256 || a.Limit != b.Limit || a.Modes.Length != b.Modes.Length)
            throw new InvalidDataException("Task hashes, token limits and mode counts must match.");
        if (a.Constrain != b.Constrain)
            output.WriteLine($"Constrained decoding changed from {a.Constrain} to {b.Constrain}.");
        var passed = true;
        foreach (var (before, after) in a.Modes.Zip(b.Modes))
        {
            if (before.Thinking != after.Thinking || before.Effort != after.Effort ||
                before.Sampling != after.Sampling || before.Attempts.Length != after.Attempts.Length)
                throw new InvalidDataException("Match thinking, effort, sampling, seed and attempt counts.");
            var mode = before.Effort ?? (before.Thinking ? "on" : "off");
            output.WriteLine($"Thinking {mode} · baseline · {AnswerBenchmark.Summary(before.Attempts)}");
            output.WriteLine($"Thinking {mode} · candidate · {AnswerBenchmark.Summary(after.Attempts)}");
            int gains = 0, losses = 0;
            for (var i = 0; i < before.Attempts.Length; i++)
            {
                var x = before.Attempts[i];
                var y = after.Attempts[i];
                if (x.Status == y.Status && x.FormatMiss == y.FormatMiss)
                    continue;
                if (x.Status == "correct") losses++;
                if (y.Status == "correct") gains++;
                output.WriteLine($"Task {i + 1} · {Label(x)} → {Label(y)}");
            }
            output.WriteLine($"Strict passes · {gains} gained · {losses} lost");
            passed &= losses == 0;
        }
        return passed;
    }

    private static string Label(AnswerBenchmark.Result attempt) => attempt.FormatMiss ? "format miss" : attempt.Status;
}
