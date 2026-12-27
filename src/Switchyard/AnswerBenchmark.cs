using System.Diagnostics;
using System.Text;
using System.Text.Json;

namespace Switchyard;

internal static class AnswerBenchmark
{
    internal sealed record Case(string Prompt, string Expected);
    internal readonly record struct Result(string Status, int Prompt, int Generated, int Thinking,
        double? FirstAnswerMs, double TotalMs);

    public static void Run(DenseModel model, string path, int limit)
    {
        var cases = Parse(File.ReadAllText(path));
        var direct = new List<Result>();
        var thinking = new List<Result>();
        Console.WriteLine($"Tasks         {cases.Length} exact answers · {limit} generated tokens per attempt");
        var warmup = new Case("Reply with OK.", "OK");
        Measure(model, warmup, false, Math.Min(limit, 8));
        Measure(model, warmup, true, Math.Min(limit, 8));

        // Alternate which mode goes first. Never include the expected answer
        // in the prompt, and never print or persist reasoning text.
        for (var i = 0; i < cases.Length; i++)
        {
            for (var pass = 0; pass < 2; pass++)
            {
                var enabled = (i + pass) % 2 == 1;
                var item = Measure(model, cases[i], enabled, limit);
                (enabled ? thinking : direct).Add(item);
                var first = item.FirstAnswerMs is double ms
                    ? FormattableString.Invariant($"{ms:F1} ms first answer") : "no answer text";
                Console.WriteLine(FormattableString.Invariant(
                    $"Task {i + 1} · thinking {(enabled ? "on" : "off")} · {item.Status} · {item.Prompt} prompt · {item.Generated} generated · {item.Thinking} thinking · {first} · {item.TotalMs:F1} ms total"));
            }
        }
        Console.WriteLine($"Thinking off  {Summary(direct)}");
        Console.WriteLine($"Thinking on   {Summary(thinking)}");
    }

    internal static Case[] Parse(string json)
    {
        var cases = JsonSerializer.Deserialize<Case[]>(json, new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase });
        if (cases == null || cases.Length == 0 || cases.Any(c => c == null ||
            string.IsNullOrWhiteSpace(c.Prompt) || string.IsNullOrWhiteSpace(c.Expected)))
            throw new InvalidDataException("Supply a non-empty JSON array of prompt and expected answer strings.");
        return cases;
    }

    private static Result Measure(DenseModel model, Case task, bool thinking, int limit)
    {
        var timer = Stopwatch.StartNew();
        var session = model.CreateSession(QwenTurn.Render(task.Prompt, thinking), limit);
        var turn = new QwenTurn();
        var answer = new StringBuilder();
        double? first = null;
        session.Prefill(default);
        while (session.FinishReason == null)
        {
            var token = session.Decode(default);
            var text = turn.Accept(token.Text, model.Tokenizer.IsEnd(token.Id));
            if (text.Length == 0)
                continue;
            first ??= timer.Elapsed.TotalMilliseconds;
            answer.Append(text);
        }
        var total = timer.Elapsed.TotalMilliseconds;
        var status = Score(session.FinishReason, turn, answer.ToString(), task.Expected);
        return new Result(status, session.PromptTokens, session.CompletionTokens, turn.ThinkingTokens, first, total);
    }

    internal static string Score(string finish, QwenTurn turn, string answer, string expected) =>
        finish == "length" ? "truncated" : turn.Unfinished ? "unfinished" :
        answer.Trim() == expected.Trim() ? "correct" : "wrong";

    internal static string Summary(IReadOnlyList<Result> runs)
    {
        var correct = runs.Count(r => r.Status == "correct");
        var truncated = runs.Count(r => r.Status == "truncated");
        var elapsed = runs.Sum(r => r.TotalMs);
        var generated = runs.Sum(r => (long)r.Generated);
        var cost = correct == 0 ? "no correct answers" : FormattableString.Invariant(
            $"{elapsed / correct:F1} ms/correct · {(double)generated / correct:F1} generated tokens/correct");
        return FormattableString.Invariant(
            $"{correct}/{runs.Count} correct · {truncated} truncated · {elapsed:F1} ms total · {generated} generated · {cost}");
    }
}
