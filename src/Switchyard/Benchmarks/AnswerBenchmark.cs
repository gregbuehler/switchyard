using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace Switchyard;

internal static class AnswerBenchmark
{
    internal sealed record ToolFixture(string Name, string? Description, JsonElement Parameters,
        JsonElement Arguments, string Result);

    internal sealed record Case(string Prompt, string? Expected = null, string[]? Matches = null,
        string[]? Rejects = null, Case[]? FollowUps = null, ToolFixture? Tool = null, string? System = null,
        string? Category = null, int[][]? IntegerTests = null, string? Format = null);
    internal readonly record struct Result(string Status, int Prompt, int Generated, int Thinking,
        double? FirstAnswerMs, double TotalMs, int Answer = 0, double FirstTokenMs = 0, bool Capped = false,
        int Cached = 0, int Requests = 1, int ToolCalls = 0, int CompletedTurns = 0, bool RepeatedTail = false,
        bool FormatMiss = false);

    public static void Run(TransformerModel model, string name, Options options, double loadMs, Action? afterWarmup = null,
        BenchmarkMonitor? monitor = null, ExpertMap? map = null)
    {
        var taskBytes = File.ReadAllBytes(options.Tasks!);
        var cases = Parse(Encoding.UTF8.GetString(taskBytes).TrimStart('\uFEFF'));
        var formatted = cases.Sum(c => Turns(c).Count(t => t.Format != null));
        if (options.Constrain && formatted == 0)
            throw new ArgumentException("No tasks declare a format to constrain.");
        if (!model.SupportsTools && cases.Any(c => Turns(c).Any(t => t.Tool != null)))
            throw new ArgumentException("Tool tasks require a model with a supported function template.");
        var limit = options.Limit!.Value;
        var sampling = options.Sampling with { Seed = options.Sampling.Seed ?? 42 };
        if (!model.SupportsThinking && options.Thinking == true)
            throw new ArgumentException("This model does not support thinking.");
        bool[] modes = options.Thinking is bool mode ? [mode] : model.SupportsThinking ? [false, true] : [false];
        var cacheSize = options.CacheTokens(model.KvBytesPerToken, model.ContextLength);
        var caches = modes.ToDictionary(enabled => enabled, _ => model.CreatePromptCache(cacheSize, options.PromptCacheEntries, options.CacheContinuations));
        var results = modes.ToDictionary(enabled => enabled, _ => new List<Result>());
        Reasoning Mode(bool enabled) => options.Thinking == null ? new Reasoning(enabled) : options.Reasoning;
        using var report = options.Report == null ? null : new FileStream(options.Report, FileMode.CreateNew, FileAccess.Write);
        Console.WriteLine($"Tasks         {cases.Length} tasks · {limit} generated tokens per request");
        if (options.Constrain)
            Console.WriteLine($"Constrained   {formatted} turns using declared formats");
        monitor?.Step("task warm-up");
        foreach (var enabled in modes)
        {
            Console.WriteLine($"Thinking {(enabled ? "on " : "off")}  {model.ChatSampling(sampling, enabled)}");
            if (Mode(enabled).Limit(limit) is int cap)
                Console.WriteLine($"Effort        {options.Reasoning.Effort} · {cap} thinking tokens maximum");
            Measure(model, new Case("Reply with OK.", "OK"), Mode(enabled), Math.Min(limit, 8), sampling);
        }

        afterWarmup?.Invoke();
        // Alternate which mode goes first. Keep tests out of the prompt and
        // record only counters and verdicts, never model text or reasoning.
        for (var i = 0; i < cases.Length; i++)
        {
            for (var pass = 0; pass < modes.Length; pass++)
            {
                var enabled = modes[(i + pass) % modes.Length];
                monitor?.Step($"task {i + 1}/{cases.Length} · {Mode(enabled).Effort}");
                var item = Measure(model, cases[i], Mode(enabled), limit, sampling, caches[enabled], monitor, options.Constrain);
                results[enabled].Add(item);
                var first = item.FirstAnswerMs is double ms
                    ? FormattableString.Invariant($"{ms:F1} ms first answer") : "no answer text";
                Console.WriteLine(FormattableString.Invariant(
                    $"Task {i + 1} · thinking {(enabled ? "on" : "off")} · {item.Status} · {item.Requests} requests · {item.ToolCalls} tool calls · {item.Prompt} prompt ({item.Cached} cached) · {item.Generated} generated · {item.Thinking} thinking · {item.Answer} answer · {first} · {item.TotalMs:F1} ms total"));
            }
        }
        foreach (var (enabled, attempts) in results)
            Console.WriteLine($"Thinking {(enabled ? "on " : "off")}  {Summary(attempts)}");
        var cudaTiming = options.Profile ? model.Cuda?.TimingSummary : null;
        if (cudaTiming != null)
            Console.WriteLine(cudaTiming);
        var peakBytes = PeakBytes();
        Console.WriteLine(peakBytes > 0 ? $"Peak RSS      {peakBytes / 1048576.0:F1} MiB" : "Peak RSS      unavailable");
        if (report != null)
        {
            JsonSerializer.Serialize(report, new
            {
                model = name,
                expertMap = map == null ? null : new { map.Id, map.BaseSha256, map.DonorSha256, map.DonorLayers },
                tasks = Path.GetFileName(options.Tasks),
                cacheSize,
                options.CacheContinuations,
                options.Constrain,
                tasksSha256 = Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(taskBytes)),
                limit,
                cpu = model.Cpu.ToString(),
                metalOutput = model.Metal?.Device,
                cuda = model.Cuda?.Stats,
                cudaPlacement = options.Cuda == null ? null : CudaPlacementPlanner.Name(options.Cuda.Placement),
                cudaTiming,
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
                    sampling = model.ChatSampling(sampling, enabled),
                    promptCache = caches[enabled]?.Stats,
                    metrics = Metrics(results[enabled]),
                    categories = cases.Select((task, index) => (task.Category, Result: results[enabled][index]))
                        .GroupBy(x => x.Category ?? "other")
                        .ToDictionary(g => g.Key, g => Metrics(g.Select(x => x.Result).ToArray())),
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
            AllowDuplicateProperties = false,
            UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow
        });
        static bool Valid(string[]? inputs) => inputs is { Length: > 0 } && inputs.All(s => s != null);
        static bool ValidTurn(Case? turn) =>
            turn != null && !string.IsNullOrWhiteSpace(turn.Prompt) &&
            (turn.Format == null || NumericVocabulary.SupportsFormat(turn.Format) && turn.Tool == null) &&
            (turn.Expected != null
                ? !string.IsNullOrWhiteSpace(turn.Expected) && turn.Matches == null && turn.Rejects == null && turn.IntegerTests == null
                : turn.IntegerTests != null
                ? turn.Matches == null && turn.Rejects == null && turn.IntegerTests.Length is > 0 and <= 256 &&
                    turn.IntegerTests.All(row => row is { Length: 3 })
                : Valid(turn.Matches) && Valid(turn.Rejects)) &&
            (turn.Tool is not { } tool || (ToolDefinition.ValidName(tool.Name) && tool.Result != null &&
                tool.Parameters.ValueKind == JsonValueKind.Object && tool.Arguments.ValueKind == JsonValueKind.Object));
        if (cases == null || cases.Length == 0 || cases.Any(c => !ValidTurn(c) ||
            c.FollowUps?.Any(t => !ValidTurn(t) || t.FollowUps != null || t.System != null || t.Category != null) == true))
            throw new InvalidDataException("Each turn needs a prompt and an expected answer, regex matches and rejects, or integerTests triples. Optional integer or time formats require a turn without tools. Tool fixtures require object parameters, arguments and a string result.");
        return cases;
    }

    private static IEnumerable<Case> Turns(Case task)
    {
        yield return task;
        foreach (var next in task.FollowUps ?? [])
            yield return next;
    }

    // Each tool fixture supplies a fixed client-side response. Model text can
    // never trigger shell commands, network access or code execution.
    internal static Result Measure(TransformerModel model, Case task, Reasoning reasoning, int limit,
        SamplingOptions sampling, TransformerModel.PromptCache? cache = null, BenchmarkMonitor? monitor = null, bool constrain = false)
    {
        var timer = Stopwatch.StartNew();
        var history = new List<ChatMessage>();
        if (task.System != null)
            history.Add(new("system", task.System));
        double? first = null;
        double firstToken = 0;
        int prompt = 0, cached = 0, generated = 0, thinking = 0, visible = 0;
        int requests = 0, calls = 0, completed = 0;
        bool capped = false, repeated = false;

        Result Finish(string status) => new(status, prompt, generated, thinking, first,
            timer.Elapsed.TotalMilliseconds, visible, firstToken, capped, cached, requests, calls, completed, repeated);

        foreach (var step in Turns(task))
        {
            history.Add(new("user", step.Prompt));
            var tool = step.Tool;
            ToolDefinition[]? definitions = tool == null ? null : [new(tool.Name, tool.Description, tool.Parameters)];
            var needsCall = tool != null;
            while (true)
            {
                TransformerModel.Session session;
                try
                {
                    session = model.CreateChat(history, reasoning, sampling, limit, tools: definitions, parallelToolCalls: false,
                        format: constrain ? step.Format : null);
                }
                catch (ContextLengthException)
                {
                    return Finish("context_length_exceeded");
                }
                var answer = new StringBuilder();
                var turn = session.Turn!;
                requests++;
                monitor?.Prefill(session.PromptTokens);
                session.Prefill(default, cache);
                prompt += session.PromptTokens;
                cached += session.CachedTokens;
                var invalidCall = false;
                try
                {
                    while (session.FinishReason == null)
                    {
                        var text = session.Decode(default).Text;
                        monitor?.Decoded(session);
                        if (requests == 1 && session.CompletionTokens == 1)
                            firstToken = timer.Elapsed.TotalMilliseconds;
                        if (text.Length == 0)
                            continue;
                        first ??= timer.Elapsed.TotalMilliseconds;
                        answer.Append(text);
                    }
                }
                catch (RequestError e) when (e.Code == "invalid_tool_call")
                {
                    invalidCall = true;
                }

                var textAnswer = answer.ToString();
                repeated |= HasRepeatedTail(textAnswer);
                generated += session.CompletionTokens;
                thinking += turn.ThinkingTokens;
                visible += turn.AnswerTokens;
                capped |= turn.Capped;
                if (invalidCall)
                    return Finish("invalid_tool_call");
                if (session.FinishReason == "length")
                    return Finish("truncated");
                if (session.ToolCalls.Length > 0)
                {
                    calls += session.ToolCalls.Length;
                    if (!needsCall || session.ToolCalls is not [var call] || call.Name != tool!.Name ||
                        !JsonElement.DeepEquals(JsonElement.Parse(call.Arguments), tool.Arguments))
                        return Finish("wrong_tool_call");
                    history.Add(new("assistant", answer.ToString(), session.ToolCalls));
                    history.Add(new("tool", tool.Result, ToolCallId: call.Id));
                    needsCall = false;
                    continue;
                }
                if (needsCall)
                    return Finish("missing_tool_call");
                var status = Score(session.FinishReason!, turn, textAnswer, step);
                if (status != "correct")
                {
                    // Never infer success for unattempted follow-ups. This extra
                    // verdict does not change the original stop or pass rules.
                    var last = completed == (task.FollowUps?.Length ?? 0);
                    return Finish(status) with { FormatMiss = last && status == "wrong" && FormatOnly(textAnswer, step) };
                }
                completed++;
                history.Add(new("assistant", textAnswer));
                break;
            }
        }
        return Finish("correct");
    }

    internal static string Score(string finish, IChatTurn turn, string answer, Case task)
    {
        if (finish == "length")
            return "truncated";
        if (turn.Unfinished)
            return "unfinished";
        return Strict(answer.Trim(), task) ? "correct" : "wrong";
    }

    private static bool Strict(string result, Case task) =>
        task.Expected is string expected
            ? result == expected.Trim()
            : task.IntegerTests != null ? IntegerExpression.Passes(result, task.IntegerTests)
            : PassesTests(result, task.Matches!, task.Rejects!);

    // Count only unambiguous transformations of the complete answer. Never
    // search prose for a substring, drop extra lines, or relax an executable test.
    internal static bool FormatOnly(string answer, Case task)
    {
        var text = answer.Trim();
        if (text.Length is 0 or > 4096 || Strict(text, task))
            return false;
        var firstLine = text.IndexOf('\n');
        if (firstLine >= 3 && text.StartsWith("```", StringComparison.Ordinal) &&
            text.EndsWith("\n```", StringComparison.Ordinal) && text.Length > firstLine + 5 &&
            text.AsSpan(3, firstLine - 3).Trim().IndexOfAnyExcept("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789#+-") < 0)
        {
            var body = text[(firstLine + 1)..^3].Trim();
            return !body.Contains("```", StringComparison.Ordinal) && Strict(body, task);
        }
        if (task.Expected is not { } expected)
            return false;
        expected = expected.Trim();
        if (expected.Contains(',') && expected.All(c => char.IsAsciiLetterOrDigit(c) || c == ','))
            return text.Split(',', StringSplitOptions.TrimEntries).SequenceEqual(expected.Split(','));

        // An integer equation must end in the literal answer, and every
        // equality must hold. Restrict to integer arithmetic without division.
        if (!int.TryParse(expected, System.Globalization.CultureInfo.InvariantCulture, out var value) ||
            !text.EndsWith(expected, StringComparison.Ordinal) || !text.Contains('='))
            return false;
        var sides = text.Replace('×', '*').Replace('−', '-').Split('=', StringSplitOptions.TrimEntries);
        return sides[^1] == expected && sides.All(side =>
            side.All(c => char.IsAsciiDigit(c) || " +-()*".Contains(c)) &&
            IntegerExpression.Passes(side, [[0, 0, value]]));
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

    // Diagnostic only. A valid answer can contain deliberate repetitions.
    internal static bool HasRepeatedTail(ReadOnlySpan<char> text)
    {
        text = text.TrimEnd();
        for (int period = 1; period <= 128 && period * 4 <= text.Length; period++)
        {
            int length = Math.Max(48, 4 * period);
            if (text.Length >= length && text[^length..^period].SequenceEqual(text[(text.Length - length + period)..]))
                return true;
        }
        return false;
    }

    internal sealed record Totals(int Correct, int Truncated, double TotalMs, long Generated, long Thinking,
        long Answer, double CorrectPerMinute, double? MsPerCorrect, double? TokensPerCorrect,
        int Attempts, int RepeatedTails, long FailedTokens, int FormatMisses)
    {
        public int VerifiedAnswers => Correct + FormatMisses;
    }

    internal static Totals Metrics(IReadOnlyList<Result> runs)
    {
        var correct = runs.Count(r => r.Status == "correct");
        var elapsed = runs.Sum(r => r.TotalMs);
        var generated = runs.Sum(r => (long)r.Generated);
        return new Totals(correct, runs.Count(r => r.Status == "truncated"), elapsed, generated,
            runs.Sum(r => (long)r.Thinking), runs.Sum(r => (long)r.Answer), elapsed > 0 ? 60000.0 * correct / elapsed : 0,
            correct == 0 ? null : elapsed / correct, correct == 0 ? null : (double)generated / correct, runs.Count,
            runs.Count(r => r.RepeatedTail), runs.Where(r => r.Status != "correct").Sum(r => (long)r.Generated),
            runs.Count(r => r.Status == "wrong" && r.FormatMiss));
    }

    internal static string Summary(IReadOnlyList<Result> runs)
    {
        var m = Metrics(runs);
        var cost = m.Correct == 0 ? "no correct answers" : FormattableString.Invariant(
            $"{m.MsPerCorrect:F1} ms/correct · {m.TokensPerCorrect:F1} generated tokens/correct");
        return FormattableString.Invariant(
            $"{m.Correct}/{runs.Count} correct · {m.FormatMisses} format misses · {m.VerifiedAnswers} verified incl. formatting · {m.Truncated} truncated · {m.RepeatedTails} repeated tails · {m.FailedTokens} tokens on failed tasks · {m.TotalMs:F1} ms total · {m.Generated} generated · {cost} · {m.CorrectPerMinute:F2} correct/min");
    }
}
