using System.Diagnostics;
using Result = Switchyard.SpeculativeDecoding.Result;

namespace Switchyard;

// Compare every speculative run with the same target decoding greedily.
internal static class DraftBenchmark
{
    public static void Run(Gguf targetFile, TransformerModel target, string prompt, Options options)
    {
        if (options.Mtp)
        {
            var timer = Stopwatch.StartNew();
            var head = new TransformerModel.MtpHead(target, targetFile);
            Console.WriteLine($"MTP load      {timer.Elapsed.TotalMilliseconds:F1} ms · recurrent checkpoint · serial trunk · paired vocabulary projection");
            Compare(target, null, "native NextN", prompt, options, head);
            return;
        }
        if (options.Lookup)
        {
            var mode = options.AdaptiveLookup ? "adaptive lookup" : "prompt + history lookup";
            Compare(target, null, $"{mode} (4–12 token suffix)", prompt, options);
            return;
        }
        var path = ModelLibrary.Resolve(options.DraftModel!);
        using var file = new Gguf(path);
        if (file.Config.Hybrid)
            throw new NotSupportedException("An external draft must support KV rollback without recurrent state.");
        if (file.Get<string>("tokenizer.ggml.model") != targetFile.Get<string>("tokenizer.ggml.model") ||
            !file.Get<string[]>("tokenizer.ggml.tokens").SequenceEqual(targetFile.Get<string[]>("tokenizer.ggml.tokens")) ||
            !file.Get<int[]>("tokenizer.ggml.token_type").SequenceEqual(targetFile.Get<int[]>("tokenizer.ggml.token_type")))
            throw new ArgumentException("Target and draft must share the same token IDs and types.");
        using var draft = new TransformerModel(file, cpu: options.Cpu);
        for (var id = 0; id < target.Tokenizer.Count; id++)
            if (target.Tokenizer.IsEnd(id) != draft.Tokenizer.IsEnd(id))
                throw new ArgumentException("Target and draft must agree on end tokens.");

        Compare(target, draft, Path.GetFileName(path), prompt, options);
    }

    private static void Compare(TransformerModel target, TransformerModel? draft, string name, string prompt,
        Options options, TransformerModel.MtpHead? head = null)
    {
        var batch = head == null ? Math.Min(8, target.Cpu.BatchSize) : 2;
        var width = draft == null ? Math.Min(options.DraftTokens, batch - 1) : options.DraftTokens;
        Console.WriteLine($"Draft         {name} · up to {width} {(width == 1 ? "token" : "tokens")} · verification batch up to {batch}");

        (List<int> Tokens, string? Finish, double Ms) Baseline()
        {
            var timer = Stopwatch.StartNew();
            var baseline = target.CreateSession(prompt, options.Limit);
            baseline.Prefill(default);
            var expected = new List<int>();
            while (baseline.FinishReason == null)
                expected.Add(baseline.Decode(default).Id);
            return (expected, baseline.FinishReason, timer.Elapsed.TotalMilliseconds);
        }

        for (var run = 0; run <= options.Runs; run++)
        {
            // Warm both paths, then alternate which one runs first.
            var baseline = run % 2 == 0 ? Baseline() : default;
            var timer = Stopwatch.StartNew();
            var session = target.CreateSession(prompt, options.Limit);
            var result = head == null
                ? SpeculativeDecoding.Generate(session, draft, width, adaptive: options.AdaptiveLookup)
                : MeasureMtp(session, head);
            var totalMs = timer.Elapsed.TotalMilliseconds;
            if (run % 2 != 0)
                baseline = Baseline();
            if (!baseline.Tokens!.SequenceEqual(result.Tokens) || session.FinishReason != baseline.Finish)
            {
                var index = 0;
                while (index < baseline.Tokens.Count && index < result.Tokens.Length && baseline.Tokens[index] == result.Tokens[index])
                    index++;
                throw new InvalidDataException($"Draft verification disagreed with greedy target decoding after {index} identical IDs.");
            }
            if (run == 0)
                continue;

            Console.WriteLine(FormattableString.Invariant(
                $"Run {run}         {result.Tokens.Length} identical IDs · {result.Accepted}/{result.Proposed} accepted · {result.Rounds} rounds · {(double)result.Tokens.Length / result.Rounds:F2} committed/round"));
            Console.WriteLine(FormattableString.Invariant(
                $"              {baseline.Ms:F1} ms target alone · {totalMs:F1} ms together · {baseline.Ms / totalMs:F2}× including prefill · {result.DraftMs:F1} ms drafting and repair · {result.VerifyMs:F1} ms verifying"));
            if (draft == null)
                Console.WriteLine(FormattableString.Invariant(
                    $"              {result.ProposalRounds} proposal rounds in {result.ProposalVerifyMs:F1} ms · {result.Rounds - result.ProposalRounds} single steps in {result.VerifyMs - result.ProposalVerifyMs:F1} ms"));
            if (options.AdaptiveLookup)
                Console.WriteLine($"              {result.Skipped} lookup matches skipped");
        }
    }

    internal static Result MeasureMtp(TransformerModel.Session target, TransformerModel.MtpHead head,
        CancellationToken cancellation = default)
    {
        var cursor = target.PrefillMtp(head, cancellation);
        var tokens = new List<int>();
        var rounds = 0;
        var proposed = 0;
        var accepted = 0;
        var verifying = TimeSpan.Zero;
        var paired = TimeSpan.Zero;
        Span<int> proposal = stackalloc int[1];
        while (target.FinishReason == null)
        {
            rounds++;
            var count = target.CompletionTokens > 0 && target.Remaining >= 2 ? 1 : 0;
            if (count == 1)
                proposal[0] = target.ProposeMtp(cursor, cancellation);
            var start = Stopwatch.GetTimestamp();
            var matched = target.Verify(proposal[..count], tokens, cancellation);
            var elapsed = Stopwatch.GetElapsedTime(start);
            verifying += elapsed;
            if (count == 1)
            {
                proposed++;
                paired += elapsed;
            }
            accepted += matched;
            if (matched == 1 && target.FinishReason == null && target.Remaining >= 2)
                target.AdvanceMtp(cursor, proposal[0], cancellation);
        }
        return new Result(tokens.ToArray(), rounds, proposed, accepted, cursor.Time.Elapsed.TotalMilliseconds,
            verifying.TotalMilliseconds, proposed, paired.TotalMilliseconds);
    }
}
