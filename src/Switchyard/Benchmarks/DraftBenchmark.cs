using System.Diagnostics;

namespace Switchyard;

// Compare every speculative run with the same target decoding greedily.
internal static class DraftBenchmark
{
    internal sealed record Result(int[] Tokens, int Rounds, int Proposed, int Accepted, double DraftMs, double VerifyMs);

    public static void Run(Gguf targetFile, TransformerModel target, string prompt, Options options)
    {
        var path = ModelLibrary.Resolve(options.DraftModel!);
        using var file = new Gguf(path);
        if (file.Get<string>("tokenizer.ggml.model") != targetFile.Get<string>("tokenizer.ggml.model") ||
            !file.Get<string[]>("tokenizer.ggml.tokens").SequenceEqual(targetFile.Get<string[]>("tokenizer.ggml.tokens")) ||
            !file.Get<int[]>("tokenizer.ggml.token_type").SequenceEqual(targetFile.Get<int[]>("tokenizer.ggml.token_type")))
            throw new ArgumentException("Target and draft must share the same token IDs and types.");
        using var draft = new TransformerModel(file, cpu: options.Cpu);
        for (var id = 0; id < target.Tokenizer.Count; id++)
            if (target.Tokenizer.IsEnd(id) != draft.Tokenizer.IsEnd(id))
                throw new ArgumentException("Target and draft must agree on end tokens.");

        Console.WriteLine($"Draft         {Path.GetFileName(path)} · up to {options.DraftTokens} tokens · verification batch up to {Math.Min(8, target.Cpu.BatchSize)}");
        for (var run = 0; run <= options.Runs; run++)
        {
            var timer = Stopwatch.StartNew();
            var baseline = target.CreateSession(prompt, options.Limit);
            baseline.Prefill(default);
            var expected = new List<int>();
            while (baseline.FinishReason == null)
                expected.Add(baseline.Decode(default).Id);
            var baselineMs = timer.Elapsed.TotalMilliseconds;

            timer.Restart();
            var session = target.CreateSession(prompt, options.Limit);
            var result = Measure(session, draft, options.DraftTokens);
            var totalMs = timer.Elapsed.TotalMilliseconds;
            if (!expected.SequenceEqual(result.Tokens) || session.FinishReason != baseline.FinishReason)
                throw new InvalidDataException("Draft verification disagreed with greedy target decoding.");
            if (run == 0)
                continue;

            Console.WriteLine(FormattableString.Invariant(
                $"Run {run}         {result.Tokens.Length} identical IDs · {result.Accepted}/{result.Proposed} accepted · {result.Rounds} rounds · {(double)result.Tokens.Length / result.Rounds:F2} committed/round"));
            Console.WriteLine(FormattableString.Invariant(
                $"              {baselineMs:F1} ms target alone · {totalMs:F1} ms together · {result.DraftMs:F1} ms drafting and repair · {result.VerifyMs:F1} ms verifying"));
        }
    }

    internal static Result Measure(TransformerModel.Session target, TransformerModel draft, int width,
        CancellationToken cancellation = default)
    {
        var cursor = new TransformerModel.DraftCursor(draft, target.PromptIds, target.Remaining, cancellation);
        var proposals = new int[Math.Min(width, target.Remaining)];
        var tokens = new List<int>();
        var rounds = 0;
        var proposed = 0;
        var accepted = 0;
        var drafting = new Stopwatch();
        var verifying = new Stopwatch();
        target.Prefill(cancellation);
        while (target.FinishReason == null)
        {
            rounds++;
            drafting.Start();
            var count = cursor.Propose(proposals.AsSpan(0, Math.Min(target.Remaining, width)), cancellation);
            proposed += count;
            drafting.Stop();

            verifying.Start();
            var matched = target.Verify(proposals.AsSpan(0, count), tokens, cancellation);
            verifying.Stop();
            accepted += matched;
            if (target.FinishReason == null)
            {
                drafting.Start();
                cursor.Advance(proposals.AsSpan(0, count), matched, tokens[^1], cancellation);
                drafting.Stop();
            }
        }
        return new Result(tokens.ToArray(), rounds, proposed, accepted, drafting.Elapsed.TotalMilliseconds,
            verifying.Elapsed.TotalMilliseconds);
    }
}

internal sealed partial class TransformerModel
{
    // Both cursors write tentative KV. Attention can read through the
    // current position, so overwriting from a rejected position rolls it back.
    internal sealed class DraftCursor
    {
        private readonly TransformerModel model;
        private readonly State state;
        private readonly Sampler sampler;
        private int position;
        private int pending;

        public DraftCursor(TransformerModel model, IReadOnlyList<int> prompt, int limit, CancellationToken cancellation)
        {
            if (prompt.Count + limit > model.ContextLength)
                throw new ContextLengthException(model.ContextLength);
            this.model = model;
            state = new State(model, prompt.Count + limit - 1);
            sampler = new Sampler(Sampling.Greedy, model.Tokenizer.Count, prompt);
            position = prompt.Count - 1;
            state.Prefill(prompt, 0, position, cancellation);
            pending = prompt[^1];
        }

        public int Propose(Span<int> tokens, CancellationToken cancellation)
        {
            var input = pending;
            for (var i = 0; i < tokens.Length; i++)
            {
                model.Forward(state, input, position + i, cancellation);
                model.ProjectLogits(state);
                input = tokens[i] = sampler.Next(state.Logits);
                if (model.Tokenizer.IsEnd(input))
                    return i + 1;
            }
            return tokens.Length;
        }

        public void Advance(ReadOnlySpan<int> proposals, int matched, int next, CancellationToken cancellation)
        {
            // The final proposal hasn't been fed back into the draft yet.
            if (matched == proposals.Length)
                model.Forward(state, proposals[^1], position + matched, cancellation);
            position += matched + 1;
            pending = next;
        }
    }
}
