using System.Diagnostics;
using System.Text;

namespace Switchyard;

internal static class SpeculativeDecoding
{
    internal sealed record Result(int[] Tokens, int Rounds, int Proposed, int Accepted, double DraftMs, double VerifyMs,
        int ProposalRounds, double ProposalVerifyMs, int Skipped = 0);

    internal static Result Generate(TransformerModel.Session target, TransformerModel? draft, int width,
        CancellationToken cancellation = default, bool adaptive = false, Action<string>? write = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        if (adaptive && draft != null)
            throw new ArgumentException("Adaptive lookup requires the history cursor.");
        var controller = adaptive ? new LookupController() : null;
        var text = write == null ? null : new StringBuilder();
        var drafting = Stopwatch.StartNew();
        ICursor cursor = draft == null
            ? new Lookup(target.PromptIds, target.Remaining, cancellation)
            : new TransformerModel.DraftCursor(draft, target.PromptIds, target.Remaining, cancellation);
        drafting.Stop();
        var proposals = new int[Math.Min(width, target.Remaining)];
        var tokens = new List<int>();
        var rounds = 0;
        var proposed = 0;
        var accepted = 0;
        var proposalRounds = 0;
        var proposalTime = TimeSpan.Zero;
        var verifying = TimeSpan.Zero;
        target.Prefill(cancellation);
        while (target.FinishReason == null)
        {
            rounds++;
            drafting.Start();
            var capacity = draft == null ? target.ProposalCapacity : target.Remaining;
            var count = cursor.Propose(proposals.AsSpan(0, Math.Min(capacity, width)), cancellation);
            var suffix = cursor is Lookup lookup && count > 0 ? lookup.MatchLength : 0;
            if (count > 0 && controller?.ShouldSkip(suffix) == true)
                count = 0;
            proposed += count;
            drafting.Stop();

            var prior = tokens.Count;
            var start = Stopwatch.GetTimestamp();
            var matched = target.Verify(proposals.AsSpan(0, count), tokens, cancellation, text);
            var elapsed = Stopwatch.GetElapsedTime(start);
            // The prompt already supplies the first activation. It is not
            // a representative single-token decode time.
            if (prior > 0)
                controller?.Record(count == 0 ? 0 : suffix, tokens.Count - prior, elapsed.TotalMilliseconds);
            if (text is { Length: > 0 })
            {
                write!(text.ToString());
                text.Clear();
            }
            verifying += elapsed;
            if (count != 0)
            {
                proposalRounds++;
                proposalTime += elapsed;
            }
            accepted += matched;
            if (target.FinishReason == null)
            {
                drafting.Start();
                cursor.Advance(proposals.AsSpan(0, count), matched, tokens[^1], cancellation);
                drafting.Stop();
            }
        }
        return new Result(tokens.ToArray(), rounds, proposed, accepted, drafting.Elapsed.TotalMilliseconds,
            verifying.TotalMilliseconds, proposalRounds, proposalTime.TotalMilliseconds, controller?.Skipped ?? 0);
    }

    internal interface ICursor
    {
        int Propose(Span<int> tokens, CancellationToken cancellation);
        void Advance(ReadOnlySpan<int> proposals, int matched, int next, CancellationToken cancellation);
    }

    // Index each four-token suffix as soon as its continuation is known.
    // Follow the chain newest first, extending backwards to at most 12 IDs.
    // A match may overlap the current suffix but cannot predict past history.
    internal sealed class Lookup : ICursor
    {
        private readonly Dictionary<(int, int, int, int), int> latest = new();
        private readonly int[] history, previous;
        private int end;
        internal int MatchLength { get; private set; }

        public Lookup(IReadOnlyList<int> prompt, int limit, CancellationToken cancellation)
        {
            history = new int[checked(prompt.Count + limit)];
            previous = new int[history.Length];
            foreach (var token in prompt)
            {
                cancellation.ThrowIfCancellationRequested();
                Add(token);
            }
        }

        private (int, int, int, int) Suffix => (history[end - 4], history[end - 3], history[end - 2], history[end - 1]);

        private void Add(int token)
        {
            if (end >= 4)
            {
                var key = Suffix;
                previous[end] = latest.GetValueOrDefault(key);
                latest[key] = end;
            }
            history[end++] = token;
        }

        public int Propose(Span<int> tokens, CancellationToken cancellation)
        {
            if (tokens.IsEmpty || end < 5 || !latest.TryGetValue(Suffix, out var candidate))
                return 0;
            var best = 0;
            var longest = 0;
            for (; candidate > longest; candidate = previous[candidate])
            {
                cancellation.ThrowIfCancellationRequested();
                var n = 4;
                while (n < 12 && n < candidate && history[candidate - n - 1] == history[end - n - 1])
                    n++;
                if (n <= longest)
                    continue;
                best = candidate;
                longest = n;
                if (n == 12)
                    break;
            }
            MatchLength = longest;
            var count = Math.Min(end - best, tokens.Length);
            history.AsSpan(best, count).CopyTo(tokens);
            return count;
        }

        public void Advance(ReadOnlySpan<int> proposals, int matched, int next, CancellationToken cancellation)
        {
            cancellation.ThrowIfCancellationRequested();
            foreach (var token in proposals[..matched])
                Add(token);
            Add(next);
        }
    }
}

internal sealed partial class TransformerModel
{
    // Both cursors write tentative KV. Attention can read through the
    // current position, so overwriting from a rejected position rolls it back.
    internal sealed class DraftCursor : SpeculativeDecoding.ICursor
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
