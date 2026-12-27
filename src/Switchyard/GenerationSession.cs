namespace Switchyard;

internal sealed partial class DenseModel
{
    public const int DefaultLimit = 24;

    public Session CreateSession(string prompt, int? limit = null, string[]? stops = null,
        CancellationToken cancellation = default, bool legacy = false)
    {
        workers.ThrowIfDisposed();
        cancellation.ThrowIfCancellationRequested();
        if (!Tokenizer.CanFit(prompt, ContextLength))
            throw new ContextLengthException(ContextLength);

        var ids = Tokenizer.Encode(prompt, cancellation);
        // The original positional CLI permits sampling a final token at the last position.
        var remaining = ContextLength - ids.Count;
        if (legacy)
            remaining++;
        var count = limit ?? Math.Min(DefaultLimit, remaining);
        if (ids.Count == 0 || count <= 0 || count > remaining)
            throw new ContextLengthException(ContextLength);
        return new Session(this, ids, count, stops ?? []);
    }

    public sealed class Session
    {
        private readonly DenseModel model;
        private readonly IReadOnlyList<int> prompt;
        private readonly int limit;
        private readonly State state;
        private readonly ITokenDecoder decoder;
        private readonly string[] stops;
        private string pending = "";
        private int position;
        private int nextInput;

        internal Session(DenseModel model, IReadOnlyList<int> prompt, int limit, string[] stops)
        {
            this.model = model;
            this.prompt = prompt;
            this.limit = limit;
            this.stops = stops;
            state = new State(model, prompt.Count + limit - 1);
            decoder = model.Tokenizer.CreateDecoder();
        }

        public int PromptTokens => prompt.Count;
        public int CompletionTokens { get; private set; }
        public string? FinishReason { get; private set; }
        internal ReadOnlySpan<float> LastLogits => state.Logits;
        internal DecodeProfile? Profile { set => state.Profile = value; }

        public void Prefill(CancellationToken cancellation)
        {
            if (position != 0)
                throw new InvalidOperationException("This session has already been started.");

            foreach (var id in prompt)
            {
                model.Forward(state, id, position, cancellation);
                position++;
            }
        }

        // Consume the last prompt activation first. Later steps consume the previous sample.
        public (int Id, string Text) Decode(CancellationToken cancellation)
        {
            if (position < PromptTokens || FinishReason != null)
                throw new InvalidOperationException("Decode requires a prefilled, unfinished session.");
            cancellation.ThrowIfCancellationRequested();
            if (CompletionTokens > 0)
            {
                model.Forward(state, nextInput, position, cancellation);
                position++;
            }
            state.Profile?.Start();
            if (model.Metal is { } gpu)
                state.MatVec.Multiply(state.X, gpu, state.Logits);
            else
                state.MatVec.Multiply(state.X, model.output, state.Logits);
            state.Profile?.Output();
            var token = 0;
            for (var i = 1; i < state.Logits.Length; i++)
                if (state.Logits[i] > state.Logits[token])
                    token = i;

            nextInput = token;
            CompletionTokens++;
            if (model.Tokenizer.IsEnd(token))
                FinishReason = "stop";
            else if (CompletionTokens == limit)
                FinishReason = "length";

            var text = decoder.Append(token, FinishReason != null);
            return (token, stops.Length == 0 ? text : FilterStops(text));
        }

        private string FilterStops(string text)
        {
            var buffer = pending + text;
            var end = buffer.Length;
            var keep = 0;
            foreach (var stop in stops)
            {
                var index = buffer.IndexOf(stop, StringComparison.Ordinal);
                if (index >= 0)
                {
                    end = Math.Min(end, index);
                    FinishReason = "stop";
                }
                // Hold only the longest suffix which could still complete a stop.
                for (var n = Math.Min(stop.Length - 1, buffer.Length); n > keep; n--)
                {
                    if (buffer.AsSpan(^n..).SequenceEqual(stop.AsSpan(0, n)))
                    {
                        keep = n;
                        break;
                    }
                }
            }

            if (FinishReason != null)
                return buffer[..end];
            pending = buffer[^keep..];
            return buffer[..^keep];
        }
    }
}

internal sealed class ContextLengthException(int context)
    : ArgumentException($"The prompt and output limit must fit the {context}-token context. Try a shorter prompt or a smaller token limit.");
