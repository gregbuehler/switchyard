namespace Switchyard;

internal sealed partial class DenseModel
{
    public const int DefaultLimit = 24;
    public const int ChatLimit = 256;

    private void ProjectLogits(State state)
    {
        state.Profile?.Start();
        if (Metal is { } gpu)
            state.MatVec.Multiply(state.X, gpu, state.Logits);
        else
            state.MatVec.Multiply(state.X, output, state.Logits);
        state.Profile?.Output();
    }

    public Session CreateChat(IReadOnlyList<ChatMessage> messages, Reasoning reasoning, SamplingOptions sampling,
        int? limit = null, string[]? stops = null, CancellationToken cancellation = default)
    {
        if (!SupportsChat)
            throw new NotSupportedException("This model does not support Qwen3 chat.");
        var thinking = reasoning.Mode ?? false;
        return CreateSession(QwenTurn.Render(messages, thinking), limit, stops, cancellation,
            sampling: sampling.Resolve(thinking), chat: reasoning);
    }

    public Session CreateSession(string prompt, int? limit = null, string[]? stops = null,
        CancellationToken cancellation = default, bool legacy = false, Sampling? sampling = null, Reasoning? chat = null)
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
        var count = limit ?? Math.Min(chat.HasValue ? ChatLimit : DefaultLimit, remaining);
        if (ids.Count == 0 || count <= 0 || count > remaining)
            throw new ContextLengthException(ContextLength);
        return new Session(this, ids, count, stops ?? [], sampling ?? Sampling.Greedy, chat);
    }

    public sealed class Session
    {
        private readonly DenseModel model;
        private readonly IReadOnlyList<int> prompt;
        private readonly int limit;
        private readonly State state;
        private readonly ITokenDecoder decoder;
        private readonly string[] stops;
        private readonly Sampler sampler;
        public QwenTurn? Turn { get; }
        private string pending = "";
        private int position;
        private int nextInput;

        internal Session(DenseModel model, IReadOnlyList<int> prompt, int limit, string[] stops, Sampling sampling, Reasoning? chat)
        {
            this.model = model;
            this.prompt = prompt;
            this.limit = limit;
            this.stops = stops;
            if (chat is { } reasoning)
                Turn = new QwenTurn((QwenTokenizer)model.Tokenizer, reasoning.Limit(limit));
            sampler = new Sampler(sampling, model.Tokenizer.Count, prompt);
            state = new State(model, prompt.Count + limit - 1);
            decoder = model.Tokenizer.CreateDecoder();
        }

        public int PromptTokens => prompt.Count;
        internal IReadOnlyList<int> PromptIds => prompt;
        internal int Remaining => limit - CompletionTokens;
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
            int token;
            if (Turn != null && Turn.TryClose(Remaining, out token))
            {
                // Forced tokens must update KV, repetition state and usage.
                sampler.Observe(token);
            }
            else
            {
                model.ProjectLogits(state);
                token = sampler.Next(state.Logits);
            }

            nextInput = token;
            CompletionTokens++;
            if (model.Tokenizer.IsEnd(token))
                FinishReason = "stop";
            else if (CompletionTokens == limit)
                FinishReason = "length";

            var text = decoder.Append(token, FinishReason != null);
            if (Turn != null)
                text = Turn.Accept(text, model.Tokenizer.IsEnd(token));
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
