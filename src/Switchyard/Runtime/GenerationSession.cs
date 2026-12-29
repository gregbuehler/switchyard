namespace Switchyard;

internal sealed partial class TransformerModel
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
        Scale(state.Logits, scales.Logits);
        state.Profile?.Output();
    }

    internal Sampling ChatSampling(SamplingOptions options, bool thinking) =>
        options.Resolve(chatTemplate?.Defaults(thinking) ?? throw new NotSupportedException("No chat template."));

    public Session CreateChat(IReadOnlyList<ChatMessage> messages, Reasoning reasoning, SamplingOptions sampling,
        int? limit = null, string[]? stops = null, CancellationToken cancellation = default,
        ToolDefinition[]? tools = null, bool parallelToolCalls = true, string? format = null, OutputSchema? schema = null)
    {
        var template = chatTemplate ?? throw new NotSupportedException("This model has no supported chat template.");
        var thinking = reasoning.Mode ?? false;
        if (thinking && !SupportsThinking)
            throw new ArgumentException("This template supports only direct answers.",
                reasoning.Effort != null ? "reasoning_effort" : "enable_thinking");
        if (!SupportsTools && (tools is { Length: > 0 } || messages.Any(m => m.ToolCalls != null || m.Role == "tool")))
            throw new NotSupportedException("This model does not support tool calls.");
        if (format != null && (thinking || tools is { Length: > 0 } || Tokenizer.Numbers == null || !NumericVocabulary.SupportsFormat(format)))
            throw new ArgumentException("Use integer or time for direct answers without tools.");
        if (schema != null && (format != null || thinking || tools is { Length: > 0 } || stops is { Length: > 0 }))
            throw OutputSchema.Invalid("Use JSON Schema for direct answers without tools, custom stops or numeric formats.");
        var prompt = template.Render(messages, thinking, tools);
        return StartSession(prompt, limit, stops, cancellation, false, ChatSampling(sampling, thinking),
            count => template.Start(reasoning.Limit(count), tools, parallelToolCalls, thinking), format, schema);
    }

    public Session CreateSession(string prompt, int? limit = null, string[]? stops = null,
        CancellationToken cancellation = default, bool legacy = false, Sampling? sampling = null) =>
        StartSession(prompt, limit, stops, cancellation, legacy, sampling ?? Sampling.Greedy, null, null);

    private Session StartSession(string prompt, int? limit, string[]? stops, CancellationToken cancellation,
        bool legacy, Sampling sampling, Func<int, IChatTurn>? startTurn, string? format, OutputSchema? schema = null)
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
        var count = limit ?? Math.Min(startTurn != null ? ChatLimit : DefaultLimit, remaining);
        if (ids.Count == 0 || count <= 0 || count > remaining)
            throw new ContextLengthException(ContextLength);
        return new Session(this, ids, count, stops ?? [], sampling, startTurn?.Invoke(count), format, schema?.Bind(Tokenizer, count));
    }

    public sealed partial class Session
    {
        private readonly TransformerModel model;
        private readonly IReadOnlyList<int> prompt;
        private readonly int limit;
        // The prompt match determines how much private KV the request needs.
        private State? state;
        private DecodeProfile? profile;
        private readonly ITokenDecoder decoder;
        private readonly string[] stops;
        private readonly Sampler sampler;
        private readonly bool greedy;
        public ToolCall[] ToolCalls => Turn?.ToolCalls ?? [];
        public IChatTurn? Turn { get; }
        private string pending = "";
        private int position;
        private int nextInput;
        private PromptCache? continuationCache;
        private string? continuationKey;
        private List<int>? continuation;

        internal Session(TransformerModel model, IReadOnlyList<int> prompt, int limit, string[] stops, Sampling sampling,
            IChatTurn? turn, string? format, OutputGrammar? grammar = null)
        {
            this.model = model;
            this.prompt = prompt;
            this.limit = limit;
            this.stops = stops;
            Turn = turn;
            answerFormat = format;
            this.grammar = grammar;
            greedy = sampling.Temperature == 0 && sampling.RepetitionPenalty == 1;
            sampler = new Sampler(sampling, model.Tokenizer.Count, prompt);
            decoder = model.Tokenizer.CreateDecoder();
        }

        public int PromptTokens => prompt.Count;
        public int CachedTokens { get; private set; }
        internal IReadOnlyList<int> PromptIds => prompt;
        internal int Remaining => limit - CompletionTokens;
        public int CompletionTokens { get; private set; }
        public string? FinishReason { get; private set; }
        internal ReadOnlySpan<float> LastLogits => state?.Logits;
        internal long PrivateKvBytes => state?.Cache.Sum(layer => layer.PrivateBytes) ?? 0;
        internal DecodeProfile? Profile
        {
            set
            {
                profile = value;
                if (state != null)
                    state.Profile = value;
            }
        }
        private readonly string? answerFormat;
        private readonly OutputGrammar? grammar;
        internal bool LearnDuringDecode { get; set; } = true;

        public void Prefill(CancellationToken cancellation, PromptCache? cache = null, string? cacheKey = null)
        {
            if (position != 0)
                throw new InvalidOperationException("This session has already been started.");

            cancellation.ThrowIfCancellationRequested();
            var prefix = cache?.Restore(model, cacheKey, prompt, cancellation);
            CachedTokens = prefix?.Length ?? 0;
            state = new State(model, prompt.Count + limit - 1, prefix, cancellation) { Profile = profile };
            prefix?.Final.Span.CopyTo(state.X);
            state.Prefill(prompt, CachedTokens, PromptTokens, cancellation);
            cancellation.ThrowIfCancellationRequested();
            cache?.Store(cacheKey, prompt, CachedTokens, state.Cache, state.X, cancellation);
            if (cache is { Continuations: true } && Turn != null && model.CanCacheAnswers &&
                stops.Length == 0 && PromptTokens < cache.Capacity)
            {
                continuationCache = cache;
                continuationKey = cacheKey;
                continuation = new List<int>(prompt);
            }
            position = PromptTokens;
        }

        // Consume the last prompt activation first. Later steps consume the previous sample.
        public (int Id, string Text) Decode(CancellationToken cancellation)
        {
            if (state == null || position < PromptTokens || FinishReason != null)
                throw new InvalidOperationException("Decode requires a prefilled, unfinished session.");
            cancellation.ThrowIfCancellationRequested();
            if (CompletionTokens > 0)
            {
                if (CompletionTokens == 1 && LearnDuringDecode && model.rollingCosts != null &&
                    Remaining >= 2 * RollingRouting.Interval)
                    state.Rolling = model.Cuda!.Placement == CudaPlacement.Prefetch
                        ? new PredictiveRouting(model.layers.Length, model.expertCount, model.Cuda.RecordPrediction)
                        : new RollingRouting(model.layers.Length, model.expertCount, model.rollingBenefit,
                            smoothed: model.Cuda.Placement == CudaPlacement.Smoothed);
                model.Forward(state, nextInput, position, cancellation);
                position++;
            }
            int token;
            if (grammar != null && grammar.TryForce(Remaining, out token) ||
                Turn != null && Turn.TryClose(Remaining, out token))
            {
                // Forced tokens must update KV, repetition state and usage.
                sampler.Observe(token);
            }
            else
            {
                model.ProjectLogits(state);
                if (answerFormat != null)
                    model.Tokenizer.Numbers!.MaskFormat(state.Logits, answerFormat, CompletionTokens, nextInput);
                grammar?.Mask(state.Logits, Remaining);
                token = sampler.Next(state.Logits);
            }

            grammar?.Advance(token);
            var result = Commit(token);
            if (continuationCache is { } cache && continuation is { } ids)
            {
                // On EOS the last visible token has already run through
                // Forward. The sampled EOS itself has no KV position.
                if (FinishReason == "stop" && ids.Count > PromptTokens)
                    cache.Store(continuationKey, ids, PromptTokens, state.Cache, state.X, cancellation, continuation: true);
                else if (FinishReason == null && ids.Count < cache.Capacity)
                    ids.Add(token);
                else
                    continuation = null;
            }
            if (FinishReason == null && Remaining >= RollingRouting.Interval && state.Rolling is { } rolling)
            {
                state.Profile?.Start();
                model.RefreshExperts(rolling, cancellation);
                state.Profile?.Placement();
            }
            return result;
        }

        private (int Id, string Text) Commit(int token)
        {
            nextInput = token;
            CompletionTokens++;
            if (model.Tokenizer.IsEnd(token))
                FinishReason = "stop";
            else if (CompletionTokens == limit)
                FinishReason = "length";

            var text = decoder.Append(token, FinishReason != null);
            if (Turn != null)
                text = Turn.Accept(text, model.Tokenizer.IsEnd(token), FinishReason);
            if (stops.Length > 0)
                text = FilterStops(text);
            if (Turn?.ToolCalls.Length > 0)
                FinishReason = "tool_calls";
            if (FinishReason != null && state?.Observations?.EndRequest() is { } trace)
            {
                state.Profile?.Start();
                model.adaptive!.Update(model, trace);
                state.Profile?.Placement();
            }
            return (token, text);
        }

        // A single target pass must keep each position on the same side of
        // the CUDA KV window as ordinary decode. Reserve one correction/bonus.
        private int VerificationBatch
        {
            get
            {
                var size = Math.Min(8, model.Cpu.BatchSize);
                if (model.Cuda is { } gpu && position < gpu.KvTokens)
                    size = Math.Min(size, gpu.KvTokens - position);
                return Math.Min(size, Remaining);
            }
        }
        internal int ProposalCapacity => CompletionTokens == 0 ? 0 : Math.Max(0, VerificationBatch - 1);

        // Score tentative inputs in parallel but advance the logical KV
        // cursor only through the first correction or bonus. Return the
        // matched prefix length and append all committed IDs to tokens.
        internal int Verify(ReadOnlySpan<int> proposals, List<int> tokens, CancellationToken cancellation,
            System.Text.StringBuilder? text = null)
        {
            if (state == null || !greedy || Turn != null || model.Metal != null || model.loop != null ||
                position < PromptTokens || model.Cuda is { Verification: false } ||
                model.rollingCosts != null || model.adaptive != null || model.hybrid && text != null)
                throw new InvalidOperationException("Verification requires a prefilled greedy raw target with fixed CPU or verification-enabled CUDA placement.");
            if (model.hybrid)
                return VerifyHybrid(proposals, tokens, cancellation);
            Span<int> inputs = stackalloc int[Math.Min(8, model.Cpu.BatchSize)];
            var matched = 0;
            while (FinishReason == null)
            {
                var count = Math.Min(VerificationBatch, proposals.Length - matched + 1);
                // The first sample comes directly from the prompt activation.
                if (CompletionTokens == 0 || count == 1)
                {
                    var (token, chunk) = Decode(cancellation);
                    text?.Append(chunk);
                    tokens.Add(token);
                    if (matched == proposals.Length || proposals[matched] != token)
                        break;
                    matched++;
                    continue;
                }

                inputs[0] = nextInput;
                proposals.Slice(matched, count - 1).CopyTo(inputs[1..]);
                var scores = state.ScoreBlock(inputs[..count], position, cancellation);
                for (var i = 0; i < count; i++)
                {
                    cancellation.ThrowIfCancellationRequested();
                    position++;
                    var token = sampler.Next(scores[i]);
                    var chunk = Commit(token).Text;
                    text?.Append(chunk);
                    tokens.Add(token);
                    var accepted = matched < proposals.Length && proposals[matched] == token;
                    if (accepted)
                        matched++;
                    if (!accepted || FinishReason != null)
                    {
                        if (i + 1 < count)
                            model.Cuda?.TruncateKv(state.Cache, position);
                        scores[i].CopyTo(state.Logits, 0);
                        return matched;
                    }
                }
            }
            return matched;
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
