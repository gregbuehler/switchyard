using System.Text;
using System.Text.RegularExpressions;

namespace Switchyard;

internal static partial class GraniteArchitecture
{
    public static ModelArchitecture Mixture { get; } = new("granitemoe",
        new(RotaryLayout.Adjacent, false, HeadDimensions.InferFromWidth), FeedForwardKind.Routed,
        new("gpt2", "refact", file => new ModelText(
            new BytePairTokenizer(file, Split(), "<|end_of_text|>", normalize: false, sparseBytes: true), GraniteChat.From(file))))
    {
        PerExpertWidth = true,
        ReadScales = ReadScales
    };

    // Refact isolates digits before the GPT-2 split. In particular, a space
    // before a number stays separate from the first digit.
    [GeneratedRegex(@"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?=\p{N})|\s+(?!\S)|\s+", RegexOptions.CultureInvariant)]
    private static partial Regex Split();

    private static TransformerScales ReadScales(Gguf file)
    {
        if (file.Get("granitemoe.expert_shared_feed_forward_length", 0u) != 0 ||
            file.HasTensor("rope_freqs.weight") || file.TensorNames.Any(name =>
                name.Contains("_shexp.", StringComparison.Ordinal) || name.EndsWith(".bias", StringComparison.Ordinal) ||
                name.EndsWith("_q_norm.weight", StringComparison.Ordinal) || name.EndsWith("_k_norm.weight", StringComparison.Ordinal)))
            throw new NotSupportedException("This Granite variant requires additional tensors.");
        float Positive(string field)
        {
            var value = file.Get<float>("granitemoe." + field);
            if (!float.IsFinite(value) || value <= 0)
                throw new InvalidDataException($"Expected a positive, finite Granite {field}.");
            return value;
        }
        var logits = 1 / Positive("logit_scale");
        if (!float.IsFinite(logits))
            throw new InvalidDataException("Granite logit scale is too small.");
        return new(Positive("embedding_scale"), Positive("residual_scale"), logits, Positive("attention.scale"));
    }
}

internal sealed class GraniteChat : IChatTemplate
{
    private const string SystemMessage = "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant.";
    private const string StartMarker = "<|start_of_role|>";
    private const string End = "<|end_of_role|>";
    private const string Stop = "<|end_of_text|>";

    public static GraniteChat? From(Gguf file)
    {
        var template = file.Get("tokenizer.chat_template", "");
        var tokens = file.Get<string[]>("tokenizer.ggml.tokens");
        var types = file.Get<int[]>("tokenizer.ggml.token_type");
        bool Marker(string value)
        {
            var id = Array.IndexOf(tokens, value);
            return id >= 0 && types[id] is 3 or 4;
        }
        return template.Contains(StartMarker + "system" + End) && template.Contains(StartMarker + "assistant") &&
            template.Contains(Stop + " ") && template.Contains("Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM.") &&
            template.Contains(" You are a helpful AI assistant.") && template.Contains("message['content']") &&
            Marker(StartMarker) && Marker(End) && Marker(Stop) && tokens[file.Get<uint>("tokenizer.ggml.eos_token_id")] == Stop
            ? new() : null;
    }

    public SamplingDefaults Defaults(bool thinking) => new(0, 0, 1);
    public bool SupportsTools => false;
    public bool SupportsThinking => false;
    public bool CanCacheAnswers => true;

    public string Render(IReadOnlyList<ChatMessage> messages, bool thinking, ToolDefinition[]? tools)
    {
        var prompt = new StringBuilder();
        void Append(string role, ChatMessage message)
        {
            if (message.ToolCalls != null || message.ToolCallId != null || message.Content.Contains(StartMarker) ||
                message.Content.Contains(End) || message.Content.Contains(Stop))
                throw new ArgumentException("Unexpected tool fields or Granite role markers.", "messages");
            prompt.Append(StartMarker).Append(role).Append(End).Append(message.Content).Append(Stop).Append(' ');
        }
        var i = 0;
        var hasSystem = messages.Count > 0 && messages[0].Role is "system" or "developer";
        Append("system", hasSystem ? messages[i++] : new("system", SystemMessage));
        var expected = "user";
        for (; i < messages.Count; i++)
        {
            if (messages[i].Role != expected)
                throw new ArgumentException("Expected alternating Granite user and assistant messages.", "messages");
            Append(expected, messages[i]);
            expected = expected == "user" ? "assistant" : "user";
        }
        if (expected != "assistant")
            throw new ArgumentException("Expected a final user message.", "messages");
        return prompt.Append(StartMarker).Append("assistant").Append(End).ToString();
    }

    public IChatTurn Start(int? thinkingLimit, ToolDefinition[]? tools, bool parallelToolCalls, bool thinking = false) => new DirectTurn();

    private sealed class DirectTurn : IChatTurn
    {
        public int ThinkingTokens => 0;
        public int AnswerTokens { get; private set; }
        public bool Unfinished => false;
        public bool Capped => false;
        public ToolCall[] ToolCalls => [];
        public bool TryClose(int remaining, out int token)
        {
            token = default;
            return false;
        }
        public string Accept(string text, bool eos, string? finish)
        {
            if (!eos)
                AnswerTokens++;
            return text;
        }
    }
}
