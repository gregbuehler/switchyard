using System.Text.Json;
using System.Text.Json.Serialization;

namespace Switchyard;

internal sealed record ChatMessage(string Role, string Content,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] ToolCall[]? ToolCalls = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? ToolCallId = null);

internal sealed record ToolDefinition(string Name, string? Description, JsonElement Parameters)
{
    internal static bool ValidName(string? value) => value is { Length: >= 1 and <= 64 } &&
        value.All(c => char.IsAsciiLetterOrDigit(c) || c is '_' or '-');
}

internal sealed record ToolCall(string Id, string Name, string Arguments);

internal sealed record ModelText(ITokenizer Tokenizer, IChatTemplate? Chat = null)
{
    public IChatTemplate RequireChat() => Chat ??
        throw new NotSupportedException("No supported chat template for this model. Use a raw completion.");
}

// One immutable template per model. Every response gets a new output parser.
internal interface IChatTemplate
{
    SamplingDefaults Defaults(bool thinking);
    bool SupportsThinking { get; }
    bool SupportsTools { get; }
    // Only templates that render previous assistant messages with the same
    // token prefix as generation may publish a completed answer.
    bool CanCacheAnswers { get; }
    string Render(IReadOnlyList<ChatMessage> messages, bool thinking, ToolDefinition[]? tools);
    IChatTurn Start(int? thinkingLimit, ToolDefinition[]? tools, bool parallelToolCalls, bool thinking = false);
}

internal interface IChatTurn
{
    int ThinkingTokens { get; }
    int AnswerTokens { get; }
    bool Unfinished { get; }
    bool Capped { get; }
    ToolCall[] ToolCalls { get; }
    bool TryClose(int remaining, out int token);
    string Accept(string text, bool eos, string? finish);
}
