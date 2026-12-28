using System.Text.Json;
using System.Text.Json.Serialization;

namespace Switchyard;

internal sealed class RequestError(string message, string code = "invalid_request", string? param = null, int status = 400)
    : Exception(message)
{
    public string Code => code;
    public string? Param => param;
    public int Status => status;
}

internal sealed record ChatRequest(string? Model, ChatRequest.Message?[]? Messages,
    int? MaxCompletionTokens, int? MaxTokens, double? Temperature, double? TopP, int? N,
    int? TopK, double? MinP, double? RepetitionPenalty, int? Seed, string? Rng, bool? EnableThinking, string? ReasoningEffort,
    bool? Stream, ChatRequest.StreamSettings? StreamOptions, bool? Store, bool? CachePrompt, string? PromptCacheKey,
    JsonElement Stop, JsonElement Tools, JsonElement ToolChoice, bool? ParallelToolCalls, ChatRequest.ResponseSettings? ResponseFormat)
{
    public sealed record ResponseSettings(string? Type, SchemaSettings? JsonSchema);
    public sealed record SchemaSettings(string? Name, string? Description, bool? Strict, JsonElement Schema);
    public sealed record Message(string? Role, JsonElement Content, JsonElement ToolCalls, string? ToolCallId);
    public sealed record StreamSettings(bool? IncludeUsage);
    public sealed record Part(string? Type, string? Text);
    private sealed record Definition(string? Type, Signature? Function);
    private sealed record Signature(string? Name, string? Description, JsonElement Parameters, bool? Strict);
    private sealed record Call(string? Id, string? Type, Invocation? Function);
    private sealed record Invocation(string? Name, string? Arguments);

    private static readonly JsonSerializerOptions Json = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow,
        AllowDuplicateProperties = false,
        MaxDepth = 32
    };

    public static async Task<ChatRequest> Read(Stream body, CancellationToken cancellation) =>
        await JsonSerializer.DeserializeAsync<ChatRequest>(body, Json, cancellation)
        ?? throw new RequestError("Expected a JSON object.");

    public TransformerModel.Session Prepare(string servedId, TransformerModel model, CancellationToken cancellation)
    {
        if (string.IsNullOrWhiteSpace(Model))
            throw new RequestError("Specify a model ID.", param: "model");
        if (Model != servedId)
            throw new RequestError("Unknown model. See GET /v1/models.", "model_not_found", "model", 404);
        if (MaxCompletionTokens != null && MaxTokens != null)
            throw new RequestError("Supply only one token limit.", param: "max_tokens");
        if ((MaxCompletionTokens ?? MaxTokens) is <= 0)
            throw new RequestError("The token limit must be positive.", param: "max_completion_tokens");
        if (N is not (null or 1) || Store == true)
            throw new RequestError("Use n=1 and store=false.", "unsupported_option");
        if (StreamOptions != null && Stream != true)
            throw new RequestError("stream_options requires stream=true.", param: "stream_options");

        var disabled = ToolChoice.ValueKind == JsonValueKind.String && ToolChoice.GetString() == "none";
        var emptyTools = Missing(Tools) || (Tools.ValueKind == JsonValueKind.Array && Tools.GetArrayLength() == 0);
        if (!model.SupportsTools && ((!disabled && (!emptyTools || !Missing(ToolChoice))) ||
            Messages?.Any(m => m != null && (m.Role == "tool" || !Missing(m.ToolCalls) || m.ToolCallId != null)) == true))
            throw new RequestError("This completion model does not support tool calls.", "unsupported_tools", "tools");
        if (!Missing(ToolChoice) && !disabled &&
            (ToolChoice.ValueKind != JsonValueKind.String || ToolChoice.GetString() != "auto"))
            throw new RequestError("Only auto and none are supported.", "unsupported_option", "tool_choice");
        var definitions = emptyTools || disabled ? null : ReadDefinitions();

        if (Messages is not { Length: > 0 } || Messages.Any(m => m?.Role == null))
            throw new RequestError("Supply messages with roles.", param: "messages");
        var reasoning = new Reasoning(EnableThinking, ReasoningEffort);
        if (!model.SupportsChat && (EnableThinking.HasValue || reasoning.Mode == true))
            throw new RequestError("This model does not support thinking controls.", "unsupported_option",
                ReasoningEffort == null ? "enable_thinking" : "reasoning_effort");
        if (!model.SupportsChat && Messages is not [{ Role: "user" }])
            throw new RequestError("This model accepts exactly one user message.", param: "messages");
        var messages = Messages.Select(m => ReadMessage(m!)).ToArray();
        var sampling = new SamplingOptions(Temperature, TopK, TopP, MinP, RepetitionPenalty ?? 1, Seed, Rng);
        var stops = ReadStops();
        var limit = MaxCompletionTokens ?? MaxTokens;
        try
        {
            OutputSchema? schema = null;
            if (ResponseFormat is not (null or { Type: "text", JsonSchema: null }))
            {
                if (!model.SupportsChat || ResponseFormat is not { Type: "json_schema", JsonSchema: { } settings } ||
                    !ToolDefinition.ValidName(settings.Name) || settings.Schema.ValueKind != JsonValueKind.Object)
                    throw OutputSchema.Invalid("Use text or a named json_schema on a supported chat model.");
                schema = OutputSchema.Compile(settings.Schema);
            }
            return model.SupportsChat
                ? model.CreateChat(messages, reasoning, sampling, limit, stops, cancellation, definitions, ParallelToolCalls ?? true, schema: schema)
                : model.CreateSession(messages[0].Content, limit, stops, cancellation, sampling: sampling.Resolve());
        }
        catch (ContextLengthException ex)
        {
            throw new RequestError(ex.Message, "context_length_exceeded", "messages");
        }
        catch (ArgumentException ex)
        {
            throw new RequestError(ex.Message, param: ex.ParamName ?? "messages");
        }
    }

    private static bool Missing(JsonElement value) => value.ValueKind is JsonValueKind.Undefined or JsonValueKind.Null;

    private ToolDefinition[] ReadDefinitions()
    {
        if (Tools.ValueKind != JsonValueKind.Array)
            throw new RequestError("Expected an array of functions.", param: "tools");
        return Tools.Deserialize<Definition?[]>(Json)!.Select(tool =>
        {
            if (tool is not { Type: "function", Function: { Name: { } name } signature })
                throw new RequestError("Expected a named function definition.", param: "tools");
            if (signature.Strict == true)
            {
                var schema = signature.Parameters;
                if (schema.ValueKind != JsonValueKind.Object || !schema.TryGetProperty("type", out var root) ||
                    root.ValueKind != JsonValueKind.String || !root.ValueEquals("object"))
                    throw new RequestError("Strict function parameters need an object schema.", "unsupported_option", "tools");
                try
                {
                    // Use the same closed subset as structured answers. Native
                    // calls validate after parsing, before any calls are sent.
                    _ = OutputSchema.Compile(schema);
                }
                catch (ArgumentException)
                {
                    throw new RequestError("Unsupported strict function schema. Use closed objects with all fields required, bounded arrays and supported scalar types.",
                        "unsupported_option", "tools");
                }
            }
            return new ToolDefinition(name, signature.Description, signature.Parameters);
        }).ToArray();
    }

    private static ChatMessage ReadMessage(Message message)
    {
        ToolCall[]? calls = null;
        if (!Missing(message.ToolCalls))
        {
            if (message.Role != "assistant" || message.ToolCalls.ValueKind != JsonValueKind.Array)
                throw new RequestError("Expected assistant function calls.", param: "messages");
            calls = message.ToolCalls.Deserialize<Call?[]>(Json)!.Select(call =>
            {
                if (call is not { Type: "function", Id: { } id, Function: { Name: { } name, Arguments: { } args } })
                    throw new RequestError("Expected a function call with an ID, name and arguments.", param: "messages");
                return new ToolCall(id, name, args);
            }).ToArray();
        }
        var text = calls != null && Missing(message.Content) ? "" : ReadText(message.Content);
        return new ChatMessage(message.Role!, text, calls, message.ToolCallId);
    }

    private static string ReadText(JsonElement content)
    {
        if (content.ValueKind == JsonValueKind.String)
            return content.GetString()!;
        if (content.ValueKind == JsonValueKind.Array && content.GetArrayLength() > 0)
        {
            var parts = content.Deserialize<Part?[]>(Json)!;
            if (parts.All(p => p is { Type: "text", Text: not null }))
                return string.Concat(parts.Select(p => p!.Text));
        }
        throw new RequestError("Expected a string or text parts.", param: "messages");
    }

    private string[] ReadStops()
    {
        if (Missing(Stop))
            return [];
        var values = Stop.ValueKind == JsonValueKind.String
            ? [Stop.GetString()!]
            : Stop.Deserialize<string[]>(Json)!;
        if (values.Length is < 1 or > 4 || values.Any(string.IsNullOrEmpty))
            throw new RequestError("Supply one to four nonempty stop strings.", param: "stop");
        return values;
    }
}
