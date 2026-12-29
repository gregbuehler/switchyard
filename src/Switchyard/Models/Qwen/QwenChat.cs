using System.Text;

namespace Switchyard;

internal sealed class QwenChat(QwenTokenizer tokenizer, bool thinkingEnabled, QwenTools? toolTemplate) : IChatTemplate
{
    internal static readonly SamplingDefaults Direct = new(0.7, 20, 0.8);
    internal static readonly SamplingDefaults Thinking = new(0.6, 20, 0.95);
    public SamplingDefaults Defaults(bool thinking) => thinking ? Thinking : Direct;
    public bool SupportsThinking => thinkingEnabled;
    public bool SupportsTools => toolTemplate != null;
    public bool CanCacheAnswers => !thinkingEnabled;

    public static QwenChat? From(Gguf file, QwenTokenizer tokenizer, bool allowDirect)
    {
        if (tokenizer.HasChatMarkers && Switchable(file))
            return new QwenChat(tokenizer, true, QwenTools.From(file));
        return allowDirect && tokenizer.HasRoleMarkers && DirectOnly(file)
            ? new QwenChat(tokenizer, false, CoderTools.From(file)) : null;
    }

    string IChatTemplate.Render(IReadOnlyList<ChatMessage> messages, bool thinking, ToolDefinition[]? tools) =>
        Render(messages, thinking, SupportsThinking, toolTemplate, tools);

    public IChatTurn Start(int? thinkingLimit, ToolDefinition[]? tools, bool parallelToolCalls, bool thinking = false) =>
        new QwenTurn(tokenizer, thinkingLimit, SupportsThinking,
            tools is { Length: > 0 } ? new ToolCallParser(tools, parallelToolCalls, toolTemplate?.Coder == true) : null);

    private static bool Switchable(Gguf file)
    {
        var template = file.Get("tokenizer.chat_template", "");
        return template.Contains("enable_thinking", StringComparison.Ordinal) &&
            template.Contains("<|im_start|>", StringComparison.Ordinal) &&
            template.Contains("<|im_end|>", StringComparison.Ordinal) &&
            template.Contains("<think>", StringComparison.Ordinal) &&
            template.Contains("</think>", StringComparison.Ordinal);
    }

    private static bool DirectOnly(Gguf file)
    {
        var template = file.Get("tokenizer.chat_template", "");
        return template.Contains("<|im_start|>assistant", StringComparison.Ordinal) &&
            template.Contains("<|im_end|>", StringComparison.Ordinal) &&
            !template.Contains("enable_thinking", StringComparison.Ordinal) &&
            !template.Contains("<think>", StringComparison.Ordinal);
    }

    public static string Render(string prompt, bool thinking) => Render([new ChatMessage("user", prompt)], thinking);

    internal static void CheckContent(string content)
    {
        if (content.Contains("<|im_start|>") || content.Contains("<|im_end|>") || content.Contains("<|endoftext|>"))
            throw new ArgumentException("Message content cannot contain Qwen role or end markers.", "messages");
    }

    public static string Render(IReadOnlyList<ChatMessage> messages, bool thinking, bool supportsThinking = true,
        QwenTools? template = null, ToolDefinition[]? tools = null)
    {
        var prompt = new StringBuilder();
        var coder = template?.Coder == true;
        var index = 0;
        var hasSystem = messages.Count > 0 && messages[0].Role is "system" or "developer";
        if (hasSystem || tools is { Length: > 0 })
        {
            prompt.Append("<|im_start|>system\n");
            if (hasSystem)
            {
                var system = messages[index++];
                if (system.ToolCalls != null || system.ToolCallId != null)
                    throw new ArgumentException("Unexpected tool fields in system message.", "messages");
                CheckContent(system.Content);
                prompt.Append(system.Content);
            }
            if (tools is { Length: > 0 })
            {
                if (template == null)
                    throw new ArgumentException("No function template.", "tools");
                if (!hasSystem && coder)
                    prompt.Append(template.DefaultSystem);
                if (hasSystem && !coder)
                    prompt.Append("\n\n");
                template.Render(prompt, tools);
            }
            else
                prompt.Append("<|im_end|>\n");
        }

        var expected = "user";
        HashSet<string>? callIds = null;
        for (; index < messages.Count; index++)
        {
            var message = messages[index];
            var role = message.Role;
            var content = message.Content;
            if (role != expected || message.ToolCallId != null || (message.ToolCalls != null && role != "assistant"))
                throw new ArgumentException("Expected alternating user and assistant messages and matching tool results.", "messages");
            CheckContent(content);
            if (supportsThinking && role == "assistant")
            {
                var end = content.LastIndexOf("</think>", StringComparison.Ordinal);
                if (end >= 0)
                    content = content[(end + "</think>".Length)..].TrimStart('\n');
            }
            if (coder && message.ToolCalls != null)
                content = content.Trim();
            prompt.Append("<|im_start|>").Append(role).Append('\n').Append(content);
            if (message.ToolCalls is { } calls)
            {
                QwenTools.History(prompt, calls, messages, ref index, callIds ??= new(StringComparer.Ordinal), content.Length > 0, template);
                expected = "assistant";
            }
            else
                expected = role == "user" ? "assistant" : "user";
            prompt.Append("<|im_end|>\n");
        }
        if (expected != "assistant")
            throw new ArgumentException("Expected a user message or completed tool results.", "messages");
        prompt.Append("<|im_start|>assistant\n");
        if (supportsThinking && !thinking)
            prompt.Append("<think>\n\n</think>\n\n");
        return prompt.ToString();
    }
}
