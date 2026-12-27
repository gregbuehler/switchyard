using System.Text;
using System.Text.Json.Serialization;

namespace Switchyard;

internal sealed record ChatMessage(string Role, string Content,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] ToolCall[]? ToolCalls = null,
    [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string? ToolCallId = null);

// The text-only branches of Qwen3 hybrid and Qwen3-Coder chat templates.
internal sealed class QwenTurn
{
    private bool inside;
    private bool started;
    private bool closed;
    public int ThinkingTokens { get; private set; }
    public int AnswerTokens { get; private set; }
    public bool Unfinished => inside;
    private readonly int? limit;
    private readonly int[] closing = [];
    private int forced;
    public bool Capped => forced > 0;

    public QwenTurn() { }

    public QwenTurn(QwenTokenizer tokenizer, int? limit, bool supportsThinking = true)
    {
        closed = !supportsThinking;
        this.limit = limit;
        if (limit == null)
            return;
        // A bare delimiter in the middle of a sentence can cause the model to
        // continue its partial thought in the answer. Budget the transition too.
        var suffix = tokenizer.ThinkingSuffix();
        closing = limit >= 2 * suffix.Length ? suffix : [tokenizer.ThinkingEnd];
    }

    public bool TryClose(int remaining, out int token)
    {
        token = default;
        if (limit == null || !inside || (ThinkingTokens + closing.Length < limit && remaining > closing.Length + 1))
            return false;
        token = closing[forced++];
        return true;
    }

    public static bool Switchable(Gguf file)
    {
        var template = file.Get("tokenizer.chat_template", "");
        return file.Get<string>("general.architecture") is "qwen3" or "qwen3moe" &&
            template.Contains("enable_thinking", StringComparison.Ordinal) &&
            template.Contains("<|im_start|>", StringComparison.Ordinal) &&
            template.Contains("<|im_end|>", StringComparison.Ordinal) &&
            template.Contains("<think>", StringComparison.Ordinal) &&
            template.Contains("</think>", StringComparison.Ordinal);
    }

    public static bool DirectOnly(Gguf file)
    {
        var template = file.Get("tokenizer.chat_template", "");
        return file.Get<string>("general.architecture") == "qwen3moe" &&
            template.Contains("<|im_start|>assistant", StringComparison.Ordinal) &&
            template.Contains("<|im_end|>", StringComparison.Ordinal) &&
            !template.Contains("enable_thinking", StringComparison.Ordinal) &&
            !template.Contains("<think>", StringComparison.Ordinal);
    }

    public static void RequireTemplate(Gguf file)
    {
        if (!Switchable(file) && !DirectOnly(file))
            throw new NotSupportedException("This mode requires a supported Qwen3 chat template.");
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
                if (hasSystem)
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
            prompt.Append("<|im_start|>").Append(role).Append('\n').Append(content);
            if (message.ToolCalls is { } calls)
            {
                QwenTools.History(prompt, calls, messages, ref index, callIds ??= new(StringComparer.Ordinal), content.Length > 0);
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

    // Qwen3's tokenizer gives each delimiter its own token. Count both
    // delimiters against the generated budget and discard the enclosed text.
    public string Accept(string text, bool eos)
    {
        if (eos)
            return "";
        if (inside)
        {
            ThinkingTokens++;
            // A delimiter can also flush an incomplete UTF-8 fragment.
            if (text.EndsWith("</think>", StringComparison.Ordinal))
            {
                inside = false;
                closed = true;
            }
            return "";
        }
        if (!started)
        {
            if (!closed && text == "<think>")
            {
                inside = true;
                ThinkingTokens++;
                return "";
            }
            if (string.IsNullOrWhiteSpace(text))
                return "";
            started = true;
        }
        AnswerTokens++;
        return text;
    }
}
