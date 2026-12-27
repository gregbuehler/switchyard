using System.Text;

namespace Switchyard;

internal sealed record ChatMessage(string Role, string Content);

// The text-only branch of the Qwen3 hybrid chat template.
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

    public QwenTurn(QwenTokenizer tokenizer, int? limit)
    {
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

    public static bool Supports(Gguf file)
    {
        var template = file.Get("tokenizer.chat_template", "");
        return file.Get<string>("general.architecture") == "qwen3" &&
            template.Contains("enable_thinking", StringComparison.Ordinal) &&
            template.Contains("<|im_start|>", StringComparison.Ordinal) &&
            template.Contains("<|im_end|>", StringComparison.Ordinal) &&
            template.Contains("<think>", StringComparison.Ordinal) &&
            template.Contains("</think>", StringComparison.Ordinal);
    }

    public static void RequireTemplate(Gguf file)
    {
        if (!Supports(file))
            throw new NotSupportedException("This mode requires a Qwen3 GGUF with the switchable thinking template.");
    }

    public static string Render(string prompt, bool thinking) => Render([new ChatMessage("user", prompt)], thinking);

    public static string Render(IReadOnlyList<ChatMessage> messages, bool thinking)
    {
        var prompt = new StringBuilder();
        var expected = "user";
        foreach (var message in messages)
        {
            var role = message.Role;
            var content = message.Content;
            if (prompt.Length == 0 && role is "system" or "developer")
                role = "system";
            else if (role == expected)
                expected = role == "user" ? "assistant" : "user";
            else
                throw new ArgumentException("Expected alternating user and assistant messages after optional system or developer instructions.");
            if (content.Contains("<|im_start|>") || content.Contains("<|im_end|>") || content.Contains("<|endoftext|>"))
                throw new ArgumentException("Message content cannot contain Qwen role or end markers.");
            if (role == "assistant")
            {
                var end = content.LastIndexOf("</think>", StringComparison.Ordinal);
                if (end >= 0)
                    content = content[(end + "</think>".Length)..].TrimStart('\n');
            }
            prompt.Append("<|im_start|>").Append(role).Append('\n').Append(content).Append("<|im_end|>\n");
        }
        if (expected != "assistant")
            throw new ArgumentException("The last message must be a user message.");
        prompt.Append("<|im_start|>assistant\n");
        if (!thinking)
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
