namespace Switchyard;

// The hybrid Qwen releases include the opening thinking marker in the
// assistant prefix. The marker consumes prompt space, not output budget.
internal sealed class Qwen35Text(QwenTokenizer tokenizer) : IChatTemplate
{
    internal static TextProfile Profile { get; } = new("gpt2", "qwen35", file =>
    {
        var text = new QwenTokenizer(file, combiningMarks: true);
        var template = file.Get("tokenizer.chat_template", "");
        var chat = text.HasChatMarkers && template.Contains("enable_thinking", StringComparison.Ordinal) &&
            template.Contains("<|im_start|>assistant", StringComparison.Ordinal) &&
            template.Contains("<think>\\n", StringComparison.Ordinal) &&
            template.Contains("</think>", StringComparison.Ordinal);
        return new ModelText(text, chat ? new Qwen35Text(text) : null);
    });

    public SamplingDefaults Defaults(bool thinking) => thinking ? QwenChat.Thinking : QwenChat.Direct;
    public bool SupportsThinking => true;
    public bool SupportsTools => false;
    public bool CanCacheAnswers => false;

    public string Render(IReadOnlyList<ChatMessage> messages, bool thinking, ToolDefinition[]? tools)
    {
        if (tools is { Length: > 0 })
            throw new NotSupportedException("This hybrid template supports text chat only.");
        var trimmed = messages.Select(m => m with { Content = m.Content.Trim() }).ToList();
        if (trimmed.Count >= 2 && trimmed[0].Role is "system" or "developer" &&
            trimmed[1].Role is "system" or "developer")
        {
            trimmed[0] = trimmed[0] with { Content = trimmed[0].Content + "\n" + trimmed[1].Content };
            trimmed.RemoveAt(1);
        }
        if (trimmed.Count > 0 && trimmed[0].Role is "system" or "developer" && trimmed[0].Content.Length == 0)
            trimmed.RemoveAt(0);
        return QwenChat.Render(trimmed, thinking) + (thinking ? "<think>\n" : "");
    }

    public IChatTurn Start(int? thinkingLimit, ToolDefinition[]? tools, bool parallelToolCalls, bool thinking = false) =>
        new QwenTurn(tokenizer, thinkingLimit, thinking, startsInside: thinking);
}
