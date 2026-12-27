namespace Switchyard;

// The single-user, no-tools branch of the Qwen3 hybrid chat template.
// Keep this opt-in. A raw completion and an already rendered prompt are unchanged.
internal sealed class QwenTurn
{
    private bool inside;
    private bool started;
    private bool closed;
    public int ThinkingTokens { get; private set; }
    public bool Unfinished => inside;

    public static void RequireTemplate(Gguf file)
    {
        var template = file.Get("tokenizer.chat_template", "");
        if (file.Get<string>("general.architecture") != "qwen3" ||
            !template.Contains("enable_thinking", StringComparison.Ordinal) ||
            !template.Contains("<|im_start|>", StringComparison.Ordinal) ||
            !template.Contains("<think>", StringComparison.Ordinal) ||
            !template.Contains("</think>", StringComparison.Ordinal))
            throw new NotSupportedException("This mode requires a Qwen3 GGUF with the switchable thinking template.");
    }

    public static string Render(string prompt, bool thinking)
    {
        var prefix = $"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n";
        return thinking ? prefix : prefix + "<think>\n\n</think>\n\n";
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
            if (text == "</think>")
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
        return text;
    }
}
