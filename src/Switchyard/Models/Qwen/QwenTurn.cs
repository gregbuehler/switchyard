namespace Switchyard;

internal sealed class QwenTurn : IChatTurn
{
    private readonly ToolCallParser? parser;
    public ToolCall[] ToolCalls => parser?.Calls ?? [];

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

    public QwenTurn(QwenTokenizer tokenizer, int? limit, bool supportsThinking = true, ToolCallParser? parser = null, bool startsInside = false)
    {
        inside = startsInside;
        this.parser = parser;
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

    public string Accept(string text, bool eos, string? finish = null)
    {
        var visible = FilterThinking(text, eos);
        return parser?.Accept(visible, finish) ?? visible;
    }

    // Qwen3's tokenizer gives each delimiter its own token. Count both
    // delimiters against the generated budget and discard the enclosed text.
    private string FilterThinking(string text, bool eos)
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
