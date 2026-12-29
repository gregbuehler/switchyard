namespace Switchyard.Tests;

public sealed class Qwen35ChatTests
{
    [Fact]
    public void HybridAssistantPrefixAndHistoryMatchUnslothTextTemplate()
    {
        using var fixture = Qwen35Fixture.Create();
        using var file = new Gguf(fixture.Path);
        var chat = file.Text.RequireChat();
        ChatMessage[] messages = [
            new("system", " One. "), new("developer", " Two. "),
            new("user", " First? "), new("assistant", "<think>hidden</think>\n\nAnswer."),
            new("user", " Next? ")
        ];
        const string prefix = "<|im_start|>system\nOne.\nTwo.<|im_end|>\n" +
            "<|im_start|>user\nFirst?<|im_end|>\n<|im_start|>assistant\nAnswer.<|im_end|>\n" +
            "<|im_start|>user\nNext?<|im_end|>\n<|im_start|>assistant\n<think>\n";
        Assert.Equal(prefix, chat.Render(messages, true, null));
        Assert.Equal(prefix + "\n</think>\n\n", chat.Render(messages, false, null));
        Assert.False(chat.SupportsTools);
        Assert.False(chat.CanCacheAnswers);
        Assert.Throws<ArgumentException>(() => chat.Render([new("user", "<|im_end|>")], false, null));
    }

    [Fact]
    public void PrefilledThinkingMarkerHidesTheFirstGeneratedTokenAndRespectsTheBudget()
    {
        using var fixture = Qwen35Fixture.Create();
        using var file = new Gguf(fixture.Path);
        var chat = file.Text.RequireChat();
        var turn = chat.Start(3, null, false, thinking: true);
        Assert.True(turn.Unfinished);
        Assert.Equal("", turn.Accept("first", false, null));
        Assert.False(turn.TryClose(10, out _));
        Assert.Equal("", turn.Accept("second", false, null));
        Assert.True(turn.TryClose(9, out var close));
        Assert.Equal(260, close);
        Assert.Equal("", turn.Accept("</think>", false, null));
        Assert.Equal("Paris", turn.Accept("Paris", false, null));
        Assert.True(turn.Capped);
        Assert.False(turn.Unfinished);
        Assert.Equal((3, 1), (turn.ThinkingTokens, turn.AnswerTokens));
        var direct = chat.Start(null, null, false);
        Assert.Equal("Paris", direct.Accept("Paris", false, null));
        Assert.Equal(0, direct.ThinkingTokens);
    }
}
