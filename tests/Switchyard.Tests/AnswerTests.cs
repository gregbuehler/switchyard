namespace Switchyard.Tests;

public class AnswerTests
{
    [Fact]
    public void ThinkingIsLocalAndExplicit()
    {
        Assert.Null(Options.Parse(["run"]).Thinking);
        Assert.Equal(24, DenseModel.DefaultLimit);
        Assert.False(Options.Parse(["run", "--thinking", "off"]).Thinking);
        var enabled = Options.Parse(["run", "--thinking", "on"]);
        Assert.True(enabled.Thinking);
        Assert.Equal(256, enabled.Limit);
        Assert.Equal(18, Options.Parse(["bench", "--tasks", "file", "--max-tokens", "18"]).Limit);
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--thinking", "auto"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--remote", "cpu", "--thinking", "off"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "name", "prompt", "--tasks", "file"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--profile", "--tasks", "file"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", "model", "--thinking", "on"]));
    }

    [Fact]
    public void RenderOneUserTurnWithoutChangingPromptWhitespace()
    {
        const string prefix = "<|im_start|>user\n  hello\n<|im_end|>\n<|im_start|>assistant\n";
        Assert.Equal(prefix, QwenTurn.Render("  hello\n", true));
        Assert.Equal(prefix + "<think>\n\n</think>\n\n", QwenTurn.Render("  hello\n", false));
    }

    [Fact]
    public void ScoringRequiresFinishedAnswerAndExcludesReasoning()
    {
        var turn = new QwenTurn();
        foreach (var text in new[] { "<think>", "\n", "other", " result" })
            Assert.Empty(turn.Accept(text, false));
        Assert.Equal("unfinished", AnswerBenchmark.Score("stop", turn, "", "OK"));
        Assert.Empty(turn.Accept("</think>", false));
        Assert.Empty(turn.Accept("\n\n", false));
        Assert.Equal("OK", turn.Accept("OK", false));
        Assert.Empty(turn.Accept("", true));
        Assert.Equal(5, turn.ThinkingTokens);
        Assert.Equal("correct", AnswerBenchmark.Score("stop", turn, "OK\n", "OK"));
        Assert.Equal("wrong", AnswerBenchmark.Score("stop", turn, "Ok", "OK"));
        Assert.Equal("truncated", AnswerBenchmark.Score("length", turn, "OK", "OK"));
        Assert.Equal("plain", new QwenTurn().Accept("plain", false));
    }

    [Fact]
    public void FailuresConsumeTimeAndTokensEvenIfNoAnswersPass()
    {
        var miss = new AnswerBenchmark.Result("truncated", 3, 12, 12, null, 160);
        var hit = new AnswerBenchmark.Result("correct", 7, 3, 0, 30, 40);
        Assert.Contains("no correct answers", AnswerBenchmark.Summary([miss]));
        var result = AnswerBenchmark.Summary([miss, hit]);
        Assert.Contains("1/2 correct", result);
        Assert.Contains("200.0 ms/correct", result);
        Assert.Contains("15.0 generated tokens/correct", result);
        Assert.Throws<InvalidDataException>(() => AnswerBenchmark.Parse("[]"));
        Assert.Throws<InvalidDataException>(() => AnswerBenchmark.Parse("[{}]"));
        Assert.Throws<InvalidDataException>(() => AnswerBenchmark.Parse("[null]"));
    }
}
