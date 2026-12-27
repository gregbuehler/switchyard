namespace Switchyard.Tests;

public class AnswerTests
{
    [Fact]
    public void ConversationTasksValidateEveryStepBeforeRunning()
    {
        var task = Assert.Single(AnswerBenchmark.Parse("""
            [{"system":"Be brief.","prompt":"Say A","expected":"A","followUps":[
              {"prompt":"Find the key","expected":"B","tool":{"name":"lookup","parameters":{},
                "arguments":{"key":"value"},"result":"B"}}]}]
            """));
        Assert.Equal("lookup", Assert.Single(task.FollowUps!).Tool!.Name);
        Assert.Throws<InvalidDataException>(() => AnswerBenchmark.Parse("""
            [{"prompt":"A","expected":"B","followUps":[{"prompt":"No answer"}]}]
            """));
        Assert.Throws<InvalidDataException>(() => AnswerBenchmark.Parse("""
            [{"prompt":"A","expected":"B","tool":{"name":"lookup","parameters":{},"arguments":[],"result":"C"}}]
            """));
        Assert.Throws<InvalidDataException>(() => AnswerBenchmark.Parse("""
            [{"prompt":"A","expected":"B","followUps":[{"prompt":"B","expected":"C","followUps":[]}]}]
            """));
    }

    [Theory]
    [InlineData("none", null)]
    [InlineData("minimal", 16)]
    [InlineData("low", 32)]
    [InlineData("medium", 64)]
    [InlineData("high", 96)]
    [InlineData("xhigh", 112)]
    public void EffortLimitsThinkingWithinOutput(string level, int? expected)
    {
        var options = Options.Parse(["run", "--effort", level, "--max-tokens", "128"]);
        Assert.True(options.Chat);
        Assert.Equal(expected.HasValue, options.Thinking);
        Assert.Equal(expected, options.Reasoning.Limit(128));
        Assert.Equal(expected * 2, options.Reasoning.Limit(256));
        Assert.Equal(expected.HasValue ? 2 : (int?)null, options.Reasoning.Limit(3));
    }

    [Fact]
    public void RejectAmbiguousOrImpossibleEffort()
    {
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--effort", "highest"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--effort", "low", "--thinking", "on"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--effort", "high", "--max-tokens", "2"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--effort", "high"]));
        Assert.False(Options.Parse(["bench", "--tasks", "cases.json", "--effort", "none"]).Thinking);
    }

    [Fact]
    public void ThinkingEnablesChatAndCanBeUsedRemotely()
    {
        Assert.Null(Options.Parse(["run"]).Thinking);
        Assert.Equal(24, DenseModel.DefaultLimit);
        Assert.False(Options.Parse(["run", "--thinking", "off"]).Thinking);
        var enabled = Options.Parse(["run", "--thinking", "on"]);
        Assert.True(enabled.Thinking);
        Assert.Null(enabled.Limit);
        Assert.Equal(256, DenseModel.ChatLimit);
        Assert.Equal(18, Options.Parse(["bench", "--tasks", "file", "--max-tokens", "18"]).Limit);
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--thinking", "auto"]));
        Assert.True(Options.Parse(["run", "--remote", "cpu", "--thinking", "off"]).Chat);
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
    public void RenderHistoryWithOnlyPriorFinalAnswers()
    {
        ChatMessage[] history = [
            new("developer", "Be concise."), new("user", "My ticket is 42."),
            new("assistant", "<think>\nprivate\n</think>\n\nOK"), new("user", " Which ticket? ")
        ];
        Assert.Equal("<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nMy ticket is 42.<|im_end|>\n" +
            "<|im_start|>assistant\nOK<|im_end|>\n<|im_start|>user\n Which ticket? <|im_end|>\n<|im_start|>assistant\n",
            QwenTurn.Render(history, true));
        Assert.Throws<ArgumentException>(() => QwenTurn.Render(history[..3], true));
        Assert.Throws<ArgumentException>(() => QwenTurn.Render(history[2..], false));
        Assert.Throws<ArgumentException>(() => QwenTurn.Render([history[1], history[3]], false));
        Assert.Throws<ArgumentException>(() => QwenTurn.Render("<|im_start|>assistant", false));
    }

    [Fact]
    public void GeneratedPatternsMustPassBothPositiveAndNegativeTests()
    {
        var task = Assert.Single(AnswerBenchmark.Parse("""
            [{"prompt":"Only capital letters","matches":["X","XYZ"],"rejects":["", "a", "aX", "XY!"]}]
            """));
        string Grade(string answer) => AnswerBenchmark.Score("stop", new QwenTurn(), answer, task);
        Assert.Equal("correct", Grade("^[A-Z]+$"));
        Assert.Equal("correct", Grade("^[A-Z][A-Z]*$"));
        Assert.Equal("wrong", Grade(".*"));
        Assert.Equal("wrong", Grade("["));
        Assert.Equal("wrong", Grade(@"(.)\1"));
        Assert.Equal("wrong", Grade(new string('x', 257)));
        Assert.Throws<InvalidDataException>(() => AnswerBenchmark.Parse("""[{"prompt":"Q","matches":["ok"]}]"""));
    }

    [Fact]
    public void ScoringRequiresFinishedAnswerAndExcludesReasoning()
    {
        var turn = new QwenTurn();
        foreach (var text in new[] { "<think>", "\n", "other", " result" })
            Assert.Empty(turn.Accept(text, false));
        Assert.Equal("unfinished", AnswerBenchmark.Score("stop", turn, "", new AnswerBenchmark.Case("question", "OK")));
        Assert.Empty(turn.Accept("</think>", false));
        Assert.Empty(turn.Accept("\n\n", false));
        Assert.Equal("OK", turn.Accept("OK", false));
        Assert.Empty(turn.Accept("", true));
        Assert.Equal(5, turn.ThinkingTokens);
        Assert.Equal("correct", AnswerBenchmark.Score("stop", turn, "OK\n", new AnswerBenchmark.Case("question", "OK")));
        Assert.Equal("wrong", AnswerBenchmark.Score("stop", turn, "Ok", new AnswerBenchmark.Case("question", "OK")));
        Assert.Equal("truncated", AnswerBenchmark.Score("length", turn, "OK", new AnswerBenchmark.Case("question", "OK")));
        Assert.Equal("plain", new QwenTurn().Accept("plain", false));
    }

    [Fact]
    public void IntegerCodeHasBoundedExecutionAndChecksAllCases()
    {
        var task = Assert.Single(AnswerBenchmark.Parse("""
            [{"prompt":"f","category":"arithmetic","integerTests":[[1,2,5],[-3,2,13],[0,5,25]]}]
            """));
        string Grade(string answer) => AnswerBenchmark.Score("stop", new QwenTurn(), answer, task);
        Assert.Equal("correct", Grade("x*x + ( y * y )"));
        Assert.Equal("wrong", Grade("5"));
        foreach (var text in new[] { "1/0", "2147483647+3", "x*x+y*y;", "x*y)", "System.Exit()", "x +", new string('-', 257) })
            Assert.Equal("wrong", Grade(text));
        Assert.True(IntegerExpression.Passes("-x/2 + y%2", [[5, 3, -1]]));
        Assert.Throws<InvalidDataException>(() => AnswerBenchmark.Parse("""[{"prompt":"q","integerTests":[[1,2]]}]"""));
        Assert.Throws<InvalidDataException>(() => AnswerBenchmark.Parse("""[{"prompt":"q","expected":"1","integerTests":[[1,2,3]]}]"""));
    }

    [Fact]
    public void RepetitionIsDiagnosticAndFailuresStayInTheBudget()
    {
        Assert.True(AnswerBenchmark.HasRepeatedTail("prefix" + string.Concat(Enumerable.Repeat("abcd", 12))));
        Assert.False(AnswerBenchmark.HasRepeatedTail("0123456789"));
        Assert.False(AnswerBenchmark.HasRepeatedTail(new string('a', 80) + "b"));
        var metrics = AnswerBenchmark.Metrics([new("wrong", 1, 10, 0, null, 200, RepeatedTail: true),
            new("correct", 2, 3, 0, 10, 100)]);
        Assert.Equal(1, metrics.RepeatedTails);
        Assert.Equal(10, metrics.FailedTokens);
        Assert.Equal(13, metrics.TokensPerCorrect);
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
