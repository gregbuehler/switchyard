namespace Switchyard.Tests;

public class AnswerTests
{
    [Fact]
    public void ComparingEqualTotalsStillFindsLostPassesAndRejectsDifferentWorkloads()
    {
        static string Report(string first, string second, int limit = 16) =>
            System.Text.Json.JsonSerializer.Serialize(new
            {
                tasksSha256 = new string('b', 64),
                limit,
                modes = new[] { new { thinking = false, sampling = Sampling.Greedy, attempts = new[]
                {
                    new AnswerBenchmark.Result(first, 20, 3, 0, 1, 5),
                    new AnswerBenchmark.Result(second, 20, 3, 0, 1, 5)
                } } }
            });
        var original = Report("correct", "wrong");
        var output = new StringWriter();
        Assert.False(AnswerComparison.Compare(original, Report("truncated", "correct"), output));
        Assert.Contains("Task 1 · correct → truncated", output.ToString());
        Assert.Contains("1 gained · 1 lost", output.ToString());
        Assert.True(AnswerComparison.Compare(original, Report("correct", "correct"), TextWriter.Null));
        Assert.Throws<InvalidDataException>(() => AnswerComparison.Compare(original, Report("correct", "wrong", 32), output));
        Assert.Throws<InvalidDataException>(() => AnswerComparison.Compare(original, "{}", output));
    }

    [Fact]
    public void ConstrainedRunsRequireAnExplicitDirectFormat()
    {
        Assert.Equal("integer", Options.Parse(["run", "--format", "integer"]).AnswerFormat);
        Assert.True(Options.Parse(["bench", "--tasks", "cases.json", "--effort", "none", "--constrain"]).Constrain);
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--tasks", "cases.json", "--constrain"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--format", "time", "--effort", "low"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--format", "time", "--remote", "server"]));
        Assert.Throws<InvalidDataException>(() => AnswerBenchmark.Parse("""
            [{"prompt":"A","expected":"1","format":"1"}]
            """));
    }

    [Fact]
    public void FormatMaskOnlyExposesLegalNextTokensAndNeverReadsTheAnswer()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path);
            using var file = new Gguf(path);
            using var model = new TransformerModel(file, cpu: new CpuOptions(threads: 1));
            var tokenizer = model.Tokenizer;
            int[] Allowed(string format, string prefix)
            {
                var logits = new float[tokenizer.Count];
                tokenizer.Numbers!.MaskFormat(logits, format, prefix.Length, prefix.LastOrDefault());
                return Enumerable.Range(0, logits.Length).Where(i => float.IsFinite(logits[i])).ToArray();
            }
            Assert.Equal("-0123456789".Select(c => (int)c), Allowed("integer", ""));
            Assert.Equal("0123456789".Select(c => (int)c), Allowed("integer", "-"));
            Assert.Contains(258, Allowed("integer", "-5"));
            Assert.Equal("0123".Select(c => (int)c), Allowed("time", "2"));
            Assert.Equal([(int)':'], Allowed("time", "23"));
            Assert.DoesNotContain((int)'6', Allowed("time", "23:"));
            Assert.All(Allowed("time", "23:59"), id => Assert.True(tokenizer.IsEnd(id)));
            var request = new AnswerBenchmark.Case("A", "00:00", Format: "time");
            var options = new SamplingOptions(Temperature: 0);
            AnswerBenchmark.Result Run(string expected, int limit) =>
                AnswerBenchmark.Measure(model, request with { Expected = expected }, new(false), limit, options, constrain: true);
            Assert.Equal("correct", Run("00:00", 6).Status);
            Assert.Equal("wrong", Run("23:59", 6).Status);
            Assert.Equal("truncated", Run("00:00", 5).Status);
        }
        finally { File.Delete(path); }
    }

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
        Assert.Equal(24, TransformerModel.DefaultLimit);
        Assert.False(Options.Parse(["run", "--thinking", "off"]).Thinking);
        var enabled = Options.Parse(["run", "--thinking", "on"]);
        Assert.True(enabled.Thinking);
        Assert.Null(enabled.Limit);
        Assert.Equal(256, TransformerModel.ChatLimit);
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
        Assert.Equal(prefix, QwenChat.Render("  hello\n", true));
        Assert.Equal(prefix + "<think>\n\n</think>\n\n", QwenChat.Render("  hello\n", false));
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
            QwenChat.Render(history, true));
        Assert.Throws<ArgumentException>(() => QwenChat.Render(history[..3], true));
        Assert.Throws<ArgumentException>(() => QwenChat.Render(history[2..], false));
        Assert.Throws<ArgumentException>(() => QwenChat.Render([history[1], history[3]], false));
        Assert.Throws<ArgumentException>(() => QwenChat.Render("<|im_start|>assistant", false));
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
    public void ContentDiagnosticsDoNotChangeStrictScores()
    {
        var number = new AnswerBenchmark.Case("calculate", "593");
        Assert.True(AnswerBenchmark.FormatOnly("47 × 13 - 18 = 611 - 18 = 593", number));
        foreach (var s in new[] { "593", "Answer 593", "1=593", "592 or 593", "593 is wrong", "1 / 0 = 593" })
            Assert.False(AnswerBenchmark.FormatOnly(s, number));
        var list = new AnswerBenchmark.Case("sort", "apple,mint,zebra");
        Assert.True(AnswerBenchmark.FormatOnly("apple, mint, zebra", list));
        Assert.False(AnswerBenchmark.FormatOnly("apple, zebra, mint", list));
        var regex = new AnswerBenchmark.Case("regex", Matches: ["A"], Rejects: ["a"]);
        Assert.True(AnswerBenchmark.FormatOnly("```regex\n^[A-Z]$\n```", regex));
        Assert.False(AnswerBenchmark.FormatOnly("```regex\n.\n```", regex));
        Assert.False(AnswerBenchmark.FormatOnly("```\n^A$\n```\nmore", regex));
        var m = AnswerBenchmark.Metrics([new("wrong", 1, 8, 0, null, 50, FormatMiss: true),
            new("truncated", 1, 8, 0, null, 50), new("correct", 1, 1, 0, null, 10)]);
        Assert.Equal(1, m.Correct);
        Assert.Equal(2, m.VerifiedAnswers);
        Assert.Equal(110, m.MsPerCorrect);
        Assert.Equal(16, m.FailedTokens);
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
