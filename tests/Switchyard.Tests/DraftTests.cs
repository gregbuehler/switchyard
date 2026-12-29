namespace Switchyard.Tests;

public class DraftTests
{
    [Theory]
    [InlineData(null, 3, 1, 3, 3)]
    [InlineData(null, 2, 1, 2, 2)]
    [InlineData(null, 1, 2, 2, 2)]
    [InlineData(0, 3, 2, 5, 2)]
    [InlineData(1, 3, 2, 4, 2)]
    [InlineData(2, 3, 1, 3, 2)]
    public void GreedyTargetControlsEosAndCorrections(int? mismatch, int width, int rounds, int proposed, int accepted)
    {
        using var target = TestModel.Load();
        using var draft = TestModel.Load(mismatch: mismatch);
        var session = target.CreateSession("");
        var result = SpeculativeDecoding.Generate(session, draft, width);
        Assert.Equal([259, 260, 2], result.Tokens);
        Assert.Equal((rounds, proposed, accepted), (result.Rounds, result.Proposed, result.Accepted));
        Assert.Equal("stop", session.FinishReason);
    }

    [Fact]
    public void NoBonusBeyondStopsOrBudget()
    {
        using var target = TestModel.Load();
        using var draft = TestModel.Load();
        var session = target.CreateSession("C", 5);
        var limited = SpeculativeDecoding.Generate(session, draft, 2);
        Assert.Equal(5, limited.Tokens.Length);
        Assert.Equal(2, limited.Rounds);
        Assert.Equal("length", session.FinishReason);
        session = target.CreateSession("C", 8, ["CCCC"]);
        var stopped = SpeculativeDecoding.Generate(session, draft, 2);
        Assert.Equal(4, stopped.Tokens.Length);
        Assert.Equal(2, stopped.Rounds);
        Assert.Equal("stop", session.FinishReason);
        Assert.Throws<OperationCanceledException>(() =>
            SpeculativeDecoding.Generate(target.CreateSession("C"), draft, 2, new CancellationToken(true)));
    }

    [Fact]
    public void VerificationRejectsSamplingEvenWhenCalledOutsideTheCli()
    {
        using var model = TestModel.Load();
        var session = model.CreateSession("C", 8, sampling: new SamplingOptions(Temperature: 1).Resolve());
        session.Prefill(default);
        Assert.Throws<InvalidOperationException>(() => session.Verify([261], [], default));
    }

    [Fact]
    public void ProbeIsExclusiveToGreedyBenchmarks()
    {
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--draft-tokens", "3"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--draft-model", "x", "--draft-tokens", "0"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--draft-model", "x", "--temperature", "1"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--draft-model", "x", "--tasks", "cases.json"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", "y", "--draft-model", "x"]));
    }
}
