namespace Switchyard.Tests;

public class SessionTests : IDisposable
{
    private readonly TransformerModel model = TestModel.Load();

    public void Dispose() => model.Dispose();

    [Fact]
    public void TokensAndEos()
    {
        var session = model.CreateSession("");
        session.Prefill(default);
        Assert.Equal((259, "A"), session.Decode(default));
        Assert.Equal((260, "B"), session.Decode(default));
        Assert.Equal((2, ""), session.Decode(default));
        Assert.Equal("stop", session.FinishReason);
        Assert.Equal(3, session.CompletionTokens);
        Assert.Throws<InvalidOperationException>(() => session.Decode(default));
    }

    [Fact]
    public void Utf8FallbackEmitsCompleteRunes()
    {
        var decoder = model.Tokenizer.CreateDecoder();
        var ids = model.Tokenizer.Encode("🐦").Skip(1).ToArray();
        Assert.Equal(4, ids.Length);
        foreach (var id in ids[..^1])
            Assert.Empty(decoder.Append(id, false));
        Assert.Equal("🐦", decoder.Append(ids[^1], true));
        Assert.Equal("\uFFFD", decoder.Append(ids[0], true));
    }

    [Fact]
    public void StopAcrossTokensAndUnmatchedPrefix()
    {
        var session = model.CreateSession("", stops: ["AB"]);
        session.Prefill(default);
        Assert.Empty(session.Decode(default).Text);
        Assert.Empty(session.Decode(default).Text);
        Assert.Equal("stop", session.FinishReason);

        session = model.CreateSession("", 1, ["AB"]);
        session.Prefill(default);
        Assert.Equal("A", session.Decode(default).Text);
        Assert.Equal("length", session.FinishReason);
    }

    [Fact]
    public void ContextIncludesBosAndExplicitLimit()
    {
        Assert.Throws<ContextLengthException>(() => model.CreateSession("C", 127));
        var session = model.CreateSession(new string('C', 126));
        session.Prefill(default);
        Assert.Equal("C", session.Decode(default).Text);
        Assert.Equal("length", session.FinishReason);
    }

    [Fact]
    public void CancellationLeavesWeightsReusable()
    {
        var cancelled = new CancellationToken(true);
        var session = model.CreateSession("CC");
        Assert.Throws<OperationCanceledException>(() => session.Prefill(cancelled));
        session = model.CreateSession("C");
        session.Prefill(default);
        session.Decode(default);
        Assert.Throws<OperationCanceledException>(() => session.Decode(cancelled));
        var next = model.CreateSession("A");
        next.Prefill(default);
        Assert.Equal("B", next.Decode(default).Text);
    }

    [Fact]
    public void TruncatedModelFailsToLoad() =>
        Assert.Throws<InvalidDataException>(() => TestModel.Load(truncate: true));
}
