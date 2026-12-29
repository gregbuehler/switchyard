namespace Switchyard.Tests;

public sealed class LookupTests
{
    [Fact]
    public void LongestSuffixWinsThenNewestAndOnlyKnownIdsAreCopied()
    {
        static int[] Propose(int[] ids)
        {
            var index = new SpeculativeDecoding.Lookup(ids, 16, default);
            var result = new int[3];
            return result[..index.Propose(result, default)];
        }
        Assert.Empty(Propose([1, 2, 3, 0, 1, 2, 3]));
        Assert.Equal([5, 6, 7], Propose([0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 8, 0, 1, 2, 3, 4]));
        Assert.Equal([8, 9, 0], Propose([1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 8, 9, 0, 1, 2, 3, 4]));
        Assert.Equal([3], Propose([3, 3, 3, 3, 3]));
        int[] suffix = Enumerable.Range(1, 12).ToArray();
        Assert.Equal([99, 0, 1], Propose([0, .. suffix, 4, .. suffix, 99, 0, .. suffix]));
    }

    [Fact]
    public void CorrectionsReplaceRejectedDraftsInTheIndex()
    {
        var index = new SpeculativeDecoding.Lookup([1, 2, 3, 4], 16, default);
        index.Advance([5, 6, 7], 1, 8, default);
        index.Advance([1, 2, 3], 3, 4, default);
        var result = new int[3];
        Assert.Equal(3, index.Propose(result, default));
        Assert.Equal([5, 8, 1], result);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(8)]
    public void HistoryLookupMatchesGreedyWithBonusesRejectionsAndStops(int batch)
    {
        using var model = TestModel.Load(cpu: new CpuOptions(batchSize: batch));
        var session = model.CreateSession("CCCCABCCC", 24);
        var result = SpeculativeDecoding.Generate(session, null, 3);
        Assert.Equal(Enumerable.Repeat(261, 24), result.Tokens);
        Assert.True(result.Proposed > result.Accepted);
        Assert.True(result.Accepted > 0);
        Assert.Equal(24, result.Accepted + result.Rounds);
        Assert.Equal("length", session.FinishReason);

        var generated = SpeculativeDecoding.Generate(model.CreateSession("C", 20), null, 3);
        Assert.True(generated.Accepted > 0);
        Assert.Equal(Enumerable.Repeat(261, 20), generated.Tokens);
        session = model.CreateSession("CCCCCCCC", 20, ["CCCC"]);
        var stopped = SpeculativeDecoding.Generate(session, null, 3);
        Assert.Equal([261, 261, 261, 261], stopped.Tokens);
        Assert.Equal("stop", session.FinishReason);

        var eos = SpeculativeDecoding.Generate(model.CreateSession(""), null, 3);
        Assert.Equal([259, 260, 2], eos.Tokens);
        Assert.Equal(0, eos.ProposalRounds);
        Assert.Equal(3, eos.Rounds);
        Assert.Throws<OperationCanceledException>(() =>
            SpeculativeDecoding.Generate(model.CreateSession("C"), null, 3, new CancellationToken(true)));
    }

    [Fact]
    public void LookupRequiresExplicitLocalGreedyFixedPlacement()
    {
        Assert.False(Options.Parse(["bench"]).Lookup);
        Assert.Equal(3, Options.Parse(["bench", "--lookup"]).DraftTokens);
        Assert.True(Options.Parse(["bench", "--lookup", "--temperature", "0"]).Lookup);
        Assert.True(Options.Parse(["bench", "--mtp", "--temperature", "0"]).Mtp);
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--lookup", "--temperature", "0", "--top-k", "1"]));
        Assert.True(Options.Parse(["bench", "--cuda", "--lookup"]).Cuda!.Verification);
        Assert.True(Options.Parse(["run", "--lookup"]).Lookup);
        var options = Options.Parse(["run", "--adaptive-lookup", "--draft-tokens", "5", "--cuda"]);
        Assert.True(options.Lookup && options.AdaptiveLookup && options.Cuda!.Verification);
        Assert.Equal(5, options.DraftTokens);
        Assert.True(Options.Parse(["bench", "--adaptive-lookup"]).AdaptiveLookup);
        foreach (var flag in new[] { "--chat", "--lookup", "--tuned" })
            Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--adaptive-lookup", flag]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--lookup", "--remote", "host"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--lookup", "--effort", "none"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--lookup", "--prompt-cache", "10"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--lookup", "--cuda-placement", "smoothed"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--draft-tokens", "4"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", "--lookup"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--lookup", "--draft-tokens", "8"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--lookup", "--batch-size", "1"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--lookup", "--temperature", "1"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--lookup", "--draft-model", "other"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--lookup", "--cuda-placement", "rolling", "--cuda-mib", "4096"]));
    }

    [Fact]
    public void OnlyExpensiveMatchLengthsBackOffAndTheyRetry()
    {
        var controller = new LookupController();
        controller.Record(0, 1, 10);
        for (var i = 0; i < 4; i++)
        {
            controller.Record(4, 2, 23);
            controller.Record(6, 2, 18);
            controller.Record(12, 4, 30);
        }
        for (var i = 0; i < 8; i++)
        {
            Assert.True(controller.ShouldSkip(5));
            Assert.False(controller.ShouldSkip(8));
            Assert.False(controller.ShouldSkip(9));
        }
        Assert.Equal(8, controller.Skipped);
        Assert.False(controller.ShouldSkip(4));
        for (var i = 0; i < 4; i++)
            controller.Record(5, 3, 15);
        Assert.False(controller.ShouldSkip(4));
    }

    [Fact]
    public void StreamingReturnsOnlyCommittedTextAndRespectsStopBoundaries()
    {
        using var model = TestModel.Load();
        foreach (var adaptive in new[] { false, true })
        {
            var chunks = new List<string>();
            var session = model.CreateSession("CCCCABCCC", 24);
            var result = SpeculativeDecoding.Generate(session, null, 3, adaptive: adaptive, write: chunks.Add);
            Assert.Equal(new string('C', 24), string.Concat(chunks));
            Assert.Equal(24, result.Tokens.Length);
            Assert.Contains(chunks, chunk => chunk.Length > 1);
            chunks.Clear();
            session = model.CreateSession("CCCCCCCC", 20, ["CCCC"]);
            var stopped = SpeculativeDecoding.Generate(session, null, 3, adaptive: adaptive, write: chunks.Add);
            Assert.Empty(chunks);
            Assert.Equal(4, stopped.Tokens.Length);
            Assert.Equal("stop", session.FinishReason);
            chunks.Clear();
            var eos = SpeculativeDecoding.Generate(model.CreateSession(""), null, 3, adaptive: adaptive, write: chunks.Add);
            Assert.Equal([259, 260, 2], eos.Tokens);
            Assert.Equal("AB", string.Concat(chunks));
        }
    }

    [Fact]
    public void MoeVerificationIsExactAfterRejectingTentativeRows() => CheckVerification(false);

    [CudaTests.CudaFact]
    public void CudaVerificationIsExactAfterRollbackAndKvWindowCrossing() => CheckVerification(true);

    private static void CheckVerification(bool cuda)
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, active: 3, attention: true, width: 128, expertWidth: 128);
            using var file = new Gguf(path);
            const int window = 14;
            const string prompt = "ABCABCABC";
            using var model = new TransformerModel(file, cpu: new CpuOptions(threads: 1, kvPrecision: KvPrecision.Float16),
                cuda: cuda ? new CudaOptions(KvTokens: window, Graphs: true) { Verification = true } : null);
            TransformerModel.Session Start() => model.CreateSession(prompt, 14);
            var baseline = Start();
            baseline.Prefill(default);
            var ids = new List<int>();
            while (baseline.FinishReason == null)
                ids.Add(baseline.Decode(default).Id);
            Assert.Equal(14, ids.Count);

            var session = Start();
            session.Prefill(default);
            var actual = new List<int> { session.Decode(default).Id };
            Assert.Equal(1, session.Verify([ids[1], (ids[2] + 1) % model.Tokenizer.Count, ids[3]], actual, default));
            Assert.Equal(ids[..3], actual);
            if (cuda)
                Assert.Equal(2, session.ProposalCapacity);
            var before = model.Cuda?.Stats.AttentionTokens;
            Assert.Equal(4, session.Verify([ids[3], ids[4], ids[5], ids[6]], actual, default));
            if (cuda)
                Assert.Equal(3, model.Cuda!.Stats.AttentionTokens - before);
            while (session.FinishReason == null)
                actual.Add(session.Decode(default).Id);
            Assert.Equal(ids, actual);
            Assert.Equal(baseline.FinishReason, session.FinishReason);
            Assert.Equal(ids, SpeculativeDecoding.Generate(Start(), null, 3).Tokens);
            Assert.Equal(ids, SpeculativeDecoding.Generate(Start(), null, 3, adaptive: true).Tokens);
        }
        finally { File.Delete(path); }
    }
}
