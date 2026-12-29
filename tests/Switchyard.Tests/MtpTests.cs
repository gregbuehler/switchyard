namespace Switchyard.Tests;

public sealed class MtpTests
{
    [Fact]
    public void OnlyNativeSingleTokenCpuBenchmarksCanUseMtp()
    {
        var options = Options.Parse(["bench", "--mtp"]);
        Assert.True(options.Mtp);
        Assert.Equal(1, options.DraftTokens);
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", "--mtp"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--mtp", "--lookup"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--mtp", "--draft-tokens", "2"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--mtp", "--cuda"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--mtp", "--temperature", "1"]));
        using var fixture = Qwen35Fixture.Create();
        Assert.Throws<NotSupportedException>(() => Benchmark.Run(fixture.Path, options));
        Assert.Throws<NotSupportedException>(() => Benchmark.Run(fixture.Path, Options.Parse(["bench", "--lookup"])));
    }

    [Fact]
    public void PairedVerificationRollsBackRecurrentStateAndOverwritesTentativeKv()
    {
        using var fixture = Qwen35Fixture.Create(mtp: true);
        using var file = new Gguf(fixture.Path);
        using var model = new TransformerModel(file, cpu: new CpuOptions(threads: 1, kvPrecision: KvPrecision.Float16));
        TransformerModel.Session Start()
        {
            var session = model.CreateSession("ABC", 12);
            session.Prefill(default);
            return session;
        }
        var baseline = Start();
        var expected = new List<int>();
        while (baseline.FinishReason == null)
            expected.Add(baseline.Decode(default).Id);

        var actual = Start();
        var ids = new List<int>();
        Assert.Equal(0, actual.Verify([], ids, default));
        Assert.Equal(0, actual.Verify([0], ids, default));
        Assert.Equal(1, actual.Verify([expected[2]], ids, default));
        Assert.Equal(0, actual.Verify([1], ids, default));
        Assert.Equal(1, actual.Verify([expected[5]], ids, default));
        while (actual.FinishReason == null)
            ids.Add(actual.Decode(default).Id);
        Assert.Equal(expected, ids);
        Assert.Equal(baseline.LastLogits.ToArray(), actual.LastLogits.ToArray());
    }

    [Fact]
    public void NativePredictionIdsAndLogitsMatchIndependentCpuPeer()
    {
        using var fixture = Qwen35Fixture.Create(mtp: true);
        using var file = new Gguf(fixture.Path);
        using var model = new TransformerModel(file, cpu: new CpuOptions(threads: 1));
        var session = model.CreateSession("ABC", 48);
        var cursor = session.PrefillMtp(new TransformerModel.MtpHead(model, file), default);

        // llama.cpp a7309679, CPU, FP32 KV, flash off, load_mtp enabled.
        // Feed each actual ID to LLAMA_CONTEXT_TYPE_MTP with the previous
        // trunk llama_get_embeddings_nextn row (zeros at position zero).
        const string expected = "TUEIPQEYKTNYGLRECYGLLLFLPPPHBGOEYMBTUSDLBTUQNVVZ";
        const string predictions = "QIWIJUWUCEWMJKLNLXUKKKNKRRRQEQTNMGNKILFKEKOTTOO";
        float[] scores = [1.2717810f, 1.3547890f, 1.0783300f, 1.1949536f, 0.6954122f, 1.1691201f,
            1.0068083f, 0.9562361f, 1.3249407f, 1.0306708f, 0.9498819f, 1.0776193f];
        for (var i = 0; i < expected.Length; i++)
        {
            Assert.Equal((int)expected[i], session.Decode(default).Id);
            if (i == predictions.Length)
                break;
            var prediction = session.ProposeMtp(cursor, default);
            Assert.Equal((int)predictions[i], prediction);
            if (i < scores.Length)
                Assert.InRange(Math.Abs(cursor.LastLogits[prediction] - scores[i]), 0, 0.0001f);
        }
    }

    [Fact]
    public void NativeDraftTracksCommittedTokensAndNeverExceedsTheLimit()
    {
        using var fixture = Qwen35Fixture.Create(mtp: true);
        using var file = new Gguf(fixture.Path);
        using var model = new TransformerModel(file, cpu: new CpuOptions(threads: 1));
        var head = new TransformerModel.MtpHead(model, file);
        var plan = LayerPlan.Create(file.Config.Depth);
        var bytes = file.Config.WeightBytes(file, plan, model.Cpu, includePrediction: true);
        Assert.Equal(8576L, TransformerModel.MtpHead.ProjectionBytes(file, model.Cpu));
        Assert.True(bytes > fixture.TrunkBytes + 8576);
        Assert.True(file.Config.ExpertBytes(file, plan, model.Cpu, includePrediction: true) >
            file.Config.ExpertBytes(file, plan, model.Cpu));
        TransformerModel.Session Start(int limit) => model.CreateSession("ABC", limit);
        var baseline = Start(48);
        baseline.Prefill(default);
        var expected = new List<int>();
        while (baseline.FinishReason == null)
            expected.Add(baseline.Decode(default).Id);
        var session = Start(48);
        var result = DraftBenchmark.MeasureMtp(session, head);
        Assert.Equal(expected, result.Tokens);
        Assert.Equal("length", session.FinishReason);
        Assert.Equal((45, 1), (result.Proposed, result.Accepted));
        Assert.Equal(48, result.Accepted + result.Rounds);
        Assert.Equal(result.Tokens, DraftBenchmark.MeasureMtp(Start(48), head).Tokens);
        Assert.Equal(0, DraftBenchmark.MeasureMtp(Start(2), head).Proposed);
        Assert.Throws<OperationCanceledException>(() => DraftBenchmark.MeasureMtp(Start(10), head, new CancellationToken(true)));
    }
}
