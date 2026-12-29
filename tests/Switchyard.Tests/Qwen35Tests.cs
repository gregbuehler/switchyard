namespace Switchyard.Tests;

public sealed class Qwen35Tests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PlanCountsOnlyTrunkWeightsAndFullAttentionKv(bool mtp)
    {
        using var fixture = Qwen35Fixture.Create(mtp);
        using var file = new Gguf(fixture.Path);
        var config = file.Config;
        Assert.Equal((2, mtp ? 1 : 0), (config.Depth, config.MtpDepth));
        Assert.True(config.IsRecurrent(0));
        Assert.False(config.IsRecurrent(1));
        Assert.False(config.IsRecurrent(2));
        var plan = LayerPlan.Create(config.Depth);
        var cpu = new CpuOptions(kvPrecision: KvPrecision.Float16);
        Assert.Equal(fixture.TrunkBytes, config.WeightBytes(file, plan, cpu));
        if (mtp)
        {
            Assert.Equal(fixture.TotalBytes, config.WeightBytes(file, plan, cpu, includePrediction: true));
            Assert.Equal(3 * config.ExpertBytes(file, plan, cpu) / 2,
                config.ExpertBytes(file, plan, cpu, includePrediction: true));
        }
        else
            Assert.Throws<NotSupportedException>(() => config.WeightBytes(file, plan, cpu, includePrediction: true));
        Assert.Equal(DeltaNet.StateBytes(config), config.RecurrentBytes(plan));
        Assert.Equal(64L, config.KvBytesPerToken(plan, cpu));
        using var model = new TransformerModel(file, cpu: cpu);
        Assert.Equal(64L, model.KvBytesPerToken);
        var session = model.CreateSession("ABC", 3);
        session.Prefill(default);
        Assert.Equal(5 * 64L, session.PrivateKvBytes);
    }

    [Fact]
    public void RejectIncompleteStateAndInvalidShapes()
    {
        using var fixture = Qwen35Fixture.Create();
        using var file = new Gguf(fixture.Path);
        using var model = new TransformerModel(file);
        Assert.False(model.SupportsPromptCache);
        Assert.Null(model.CreatePromptCache(0));
        Assert.Throws<NotSupportedException>(() => model.CreatePromptCache(200));
        Assert.Throws<NotSupportedException>(() => new TransformerModel(file, metalOutput: true));
        var config = file.Config;
        foreach (var plan in new[] { LayerPlan.Create(2, skip: "0"), LayerPlan.Create(2, loop: "0-1") })
            Assert.Throws<NotSupportedException>(() => config.WeightBytes(file, plan, model.Cpu));
        using var bad = Qwen35Fixture.Create(rotary: 17);
        using var shape = new Gguf(bad.Path);
        Assert.Throws<NotSupportedException>(() => shape.Config);
        using var wrong = Qwen35Fixture.Create(interval: 1);
        using var layout = new Gguf(wrong.Path);
        Assert.Throws<InvalidDataException>(() => layout.Config.WeightBytes(layout, LayerPlan.Create(2), model.Cpu));
    }

    [Fact]
    public void InterleavedSessionsAndSerialPrefillHaveIndependentRecurrentHistory()
    {
        using var fixture = Qwen35Fixture.Create(mtp: true);
        using var file = new Gguf(fixture.Path);
        using var model = new TransformerModel(file);
        using var serial = new TransformerModel(file, cpu: new CpuOptions(threads: 1, batchSize: 1));
        var a = model.CreateSession("ABCADA", 4);
        var b = model.CreateSession("BBBBBA", 4);
        var other = serial.CreateSession("ABCADA", 4);
        a.Prefill(default);
        b.Prefill(default);
        other.Prefill(default);
        for (int i = 0; i < 4; i++)
        {
            b.Decode(default);
            Assert.Equal(other.Decode(default), a.Decode(default));
            Assert.True(other.LastLogits.SequenceEqual(a.LastLogits));
            Assert.False(b.LastLogits.SequenceEqual(a.LastLogits));
            Assert.All(a.LastLogits.ToArray(), logit => Assert.True(float.IsFinite(logit)));
        }
    }

    [Fact]
    public void TrunkLogitsMatchIndependentFloat64Calculation()
    {
        // NumPy reference with [head, key, value] delta state, complex-valued
        // rotation of the first 8 channels and separately gated shared MLPs.
        // Sample output rows A,E,I,M,Q,U,Y after six inputs and three decodes.
        double[][] reference =
        [
            [0.30773823, 0.00877016, -0.78653086, -0.51848993, -0.06358427, 0.81243046, 1.12343661],
            [-0.07147051, -1.03277967, -0.50693171, -0.48469919, 0.02226222, 0.50598019, 0.50543931],
            [0.24019086, -1.258779, -0.13807249, 0.42303284, 0.28283476, 1.15251361, -0.1912383],
            [-1.4343105, 0.50263033, -0.38552771, -0.38355466, -1.1043072, -1.10842118, -0.12574123]
        ];
        using var fixture = Qwen35Fixture.Create();
        using var file = new Gguf(fixture.Path);
        using var model = new TransformerModel(file);
        var session = model.CreateSession("ABCADA", 4);
        session.Prefill(default);
        for (var t = 0; t < reference.Length; t++)
        {
            Assert.Equal((int)"JFUG"[t], session.Decode(default).Id);
            for (var i = 0; i < reference[t].Length; i++)
                Assert.InRange(Math.Abs(session.LastLogits['A' + 4 * i] - reference[t][i]), 0, 2e-4);
        }
    }

    [Fact]
    public void QueryAndGateAreInterleavedPerHead()
    {
        float[] packed = [2, 3, 0, MathF.Log(3), 5, 7, -MathF.Log(3), 0];
        float[] values = new float[4];
        Qwen35Architecture.UnpackQueries(packed, values, 2);
        Assert.Equal([2f, 3f, 5f, 7f], values);
        Qwen35Architecture.GateAttention(packed, values, 2);
        float[] expected = [1f, 2.25f, 1.25f, 3.5f];
        for (var i = 0; i < values.Length; i++)
            Assert.Equal(expected[i], values[i], 5);
    }
}
