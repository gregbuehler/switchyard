namespace Switchyard.Tests;

public sealed class MoeTests : IDisposable
{
    private readonly string path = Path.GetTempFileName();

    public void Dispose() => File.Delete(path);

    [Fact]
    public void RankingIsStableAndSoftmaxRenormalizesSelectedExperts()
    {
        var choices = new ExpertChoice[3];
        Assert.False(ExpertRouting.TryRank([1, float.NaN, 3], choices));
        Assert.True(ExpertRouting.TryRank([10000, 10001, 9999, 10001, 10000], choices));
        Assert.Equal([new(1, 10001), new(3, 10001), new(0, 10000)], choices);
        ExpertRouting.Select([10000, 10001, 9999, 10001, 10000], choices);
        Assert.Equal([1, 3, 0], choices.Select(c => c.Id));
        Assert.Equal(1 / (2 + Math.Exp(-1)), choices[0].Weight, 6);
        Assert.Equal(choices[0].Weight, choices[1].Weight);
        Assert.Equal(1, choices.Sum(c => c.Weight), 6);
        ExpertRouting.Select([-10000, -9999, -10001], choices);
        Assert.Equal([1, 0, 2], choices.Select(c => c.Id));
        Assert.Throws<InvalidDataException>(() => ExpertRouting.Select([1, float.NaN, 3], choices));
        Assert.Throws<ArgumentException>(() => ExpertRouting.Select([1, 2], choices));
        Assert.Throws<ArgumentException>(() => ExpertRouting.Select([1, 2], []));
    }

    [Theory]
    [InlineData(0, 32)]
    [InlineData(4, 32)]
    [InlineData(2, 33)]
    public void RejectUnsupportedCountsOrShapesBeforeLoading(int active, int width)
    {
        MoeFixture.Write(path, active: active, expertWidth: width);
        using var file = new Gguf(path);
        Assert.Throws<InvalidDataException>(() =>
            new ModelConfig(file).WeightBytes(file, LayerPlan.Create(1), new CpuOptions()));
    }

    [Theory]
    [InlineData(false, false, false)]
    [InlineData(true, false, false)]
    [InlineData(true, true, false)]
    [InlineData(true, true, true)]
    public void GroupedExpertsMatchSerialAndClosedFormLogits(bool packed, bool keepPacked, bool quantize)
    {
        MoeFixture.Write(path, packed);
        using var file = new Gguf(path);
        var config = new ModelConfig(file);
        Assert.Equal((3, 2, 32), (config.ExpertCount, config.ExpertsUsed, config.Hidden));
        var cpu = new CpuOptions(packed: keepPacked, quantize: quantize, batchSize: 7);
        var plan = LayerPlan.Create(1);
        Assert.Equal(9L * 32 * (keepPacked ? 34 : 128), config.ExpertBytes(file, plan, cpu));
        using var model = new TransformerModel(file, cpu: cpu);
        using var serial = new TransformerModel(file, cpu: new CpuOptions(packed: keepPacked, quantize: quantize, batchSize: 1));
        var routes = new List<ExpertChoice[]>();
        model.OnRoute = (layer, position, choices) =>
        {
            Assert.Equal(0, layer);
            Assert.Equal(routes.Count, position);
            routes.Add(choices.ToArray());
        };

        foreach (var prompt in new[] { "ABCABCABCA", "ABCABCAB", "ABCABCABC" })
        {
            routes.Clear();
            var grouped = model.CreateSession(prompt, 3);
            var reference = serial.CreateSession(prompt, 3);
            grouped.Prefill(default);
            reference.Prefill(default);
            Assert.Equal(prompt.Length, routes.Count);
            for (var t = 0; t < prompt.Length; t++)
            {
                var first = prompt[t] - 'A';
                var second = first == 0 ? 1 : 0;
                Assert.Equal([first, second], routes[t].Select(c => c.Id));
                Assert.Equal(1 / (1 + Math.Exp(-1)), routes[t][0].Weight, 6);
            }

            while (grouped.FinishReason == null)
            {
                Assert.Equal(reference.Decode(default), grouped.Decode(default));
                Assert.True(grouped.LastLogits.SequenceEqual(reference.LastLogits));
                if (grouped.CompletionTokens == 1)
                    CheckLogits(grouped.LastLogits, prompt[^1] - 'A', quantize);
            }
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LargerPrefillBatchesPreserveRoutesAndDecodeLogits(bool quantize)
    {
        MoeFixture.Write(path, attention: true, layers: new([14]));
        using var file = new Gguf(path);
        using var baseline = new TransformerModel(file, cpu: new CpuOptions(quantize: quantize));
        using var candidate = new TransformerModel(file, cpu: new CpuOptions(quantize: quantize, batchSize: 128));
        var expected = new List<ExpertChoice>();
        var actual = new List<ExpertChoice>();
        baseline.OnRoute = (_, _, choices) => expected.AddRange(choices);
        candidate.OnRoute = (_, _, choices) => actual.AddRange(choices);
        // Cover an entire large block followed by both serial and grouped remainders.
        foreach (int length in new[] { 128, 129, 139 })
        {
            var prompt = string.Concat(Enumerable.Repeat("ABC", 47))[..length];
            var a = baseline.CreateSession(prompt, 4);
            var b = candidate.CreateSession(prompt, 4);
            expected.Clear();
            actual.Clear();
            a.Prefill(default);
            b.Prefill(default);
            Assert.Equal(length * 2, actual.Count);
            Assert.Equal(expected, actual);
            while (a.FinishReason == null)
            {
                Assert.Equal(a.Decode(default), b.Decode(default));
                Assert.True(a.LastLogits.SequenceEqual(b.LastLogits));
            }
            Assert.Equal(a.FinishReason, b.FinishReason);
        }
    }

    // x is one-hot, so RMSNorm(x) = 4x. A selected expert contributes
    // weight * SiLU(expert ID + 1) * (input ID + 1) to its own channel.
    private static void CheckLogits(ReadOnlySpan<float> logits, int id, bool quantize)
    {
        var result = new double[logits.Length];
        result['A' + id] = 1;
        var best = 1 / (1 + Math.Exp(-1));
        foreach (var expert in new[] { id, id == 0 ? 1 : 0 })
        {
            var gate = expert + 1;
            var p = expert == id ? best : 1 - best;
            result['D' + expert] = p * (id + 1) * gate / (1 + Math.Exp(-gate));
        }
        var scale = Math.Sqrt(32 / (1 + result.Sum(v => v * v)));
        for (var i = 0; i < result.Length; i++)
            Assert.InRange(Math.Abs(result[i] * scale - logits[i]), 0, quantize ? 0.025 : 1e-5);
    }

    [Fact]
    public void DirectOnlyCoderRendersBareAssistantAndReusesPrefix()
    {
        MoeFixture.Write(path);
        using var file = new Gguf(path);
        file.Text.RequireChat();
        using var model = new TransformerModel(file);
        Assert.True(model.SupportsChat);
        Assert.False(model.SupportsThinking);
        ChatMessage[] messages = [new("user", "A")];
        var session = model.CreateChat(messages, default, new(), 2);
        Assert.Equal(model.Tokenizer.Encode("<|im_start|>user\nA<|im_end|>\n<|im_start|>assistant\n"), session.PromptIds);
        var cache = model.CreatePromptCache(64);
        session.Prefill(default, cache);
        var hit = model.CreateChat(messages, new Reasoning(Effort: "none"), new(), 2);
        hit.Prefill(default, cache);
        Assert.Equal(session.PromptTokens, hit.CachedTokens);
        Assert.Throws<ArgumentException>(() => model.CreateChat(messages, new Reasoning(Effort: "low"), new(), 12));
    }
}
