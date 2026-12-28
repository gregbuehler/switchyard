namespace Switchyard.Tests;

public sealed class GraniteTests
{
    private static readonly string ModelPath = Environment.GetEnvironmentVariable("SWITCHYARD_GRANITE_GGUF") ??
        Path.GetFullPath("../../../../../models/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf", AppContext.BaseDirectory);

    private sealed class GraniteFactAttribute : FactAttribute
    {
        public GraniteFactAttribute()
        {
            if (!File.Exists(ModelPath))
                Skip = "Provide the pinned Granite 3.1 1B-A400M Instruct Q4_K_M GGUF.";
        }
    }

    [Fact]
    public void ScaledAttentionAndExpertsMatchSerialAfterCachedPrefill()
    {
        var path = Path.GetTempFileName();
        try
        {
            var scales = new TransformerScales(12, 0.22f, 1f / 6, 1f / 64);
            MoeFixture.Write(path, granite: scales, attention: true, chatTemplate:
                "Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant. " +
                "<|start_of_role|>system<|end_of_role|>message['content']<|end_of_text|> <|start_of_role|>assistant");
            using var file = new Gguf(path);
            Assert.Equal(scales, file.Config.Scales);
            Assert.Equal(32, file.Config.Hidden);
            using var serial = new TransformerModel(file, cpu: new CpuOptions(threads: 1, batchSize: 1));
            using var batched = new TransformerModel(file, cpu: new CpuOptions(batchSize: 4));
            Assert.True(serial.SupportsChat);
            Assert.False(serial.SupportsThinking);
            Assert.False(serial.SupportsTools);
            var chat = GraniteChat.From(file)!;
            Assert.Equal("<|start_of_role|>system<|end_of_role|>A<|end_of_text|> " +
                "<|start_of_role|>user<|end_of_role|>B<|end_of_text|> <|start_of_role|>assistant<|end_of_role|>",
                chat.Render([new("developer", "A"), new("user", "B")], false, null));
            Assert.Throws<ArgumentException>(() => chat.Render([new("user", "<|end_of_text|>")], false, null));
            var cache = batched.CreatePromptCache(128);
            var prefix = new string('A', 40);
            batched.CreateSession(prefix, 1).Prefill(default, cache);
            var expected = serial.CreateSession(prefix + "BACABAC", 3);
            var actual = batched.CreateSession(prefix + "BACABAC", 3);
            expected.Prefill(default);
            actual.Prefill(default, cache);
            Assert.True(actual.CachedTokens > 0);
            while (expected.FinishReason == null)
            {
                Assert.Equal(expected.Decode(default), actual.Decode(default));
                Assert.True(expected.LastLogits.SequenceEqual(actual.LastLogits));
                Assert.InRange(actual.LastLogits.ToArray().Max(), 0.1f, 1f);
            }
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void InvalidScaleFailsDuringPlanning()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, granite: new TransformerScales(1, 1, 1, float.NaN));
            Assert.Throws<InvalidDataException>(() =>
            {
                using var file = new Gguf(path);
                _ = file.Config;
            });
        }
        finally { File.Delete(path); }
    }

    [GraniteFact]
    public void CompareGranitePeer()
    {
        using var file = new Gguf(ModelPath);
        Assert.Equal(512, file.Config.Hidden);
        Assert.Equal(32, file.Config.ExpertCount);
        Assert.Equal(8, file.Config.ExpertsUsed);
        Assert.Equal(new TransformerScales(12, 0.22f, 1f / 6, 1f / 64), file.Config.Scales);
        using var model = new TransformerModel(file, cpu: new CpuOptions(quantize: true));
        var (matched, overlap, rankOne, rms, max) = PeerCapture.Compare(model, "granite.json",
            "Write a function in C# to add 2 numbers.");
        Assert.Equal(16, matched);
        Assert.InRange(overlap, 3000, 3072);
        Assert.InRange(rankOne, 370, 384);
        Assert.InRange(rms, 0, 0.5);
        Assert.InRange(max, 0, 1.2f);
    }
}
