namespace Switchyard.Tests;

public class CoderTests
{
    private static readonly string ModelPath = Environment.GetEnvironmentVariable("SWITCHYARD_CODER_GGUF") ??
        Path.GetFullPath("../../../../../models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf", AppContext.BaseDirectory);

    private sealed class CoderFactAttribute : FactAttribute
    {
        public CoderFactAttribute()
        {
            if (!File.Exists(ModelPath))
                Skip = "Provide the pinned Qwen3-Coder Q4_K_M GGUF to run the first-layer numerical check.";
        }
    }

    [CoderFact]
    public void FirstLayerMatchesIndependentFp32RoutesAndVocabularyRows()
    {
        using var file = new Gguf(ModelPath);
        var config = new DenseConfig(file);
        var all = LayerPlan.Create(config.Depth);
        var cpu = new CpuOptions();
        Assert.Equal(17982447616L, config.WeightBytes(file, all, cpu));
        Assert.Equal(16307453952L, config.ExpertBytes(file, all, cpu));
        using var model = new DenseModel(file, new LayerPlan([0], null), cpu);
        Assert.True(model.SupportsChat);
        Assert.False(model.SupportsThinking);
        Assert.Equal([32, 0], model.Tokenizer.Encode("A!"));

        // Reference computed independently using NumPy and the GGUF rows
        // listed in docs/moe.md. The output head is applied after layer 0.
        int[][] ids = [[106, 50, 48, 49, 47, 58, 4, 22], [45, 22, 114, 47, 65, 98, 102, 108]];
        float[][] weights = [
            [0.25196809f, 0.15658715f, 0.11598285f, 0.10894212f, 0.10061684f, 0.09491153f, 0.08623035f, 0.08476102f],
            [0.30471042f, 0.13282076f, 0.11230157f, 0.09575980f, 0.09559668f, 0.09019635f, 0.08703034f, 0.08158410f]
        ];
        float[][] logits = [
            [1.8819928f, 6.5158396f, -1.339417f, 2.2939382f, 1.623556f],
            [0.739144f, 1.2051288f, -0.36188522f, 0.72364485f, -0.02396444f]
        ];

        foreach (var prompt in new[] { "A", "A!" })
        {
            var seen = 0;
            model.OnRoute = (layer, position, choices) =>
            {
                Assert.Equal(0, layer);
                Assert.Equal(seen++, position);
                Assert.Equal(ids[position], choices.ToArray().Select(choice => choice.Id));
                for (var i = 0; i < choices.Length; i++)
                    Assert.InRange(Math.Abs(choices[i].Weight - weights[position][i]), 0, 1e-5f);
            };
            var session = model.CreateSession(prompt, 1);
            session.Prefill(default);
            session.Decode(default);
            Assert.Equal(prompt.Length, seen);
            var expected = logits[seen - 1];
            for (var i = 0; i < expected.Length; i++)
                Assert.InRange(Math.Abs(session.LastLogits[i] - expected[i]), 0, 0.0002f);
        }
    }
}
