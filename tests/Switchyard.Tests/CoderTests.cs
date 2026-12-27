namespace Switchyard.Tests;

public class CoderTests
{
    private static readonly string ModelPath = Environment.GetEnvironmentVariable("SWITCHYARD_CODER_GGUF") ??
        Path.GetFullPath("../../../../../models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf", AppContext.BaseDirectory);

    private sealed class CoderFactAttribute : FactAttribute
    {
        public CoderFactAttribute(bool cuda = false)
        {
            if (!File.Exists(ModelPath))
                Skip = "Provide the pinned Qwen3-Coder Q4_K_M GGUF to run numerical checks.";
            else if (cuda && Environment.GetEnvironmentVariable("SWITCHYARD_TEST_CUDA") != "1")
                Skip = "Set SWITCHYARD_TEST_CUDA=1 to test CUDA attention.";
        }
    }

    private sealed record Reference(int[] Prompt, Step[] Steps);
    private sealed record Step(int[][] Experts, int[] Ids, float[] Logits);

    [CoderFact]
    public void FullModelTracksIndependentGreedyDecode() => ComparePeer(null);

    [CoderFact(cuda: true)]
    public void CudaAttentionTracksIndependentGreedyDecode() =>
        ComparePeer(new CudaOptions(WeightLimit: 1408L << 20, KvTokens: 64));

    private static void ComparePeer(CudaOptions? cuda)
    {
        using var source = typeof(CoderTests).Assembly.GetManifestResourceStream("coder.json")!;
        var reference = System.Text.Json.JsonSerializer.Deserialize<Reference>(source,
            System.Text.Json.JsonSerializerOptions.Web)!;
        using var file = new Gguf(ModelPath);
        using var model = new TransformerModel(file, cpu: new CpuOptions(threads: Math.Min(8, Environment.ProcessorCount), quantize: true), cuda: cuda);
        var session = model.CreateChat([new("user", "What is 47 times 13 minus 18? Reply with one integer.")],
            new Reasoning(false), new SamplingOptions(Temperature: 0), reference.Steps.Length);
        Assert.Equal(reference.Prompt, session.PromptIds);
        var prefix = reference.Prompt.ToList();
        var routes = new int[48][];
        int matched = 0, overlap = 0, rankOne = 0;
        double squaredError = 0;
        float maxError = 0;
        model.OnRoute = (layer, position, choices) =>
        {
            if (position == prefix.Count - 1)
                routes[layer] = choices.ToArray().Select(x => x.Id).ToArray();
        };
        for (var i = 0; i < reference.Steps.Length; i++)
        {
            var step = reference.Steps[i];
            // After any disagreement evaluate the peer prefix. Never compare
            // distributions or expert IDs conditioned on different text.
            if (matched < i)
                session = new TransformerModel.Session(model, prefix.ToArray(), 1, [], Sampling.Greedy, null, null);
            if (session.CompletionTokens == 0)
                session.Prefill(default);
            if (session.Decode(default).Id == step.Ids[0])
                matched++;
            for (var layer = 0; layer < routes.Length; layer++)
            {
                Assert.NotNull(routes[layer]);
                overlap += routes[layer].Intersect(step.Experts[layer]).Count();
                rankOne += routes[layer][0] == step.Experts[layer][0] ? 1 : 0;
            }
            for (var j = 0; j < step.Ids.Length; j++)
            {
                var error = Math.Abs(session.LastLogits[step.Ids[j]] - step.Logits[j]);
                squaredError += error * error;
                maxError = Math.Max(maxError, error);
            }
            prefix.Add(step.Ids[0]);
            Array.Clear(routes);
        }
        if (cuda != null)
            Assert.True(model.Cuda!.Stats.AttentionTokens > 0);
        var rms = Math.Sqrt(squaredError / (reference.Steps.Length * 8));
        Console.WriteLine($"Peer top-1 {matched}/8, expert overlap {overlap}/3072, first expert {rankOne}/384, top-8 logit RMS {rms:F5}, max {maxError:F5}");
        // Q8 activation block layout differs between the engines. Bound
        // drift separately from the greedy sequence and the FP32 unit test.
        Assert.Equal(8, matched);
        Assert.InRange(overlap, 3000, 3072);
        Assert.InRange(rankOne, 370, 384);
        Assert.InRange(rms, 0, 0.5);
        Assert.InRange(maxError, 0, 1.2f);
    }

    [CoderFact]
    public void FirstLayerMatchesIndependentFp32RoutesAndVocabularyRows()
    {
        using var file = new Gguf(ModelPath);
        var config = new ModelConfig(file);
        var all = LayerPlan.Create(config.Depth);
        var cpu = new CpuOptions();
        Assert.Equal(17982447616L, config.WeightBytes(file, all, cpu));
        Assert.Equal(16307453952L, config.ExpertBytes(file, all, cpu));
        using var model = new TransformerModel(file, new LayerPlan([0], null), cpu);
        Assert.True(model.SupportsChat);
        Assert.False(model.SupportsThinking);
        Assert.Equal([32, 0], model.Tokenizer.Encode("A!"));

        // Reference computed independently using NumPy and the GGUF rows
        // listed in docs/architecture/moe.md. The output head is applied after layer 0.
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
