using System.Net.Http.Json;
using System.Text;
using System.Text.Json;

namespace Switchyard.Tests;

public class QwenTests
{
    internal static readonly string ModelPath = Path.GetFullPath(
        "../../../../../models/Qwen3-0.6B-Q8_0.gguf", AppContext.BaseDirectory);

    private sealed class QwenFactAttribute : FactAttribute
    {
        public QwenFactAttribute()
        {
            if (!File.Exists(ModelPath))
                Skip = "Download the Qwen3-0.6B benchmark fixture from the README.";
        }
    }

    [QwenFact]
    public void WorkflowScoresBothTurnsAndChargesRepeatedPromptWork()
    {
        using var file = new Gguf(ModelPath);
        using var model = new TransformerModel(file, cpu: new CpuOptions(quantize: true));
        var task = new AnswerBenchmark.Case("Reply with OK.", "OK.",
            FollowUps: [new("Reply with OK.", "OK.")]);
        var result = AnswerBenchmark.Measure(model, task, new Reasoning(false), 16,
            new SamplingOptions(0), model.CreatePromptCache(128));
        Assert.Equal("correct", result.Status);
        Assert.Equal(2, result.Requests);
        Assert.Equal(2, result.CompletedTurns);
        Assert.InRange(result.Cached, 1, result.Prompt - 1);
        Assert.True(result.TotalMs >= result.FirstAnswerMs);
    }

    [QwenFact]
    public void BatchedAndCachedSuffixesPreserveFullVocabularyAndSampling()
    {
        using var file = new Gguf(ModelPath);
        foreach (var precision in Enum.GetValues<KvPrecision>())
        {
            using var serial = new TransformerModel(file, cpu: new CpuOptions(quantize: true, kvPrecision: precision, batchSize: 1));
            using var batched = new TransformerModel(file, cpu: new CpuOptions(quantize: true, kvPrecision: precision, batchSize: 5));
            var cache = batched.CreatePromptCache(32);
            const string initial = "Once upon a time in a quiet village";
            Compare(initial, 0);
            Compare(initial, 8);
            Compare(initial + " there lived a small bird.", 8);
            Compare("Once upon a time", 3);
            Compare("Once upon a different day", 3);

            void Compare(string prompt, int hits)
            {
                var sampling = new SamplingOptions(0.7, 20, 0.8, Seed: 42).Resolve();
                var expected = serial.CreateSession(prompt, 3, sampling: sampling);
                var actual = batched.CreateSession(prompt, 3, sampling: sampling);
                expected.Prefill(default);
                actual.Prefill(default, cache);
                Assert.Equal(hits, actual.CachedTokens);
                while (expected.FinishReason == null)
                {
                    Assert.Equal(expected.Decode(default), actual.Decode(default));
                    Assert.True(expected.LastLogits.SequenceEqual(actual.LastLogits));
                }
                Assert.Equal(expected.FinishReason, actual.FinishReason);
            }
        }
    }

    [QwenFact]
    public void RejectedSpeculationCannotLeakTentativeKvIntoLaterTokens()
    {
        using var file = new Gguf(ModelPath);
        using var model = new TransformerModel(file, cpu: new CpuOptions(quantize: true, kvPrecision: KvPrecision.Float16));
        var baseline = model.CreateSession("Once upon a time", 16);
        var target = model.CreateSession("Once upon a time", 16);
        baseline.Prefill(default);
        target.Prefill(default);
        var expected = new List<int>();
        while (baseline.FinishReason == null)
            expected.Add(baseline.Decode(default).Id);
        Assert.Equal(16, expected.Count);

        var actual = new List<int>();
        var guesses = expected.Take(8).ToArray();
        guesses[2]++;
        Assert.Equal(2, target.Verify(guesses, actual, default));
        Assert.Equal(3, actual.Count);
        Assert.Equal(10, target.Verify(expected.Skip(3).Take(10).ToArray(), actual, default));
        Assert.Equal(14, actual.Count);
        Assert.Equal(2, target.Verify(expected.Skip(14).ToArray(), actual, default));
        Assert.Equal(expected, actual);
        Assert.True(baseline.LastLogits.SequenceEqual(target.LastLogits));
        Assert.Equal(baseline.FinishReason, target.FinishReason);
    }

    [QwenFact]
    public void ByteLevelBpeMatchesPublishedTokenizer()
    {
        using var file = new Gguf(ModelPath);
        file.Text.RequireChat();
        var tokenizer = new QwenTokenizer(file);
        // IDs from the official tokenizer.json with Hugging Face tokenizers.
        Check("Once upon a time", [12522, 5193, 264, 882]);
        Check("Hello 🌍\n你好", [9707, 11162, 234, 235, 198, 108386]);
        Check("I'M a test. 42\n\n", [40, 27603, 264, 1273, 13, 220, 19, 17, 271]);
        Check("  École\t猫🐦", [220, 28024, 55645, 197, 100472, 146978]);
        Check("def fib(n):\n    return", [750, 15801, 1445, 982, 262, 470]);
        Check(" Say 'yes'.\n  Next  ", [24917, 364, 9693, 23569, 220, 9295, 256]);
        Check("A𐐀b 𝟜𝟝!", [32, 123934, 238, 222, 65, 220, 56252, 253, 250, 56252, 253, 251, 0]);
        Check("e\u0301", [963]);
        Check("<think>\n</think>", [151667, 198, 151668]);
        // Input contains the user turn terminator. Output decoding suppresses it.
        int[] prefix = [151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198];
        Assert.Equal(prefix, tokenizer.Encode(QwenChat.Render("Hello", true)));
        Assert.Equal([.. prefix, 151667, 271, 151668, 271], tokenizer.Encode(QwenChat.Render("Hello", false)));
        Assert.Empty(tokenizer.CreateDecoder().Append(151645, true));
        Assert.True(tokenizer.IsEnd(151645));
        Assert.True(tokenizer.IsEnd(151643));

        void Check(string text, int[] expected)
        {
            Assert.Equal(expected, tokenizer.Encode(text));
            var decoder = tokenizer.CreateDecoder();
            var result = new StringBuilder();
            for (var i = 0; i < expected.Length; i++)
                result.Append(decoder.Append(expected[i], i == expected.Length - 1));
            Assert.Equal(text.Normalize(), result.ToString());
        }
    }

    [QwenFact]
    public async Task ChatHistoryAndSamplingMatchAcrossLocalJsonAndSse()
    {
        using var file = new Gguf(ModelPath);
        using var model = new TransformerModel(file);
        await using var app = Service.Create(model, "chat", 0, monitor: false, promptCacheTokens: 256);
        await app.StartAsync();
        var uri = new Uri(app.Urls.Single());
        using var client = new HttpClient { BaseAddress = uri };
        using var remote = new RemoteClient(uri);
        ChatMessage[] messages = [
            new("system", "Answer briefly."), new("user", "My cat is called Milo."),
            new("assistant", "OK"), new("user", "What is my cat's name?")
        ];
        const string path = "v1/chat/completions";
        var sampling = new SamplingOptions(.6, 12, .95, .01, 1.05, 42, "mt19937");
        var local = model.CreateChat(messages, new Reasoning(false), sampling, 12);
        local.Prefill(default);
        var answer = new StringBuilder();
        while (local.FinishReason == null)
            answer.Append(local.Decode(default).Text);
        Assert.NotEmpty(answer.ToString());
        var response = await client.PostAsJsonAsync(path, new
        {
            model = "chat",
            messages,
            temperature = sampling.Temperature,
            seed = sampling.Seed,
            rng = sampling.Rng,
            top_k = sampling.TopK,
            top_p = sampling.TopP,
            min_p = sampling.MinP,
            repetition_penalty = sampling.RepetitionPenalty,
            max_completion_tokens = 12
        });
        var json = await response.EnsureSuccessStatusCode().Content.ReadFromJsonAsync<JsonElement>();
        var choice = json.GetProperty("choices")[0];
        Assert.Equal(answer.ToString(), choice.GetProperty("message").GetProperty("content").GetString());
        var usage = json.GetProperty("usage");
        Assert.Equal(local.PromptTokens, usage.GetProperty("prompt_tokens").GetInt32());
        Assert.Equal(local.CompletionTokens, usage.GetProperty("completion_tokens").GetInt32());
        Assert.Equal(0, usage.GetProperty("completion_tokens_details").GetProperty("reasoning_tokens").GetInt32());
        var output = new StringWriter();
        var stream = await remote.Complete("chat", messages, 12, sampling, new Reasoning(false), output.Write, default);
        Assert.Equal(answer.ToString(), output.ToString());
        Assert.Equal(local.FinishReason, stream.Reason);
        Assert.Equal(local.CompletionTokens, stream.Tokens);
        Assert.Equal(0, stream.Thinking);
        Assert.Equal(local.PromptTokens, stream.Cached);
        var effort = new Reasoning(Effort: "low");
        var capped = model.CreateChat(messages, effort, new SamplingOptions(Temperature: 0), 32);
        capped.Prefill(default);
        answer.Clear();
        while (capped.FinishReason == null)
        {
            var token = capped.Decode(default);
            if (capped.CompletionTokens == 8)
                Assert.Equal(151668, token.Id);
            answer.Append(token.Text);
        }
        Assert.True(capped.Turn!.Capped);
        Assert.Equal(8, capped.Turn.ThinkingTokens);
        Assert.NotEmpty(answer.ToString());
        Assert.DoesNotContain("</think>", answer.ToString());
        output.GetStringBuilder().Clear();
        stream = await remote.Complete("chat", messages, 32, new SamplingOptions(Temperature: 0), effort, output.Write, default);
        Assert.Equal(answer.ToString(), output.ToString());
        Assert.Equal(8, stream.Thinking);
        Assert.InRange(stream.Cached!.Value, 1, local.PromptTokens - 1);
        Assert.Equal(capped.CompletionTokens, stream.Tokens);
        var invalid = await client.PostAsJsonAsync(path, new { model = "chat", messages, reasoning_effort = "huge", stream = true });
        Assert.Equal(System.Net.HttpStatusCode.BadRequest, invalid.StatusCode);
        var error = await invalid.Content.ReadFromJsonAsync<JsonElement>();
        Assert.Equal("reasoning_effort", error.GetProperty("error").GetProperty("param").GetString());
        await app.StopAsync();
    }

    [QwenFact]
    public void StopsInsideThinkingDoNotLeakOrEndTheTurn()
    {
        using var file = new Gguf(ModelPath);
        using var model = new TransformerModel(file);
        var session = model.CreateChat([new("user", "What is 17 times 23?")], new Reasoning(true),
            new SamplingOptions(Temperature: 0), 4, ["<think>", "\n"]);
        session.Prefill(default);
        while (session.FinishReason == null)
            Assert.Empty(session.Decode(default).Text);
        Assert.Equal("length", session.FinishReason);
        Assert.Equal(4, session.Turn!.ThinkingTokens);
        Assert.True(session.Turn.Unfinished);
    }

    [QwenFact]
    public void GreedyTokensAndReferenceLogits()
    {
        using var file = new Gguf(ModelPath);
        var config = new ModelConfig(file);
        Assert.Equal((28, 1024, 2048, 1024, 128),
            (config.Depth, config.Width, config.QueryWidth, config.KvWidth, config.HeadWidth));
        Assert.False(file.HasTensor("output.weight"));
        var plan = LayerPlan.Create(config.Depth);
        Assert.Equal(633495552L, config.WeightBytes(file, plan, new CpuOptions()));
        Assert.Equal(2384199680L, config.WeightBytes(file, plan, new CpuOptions(packed: false)));
        Assert.Equal(633495552L, config.WeightBytes(file, LayerPlan.Create(config.Depth, loop: "1-2"), new CpuOptions()));
        Assert.True(config.WeightBytes(file, LayerPlan.Create(config.Depth, skip: "1"), new CpuOptions()) < 633495552L);
        using var model = new TransformerModel(file);

        // Greedy continuation cross-checked with llama.cpp a730967. The selected logits
        // are from an independent full-prefix NumPy forward pass on the same GGUF.
        int[] expected = [11, 1052, 1033, 220, 18, 15, 15, 15, 1251, 304, 264, 6290,
            13, 576, 1372, 315, 1251, 879, 525, 304, 279, 6290, 374, 220];
        var session = model.CreateSession("Once upon a time", expected.Length);
        session.Prefill(default);
        foreach (var id in expected)
        {
            Assert.Equal(id, session.Decode(default).Id);
            if (session.CompletionTokens == 1)
            {
                AssertClose(19.07898f, session.LastLogits[11]);
                AssertClose(16.05087f, session.LastLogits[1052]);
            }
            if (session.CompletionTokens == 4)
                AssertClose(18.62973f, session.LastLogits[220]);
        }
        Assert.Equal("length", session.FinishReason);

        session = model.CreateSession("Hello 🌍\n你好", 1);
        session.Prefill(default);
        Assert.Equal(6313, session.Decode(default).Id);
        AssertClose(16.24158f, session.LastLogits[6313]);
        AssertClose(16.14677f, session.LastLogits[3837]);
    }

    [QwenFact]
    public void QuantizedActivationAccuracyOnFixedPrefixes()
    {
        using var file = new Gguf(ModelPath);
        using var reference = new TransformerModel(file);
        using var quantized = new TransformerModel(file, cpu: new CpuOptions(quantize: true));
        string[] prompts = ["Once upon a time", "Hello 🌍\n你好", "The capital of France is",
            "def fib(n):\n    return", "What is 2 + 2?", "Once upon a time, there were"];
        foreach (var text in prompts)
        {
            var original = Probabilities(reference, text, out var expected);
            var approximate = Probabilities(quantized, text, out var actual);
            Assert.Equal(expected, actual);
            // Total variation at temperature 1 measures probability mass moved
            // across the whole vocabulary. A common shift of all logits cancels.
            double distance = 0;
            for (var i = 0; i < original.Length; i++)
                distance += Math.Abs(original[i] - approximate[i]);
            Assert.InRange(distance / 2, 0, 0.10);
        }

        static double[] Probabilities(TransformerModel model, string prompt, out int winner)
        {
            var session = model.CreateSession(prompt, 1);
            session.Prefill(default);
            winner = session.Decode(default).Id;
            var logits = session.LastLogits;
            var probabilities = new double[logits.Length];
            double total = 0;
            for (var i = 0; i < logits.Length; i++)
                total += probabilities[i] = Math.Exp((double)logits[i] - logits[winner]);
            for (var i = 0; i < probabilities.Length; i++)
                probabilities[i] /= total;
            return probabilities;
        }
    }

    [QwenFact]
    public void HalfCachePreservesFixedPrefixesAndParallelHeadOrder()
    {
        using var file = new Gguf(ModelPath);
        using var reference = new TransformerModel(file);
        using var half = new TransformerModel(file, cpu: new CpuOptions(kvPrecision: KvPrecision.Float16));
        using var serial = new TransformerModel(file, cpu: new CpuOptions(threads: 1, kvPrecision: KvPrecision.Float16));
        foreach (var text in new[] { "Once upon a time", "Hello 🌍\n你好",
            "The capital of France is", "def fib(n):\n    return", "What is 2 + 2?" })
        {
            var expected = reference.CreateSession(text, 1);
            var actual = half.CreateSession(text, 1);
            expected.Prefill(default);
            actual.Prefill(default);
            Assert.Equal(expected.Decode(default).Id, actual.Decode(default).Id);
            var max = 0f;
            for (var i = 0; i < expected.LastLogits.Length; i++)
                max = MathF.Max(max, MathF.Abs(expected.LastLogits[i] - actual.LastLogits[i]));
            Assert.InRange(max, 0, 0.1f);
        }

        var a = half.CreateSession("Once upon a time", 24);
        var b = serial.CreateSession("Once upon a time", 24);
        a.Prefill(default);
        b.Prefill(default);
        while (a.FinishReason == null)
        {
            Assert.Equal(a.Decode(default), b.Decode(default));
            Assert.True(a.LastLogits.SequenceEqual(b.LastLogits));
        }
    }

    [MetalTests.MetalFact(qwen: true)]
    public void MetalVocabularyMatchesCpuOnQwen()
    {
        foreach (var quantized in new[] { false, true })
        {
            using var file = new Gguf(ModelPath);
            var options = new CpuOptions(quantize: quantized, kvPrecision: KvPrecision.Float16);
            using var cpu = new TransformerModel(file, cpu: options);
            using var gpu = new TransformerModel(file, cpu: options, metalOutput: true);
            var a = cpu.CreateSession("Once upon a time", 8);
            var b = gpu.CreateSession("Once upon a time", 8);
            a.Prefill(default);
            b.Prefill(default);
            while (a.FinishReason == null)
            {
                Assert.Equal(a.Decode(default), b.Decode(default));
                var max = 0f;
                for (var i = 0; i < a.LastLogits.Length; i++)
                    max = MathF.Max(max, MathF.Abs(a.LastLogits[i] - b.LastLogits[i]));
                Assert.InRange(max, 0, 0.001f);
            }
        }
    }

    private static void AssertClose(float expected, float actual) =>
        Assert.InRange(MathF.Abs(expected - actual), 0f, 0.005f);
}
