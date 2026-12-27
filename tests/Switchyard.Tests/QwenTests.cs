using System.Text;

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
    public void ByteLevelBpeMatchesPublishedTokenizer()
    {
        using var file = new Gguf(ModelPath);
        QwenTurn.RequireTemplate(file);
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
        Assert.Equal(prefix, tokenizer.Encode(QwenTurn.Render("Hello", true)));
        Assert.Equal([.. prefix, 151667, 271, 151668, 271], tokenizer.Encode(QwenTurn.Render("Hello", false)));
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
    public void GreedyTokensAndReferenceLogits()
    {
        using var file = new Gguf(ModelPath);
        var config = new DenseConfig(file);
        Assert.Equal((28, 1024, 2048, 1024, 128),
            (config.Depth, config.Width, config.QueryWidth, config.KvWidth, config.HeadWidth));
        Assert.False(file.HasTensor("output.weight"));
        var plan = LayerPlan.Create(config.Depth);
        Assert.Equal(633495552L, config.WeightBytes(file, plan, new CpuOptions()));
        Assert.Equal(2384199680L, config.WeightBytes(file, plan, new CpuOptions(packed: false)));
        Assert.Equal(633495552L, config.WeightBytes(file, LayerPlan.Create(config.Depth, loop: "1-2"), new CpuOptions()));
        Assert.True(config.WeightBytes(file, LayerPlan.Create(config.Depth, skip: "1"), new CpuOptions()) < 633495552L);
        using var model = new DenseModel(file);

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
        using var reference = new DenseModel(file);
        using var quantized = new DenseModel(file, cpu: new CpuOptions(quantize: true));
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

        static double[] Probabilities(DenseModel model, string prompt, out int winner)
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
        using var reference = new DenseModel(file);
        using var half = new DenseModel(file, cpu: new CpuOptions(halfCache: true));
        using var serial = new DenseModel(file, cpu: new CpuOptions(threads: 1, halfCache: true));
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
            var options = new CpuOptions(quantize: quantized, halfCache: true);
            using var cpu = new DenseModel(file, cpu: options);
            using var gpu = new DenseModel(file, cpu: options, metalOutput: true);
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
