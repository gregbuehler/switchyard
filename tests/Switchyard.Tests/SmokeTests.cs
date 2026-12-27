namespace Switchyard.Tests;

// The published GGUF is optional. The synthetic session and HTTP tests run offline.
public sealed class SmokeTests
{
    private static readonly string ModelPath = Path.GetFullPath(
        "../../../../../models/stories15M-q8_0.gguf", AppContext.BaseDirectory);

    private sealed class StoriesTheoryAttribute : TheoryAttribute
    {
        public StoriesTheoryAttribute()
        {
            if (!File.Exists(ModelPath))
                Skip = "Download the TinyStories fixture as described in the README.";
        }
    }

    [StoriesTheory]
    [InlineData("Once upon a time", ", there was a little girl named Lily. She loved to play outside in the sunshine. One day,")]
    [InlineData("One day, Lily", " and Ben went to the park with their mom. They saw a big slide, a swing, and a sandbox.")]
    [InlineData("The little dog", " was very excited. He had been waiting for a long time for a long time. He was so happy to see his")]
    public void GreedyContinuation(string prompt, string expected)
    {
        Check(prompt, expected);
    }

    [StoriesTheory]
    [InlineData("2", null, ", there was a little girl named Lily. She was very curious and loved to explore. One day, she went")]
    [InlineData(null, "2-3", ", there was a little girl named Lily. She loved to play with her toys and her favorite toy was")]
    public void ExperimentalContinuations(string? skip, string? loop, string expected)
    {
        Check("Once upon a time", expected, skip, loop);
    }

    private static void Check(string prompt, string expected, string? skip = null, string? loop = null)
    {
        using var file = new Gguf(ModelPath);
        using var model = new TransformerModel(file, LayerPlan.Create(new ModelConfig(file).Depth, skip, loop));
        var session = model.CreateSession(prompt);
        session.Prefill(default);
        var text = new System.Text.StringBuilder();
        while (session.FinishReason == null)
            text.Append(session.Decode(default).Text);
        Assert.Equal(expected, text.ToString());
        Assert.Equal(24, session.CompletionTokens);
        Assert.Equal("length", session.FinishReason);
    }
}
