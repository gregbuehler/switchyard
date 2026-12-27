namespace Switchyard.Tests;

public class SamplerTests
{
    private static Sampler Create(SamplingOptions options, int size, params int[] prompt) =>
        new(options.Resolve(), size, prompt);

    [Fact]
    public void ProfilesAreExplicitAndOverridesIndependent()
    {
        var defaults = new SamplingOptions();
        Assert.Equal(Sampling.Greedy, defaults.Resolve());
        Assert.Equal(new Sampling(0.6, 20, 0.95, 0, 1, null), defaults.Resolve(QwenChat.Thinking));
        Assert.Equal(new Sampling(0.7, 20, 0.8, 0, 1, null), defaults.Resolve(QwenChat.Direct));
        var options = Options.Parse(["run", "--temperature", ".5", "--top-k", "0", "--top-p", "1",
            "--min-p", ".1", "--repeat-penalty", "1.2", "--seed", "-2"]);
        Assert.Equal(new Sampling(0.5, 0, 1, 0.1, 1.2, -2), options.Sampling.Resolve(QwenChat.Thinking));
        Assert.Equal(1, new SamplingOptions(TopP: 0.8).Resolve().Temperature);
        Assert.Equal(0, new SamplingOptions(Temperature: 0).Resolve(QwenChat.Thinking).Temperature);
    }

    [Fact]
    public void ReferenceStreamMatchesCppDiscreteDistributionAcrossStateRefresh()
    {
        var options = Options.Parse(["run", "--rng", "mt19937", "--seed", "42", "--temperature", "1"]).Sampling;
        var sampler = Create(options, 4);
        float[] logits = [MathF.Log(4), MathF.Log(3), MathF.Log(2), 0];
        // std::mt19937(42) and std::discrete_distribution<int>{4, 3, 2, 1} on libc++.
        int[] expected = [2, 0, 2, 1, 1, 0, 1, 0, 0, 1, 0, 2, 3, 0, 3, 1];
        foreach (var id in expected)
            Assert.Equal(id, sampler.Next(logits));

        var rng = new Mt19937(42);
        Assert.Equal(0.796542984287846, rng.NextDouble());
        for (var i = 1; i < 324; i++)
            rng.NextDouble();
        Assert.Equal(0.51669625867038627, rng.NextDouble());
        Assert.Equal(0.65711133175946235, rng.NextDouble());
    }

    [Theory]
    [InlineData("--rng", "other")]
    [InlineData("--temperature", "-1")]
    [InlineData("--temperature", "NaN")]
    [InlineData("--temperature", "2.1")]
    [InlineData("--top-k", "-1")]
    [InlineData("--top-p", "0")]
    [InlineData("--top-p", "1.01")]
    [InlineData("--min-p", "-0.1")]
    [InlineData("--min-p", "NaN")]
    [InlineData("--repeat-penalty", "Infinity")]
    [InlineData("--repeat-penalty", "0")]
    [InlineData("--seed", "2.5")]
    public void InvalidOptionsAreRejected(string flag, string value) =>
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", flag, value]));

    [Fact]
    public void RepetitionUsesDistinctTokensAndBothSignsWithoutMutatingLogits()
    {
        var sampler = Create(new SamplingOptions(RepetitionPenalty: 2), 3, 0, 0);
        float[] logits = [10, 4, 6];
        Assert.Equal(2, sampler.Next(logits));
        Assert.Equal(0, sampler.Next(logits));
        Assert.Equal(new float[] { 10, 4, 6 }, logits);
        Assert.Equal(1, sampler.Next([-3, -4, -5]));
        Assert.Equal(0, Create(new SamplingOptions(), 3).Next([3, 3, 1]));
    }

    [Fact]
    public void StableSoftmaxAndSeededDrawsFollowTemperature()
    {
        var a = Create(new SamplingOptions(2, Seed: 99), 2);
        var b = Create(new SamplingOptions(1, Seed: 99), 2);
        var first = 0;
        for (var i = 0; i < 5000; i++)
        {
            var id = a.Next([10000, 9998]);
            Assert.Equal(id, b.Next([0, -1]));
            if (id == 0)
                first++;
        }
        Assert.InRange(first / 5000.0, .70, .76);
    }

    [Fact]
    public void FiltersKeepTheSmallestAllowedPrefixAndIncludeBoundary()
    {
        float[] logits = [0, 1, 1, 1, -1];
        var topK = Create(new SamplingOptions(TopK: 2, Seed: 4), 5);
        var nucleus = Create(new SamplingOptions(TopP: 0.5, Seed: 4), 5);
        var minP = Create(new SamplingOptions(MinP: 0.5, Seed: 4), 5);
        var all = new HashSet<int>();
        for (var i = 0; i < 128; i++)
        {
            var sample = topK.Next(logits);
            Assert.InRange(sample, 1, 2);
            Assert.Equal(sample, nucleus.Next(logits));
            all.Add(minP.Next(logits));
        }
        Assert.Equal([1, 2, 3], all.Order());
        Assert.Equal(1, Create(new SamplingOptions(1, int.MaxValue, .01), 5).Next(logits));
        Assert.Throws<InvalidDataException>(() => Create(new SamplingOptions(1), 2).Next([float.NaN, float.NegativeInfinity]));
    }
}
