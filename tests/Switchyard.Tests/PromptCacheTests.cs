namespace Switchyard.Tests;

public class PromptCacheTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BoundAndClearThePrefixWithoutReusingGeneratedTokens(bool half)
    {
        using var model = TestModel.Load(cpu: new CpuOptions(halfCache: half));
        var cache = model.CreatePromptCache(4)!;
        Assert.Null(model.CreatePromptCache(0));
        Assert.Equal(model.ContextLength, model.CreatePromptCache(int.MaxValue)!.Capacity);

        int Hits(string prompt)
        {
            var s = model.CreateSession(prompt, 2);
            s.Prefill(default, cache);
            while (s.FinishReason == null)
                s.Decode(default);
            return s.CachedTokens;
        }

        Assert.Equal(0, Hits("C"));
        Assert.Equal(2, Hits("CCCC"));
        Assert.Equal(4, Hits("CCCC"));
        Assert.Equal(3, Hits("CCC"));
        Assert.Equal(4, Hits("CCC"));
        Assert.Equal(2, Hits("CA"));
        cache.Clear();
        Assert.Equal(0, Hits("CA"));
    }

    [Fact]
    public void CancelledRequestsLeavePreviousSnapshotAndModelsCannotShare()
    {
        using var model = TestModel.Load();
        using var other = TestModel.Load();
        var cache = model.CreatePromptCache(10);
        model.CreateSession("CCC").Prefill(default, cache);
        Assert.Throws<OperationCanceledException>(() => model.CreateSession("ABC").Prefill(new(true), cache));
        Assert.Throws<ArgumentException>(() => other.CreateSession("CCC").Prefill(default, cache));
        var retry = model.CreateSession("CCC");
        retry.Prefill(default, cache);
        Assert.Equal(4, retry.CachedTokens);
    }

    [Fact]
    public void ParseAndValidateLocalSettings()
    {
        var options = Options.Parse(["serve", "m", "--batch-size", "7", "--prompt-cache", "512"]);
        Assert.Equal(512, options.PromptCacheTokens);
        Assert.Equal(7, options.Cpu.BatchSize);
        Assert.Equal(512, Options.Parse(["plan", "m", "--prompt-cache", "512"]).PromptCacheTokens);
        Assert.Null(Options.Parse(["serve", "m"]).PromptCacheTokens);
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "m", "--prompt-cache", "-1"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "m", "--batch-size", "0"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", "m", "--batch-size", "129"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "m", "--remote", "r", "--prompt-cache", "10"]));
    }
}
