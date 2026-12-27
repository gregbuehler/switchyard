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
        Assert.Equal(model.ContextLength * 16, model.CreatePromptCache(int.MaxValue)!.Capacity);
        Assert.Equal(model.ContextLength, model.CreatePromptCache(int.MaxValue, 1)!.Capacity);
        Assert.Throws<ArgumentOutOfRangeException>(() => model.CreatePromptCache(4, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => model.CreatePromptCache(4, 1025));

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

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BranchesSharePartialPagesAndChooseLongestPrefixAcrossEntries(bool half)
    {
        using var model = TestModel.Load(cpu: new CpuOptions(halfCache: half));
        var cache = model.CreatePromptCache(74, 4)!;
        var prefix = new string('C', 67); // BOS + prefix = 68. The split falls inside a page.

        int Run(string suffix)
        {
            var session = model.CreateSession(prefix + suffix, 1);
            session.Prefill(default, cache);
            return session.CachedTokens;
        }

        Assert.Equal(0, Run("AA"));
        Assert.Equal(68, Run("BB"));
        Assert.Equal(70, Run("AA"));
        Assert.Equal(70, Run("BBB"));
        Assert.Equal(71, Run("BBBC"));
        Assert.Equal(70, Run("AA"));
        Assert.Equal(70, Run("BB"));
        Assert.Equal(new PromptCacheStats(74, 4, 4, 74, 74 * model.KvBytesPerToken, 6, 1, 0, 74),
            cache.Stats);

        cache.Clear();
        Assert.Equal(new PromptCacheStats(74, 4, 0, 0, 0, 0, 0, 0, 0), cache.Stats);
    }

    [Fact]
    public void KeyedPromptsUseIndependentNamespacesAndRefreshRecencyOnHit()
    {
        using var model = TestModel.Load();
        var cache = model.CreatePromptCache(12, 2)!;
        int Run(string? key)
        {
            var session = model.CreateSession("ABC", 1);
            session.Prefill(default, cache, key);
            return session.CachedTokens;
        }

        Assert.Equal(0, Run(null));
        Assert.Equal(0, Run("a"));
        Assert.Equal(4, Run(null));
        Assert.Equal(0, Run("b"));
        Assert.Equal(4, Run(null));
        Assert.Equal(0, Run("a"));
        Assert.Equal(new PromptCacheStats(12, 2, 2, 8, 8 * model.KvBytesPerToken, 2, 4, 2, 16),
            cache.Stats);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EvictingATailReleasesPhysicalStorageAndKeepsSharedKvIntact(bool half)
    {
        using var model = TestModel.Load(cpu: new CpuOptions(halfCache: half));
        var cache = model.CreatePromptCache(43, 4)!;
        var first = Enumerable.Range(1, 43).ToArray();
        int[] branch = [.. first[..36], 101, 102];

        void Save(int[] ids, int reused)
        {
            var kv = new KvCache(ids.Length, 4, half);
            for (var pos = 0; pos < ids.Length; pos++)
            {
                var x = (float)ids[pos];
                kv.Commit(pos, [x, x, x, x], [-x, -x, -x, -x]);
            }
            cache.Store(null, ids, reused, [kv], [ids[^1]], default);
        }

        Save(first, 0);
        Save(branch, 36);
        Assert.Equal(new PromptCacheStats(43, 4, 1, 38, 38 * model.KvBytesPerToken, 1, 1, 1, 45),
            cache.Stats);

        var restored = new KvCache(50, 4, half);
        float[] final = [0];
        Assert.Equal(38, cache.Restore(model, null, branch, [restored], final, default));
        Assert.Equal(102f, final[0]);
        for (var i = 0; i < branch.Length; i++)
        {
            Assert.Equal(branch[i], restored.ReadKey(i * 4, new float[4])[0]);
            Assert.Equal(-branch[i], restored.ReadValue(i * 4, new float[4])[0]);
        }
        Assert.Equal(36, cache.Restore(model, null, first, [restored], final, default));
    }

    [Fact]
    public void CancellationBeforePublishPreservesLruAndPreviousEntries()
    {
        using var model = TestModel.Load();
        var cache = model.CreatePromptCache(64, 1)!;
        var ids = Enumerable.Range(1, 40).ToArray();
        var before = new KvCache(40, 4, false);
        cache.Store("old", ids, 0, [before], [99f], default);
        var stats = cache.Stats;
        using var cancel = new CancellationTokenSource();
        var changed = new CancelOnRead(ids, cancel, 35);
        Assert.Throws<OperationCanceledException>(() =>
            cache.Store("new", changed, 0, [before], [100f], cancel.Token));
        Assert.Equal(stats, cache.Stats);
        float[] activation = [0];
        Assert.Equal(40, cache.Restore(model, "old", ids, [before], activation, default));
        Assert.Equal(99f, activation[0]);
    }

    private sealed class CancelOnRead(int[] ids, CancellationTokenSource cancel, int at) : IReadOnlyList<int>
    {
        public int Count => ids.Length;
        public int this[int index]
        {
            get
            {
                if (index == at)
                    cancel.Cancel();
                return ids[index];
            }
        }

        public IEnumerator<int> GetEnumerator() => ((IEnumerable<int>)ids).GetEnumerator();
        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }

    [Fact]
    public void MemoryBudgetRoundsDownAndEntryLimitBoundsAggregatePositions()
    {
        var options = Options.Parse(["serve", "m", "--prompt-cache-mib", "1", "--prompt-cache-entries", "3"]);
        Assert.Equal(4, options.CacheTokens(224 * 1024, 128));
        Assert.Equal(9, options.CacheTokens(112 * 1024, 128));
        Assert.Equal(3 * 128, options.CacheTokens(32, 128));
        Assert.Throws<ArgumentException>(() => options.CacheTokens(2 * 1024 * 1024, 128));
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", "m", "--prompt-cache", "10", "--prompt-cache-mib", "1"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", "m", "--prompt-cache-entries", "4"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", "m", "--prompt-cache", "8", "--prompt-cache-entries", "0"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "m", "--remote", "r", "--prompt-cache-mib", "1"]));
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
