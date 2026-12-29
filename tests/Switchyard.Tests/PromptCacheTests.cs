namespace Switchyard.Tests;

public class PromptCacheTests
{
    [Fact]
    public void DevicePrefixRequiresCommonSnapshotAndStopsAtTheCopiedExtent()
    {
        var a = new KvHistory(new KvCache(8, 1, KvPrecision.Float32));
        var b = new KvHistory(new KvCache(8, 1, KvPrecision.Float32));
        var stamp = new object();
        Assert.Equal(0, b.Identity.Reusable(a.Identity, 8, 8));
        Assert.Equal(8, a.Identity.Reusable(a.Identity, 8, 8));
        Assert.Equal(0, a.Identity.Reusable(a.Identity, 8, 5));
        a.Identity.Mark(stamp, 6);
        b.Identity.Mark(stamp, 4);
        Assert.Equal(4, b.Identity.Reusable(a.Identity, 8, 7));
        Assert.Equal(3, b.Identity.Reusable(a.Identity, 3, 7));
        Assert.Equal(2, b.Identity.Reusable(a.Identity, 8, 2));
        var mirror = a.Identity;
        a = new KvHistory(new KvCache(8, 1, KvPrecision.Float32));
        a.Identity.Mark(new object(), 8);
        Assert.Equal(0, b.Identity.Reusable(a.Identity, 8, 7));
        Assert.Equal(4, b.Identity.Reusable(mirror, 8, 7));
    }

    [Fact]
    public void PrefixTransfersRequireAnExactCopyAcrossStoresAndCacheKeys()
    {
        using var model = TestModel.Load();
        var cache = model.CreatePromptCache(32)!;
        KvHistory New(KvPrefix? prefix = null) => new(new KvCache(8, 4, KvPrecision.Float32), prefix);
        var a = New();
        var ids = new[] { 1, 2, 3 };
        float[] final = [0];
        cache.Store("a", ids, 0, [a], final, default);
        var fork = cache.Restore(model, "a", [1, 2, 4], default)!;
        Assert.Equal(2, fork.Length);
        var b = New(fork);
        Assert.Equal(2, b.Identity.Reusable(a.Identity, 3, 3));
        cache.Store("a", [1, 2, 4], 2, [b], final, default);
        var hit = cache.Restore(model, "a", [1, 2, 4], default)!;
        Assert.Equal(3, hit.Length);
        var c = New(hit);
        Assert.Equal(3, c.Identity.Reusable(b.Identity, 3, 3));
        Assert.Equal(0, c.Identity.Reusable(a.Identity, 3, 3));
        cache.Store("other", ids, 0, [c], final, default);
        Assert.Equal(0, c.Identity.Reusable(a.Identity, 3, 3));

        // A concurrent store can match IDs without sharing restored bytes.
        var unrelated = New();
        cache.Store("a", [1, 2, 4, 5], 0, [unrelated], final, default);
        c = New(cache.Restore(model, "a", [1, 2, 4, 5], default));
        Assert.Equal(0, c.Identity.Reusable(unrelated.Identity, 4, 4));
    }

    [Fact]
    public void OnlyCompletedDirectTurnsPublishCommittedTokensUnderTheSameKey()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, generated: ["hello", "world"], direct: true, attention: true);
            using var file = new Gguf(path);
            using var model = new TransformerModel(file, cpu: new CpuOptions(threads: 1));
            var cache = model.CreatePromptCache(256, continuations: true)!;
            ChatMessage user = new("user", "A");
            TransformerModel.Session Start(int limit) => model.CreateChat([user], default, new(Temperature: 0), limit);
            var shortTurn = Start(2);
            shortTurn.Prefill(default, cache, "a");
            shortTurn.Decode(default);
            shortTurn.Decode(default);
            Assert.Equal("length", shortTurn.FinishReason);
            Assert.Equal(0, cache.Stats.ContinuationTokens);
            var first = Start(4);
            first.Prefill(default, cache, "a");
            Assert.Equal("hello", first.Decode(default).Text);
            Assert.Equal("world", first.Decode(default).Text);
            Assert.Equal(0, cache.Stats.ContinuationTokens);
            first.Decode(default);
            Assert.Equal("stop", first.FinishReason);
            Assert.Equal(2, cache.Stats.ContinuationTokens);
            Assert.Equal(1, cache.Stats.Hits);
            Assert.Equal(1, cache.Stats.Misses);
            ChatMessage[] history = [user, new("assistant", "helloworld"), new("user", "B")];
            var warm = model.CreateChat(history, default, new(Temperature: 0), 4);
            var cold = model.CreateChat(history, default, new(Temperature: 0), 4);
            warm.Prefill(default, cache, "a");
            cold.Prefill(default, cache, "b");
            Assert.Equal(first.PromptTokens + 2, warm.CachedTokens);
            Assert.Equal(0, cold.CachedTokens);
            Assert.Equal(cold.Decode(default), warm.Decode(default));
            Assert.Equal(cold.LastLogits.ToArray(), warm.LastLogits.ToArray());
            cache.Clear();
            Assert.Equal(0, cache.Stats.ContinuationTokens);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void ContinuationsNeedAnExplicitBudget()
    {
        var options = Options.Parse(["serve", "model", "--prompt-cache", "auto", "--cache-continuations"]);
        Assert.InRange(options.CacheTokens(1024 * 1024, 1024), 1, 512);
        Assert.True(options.CacheContinuations);
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", "model", "--cache-continuations"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", "model", "--prompt-cache", "auto", "--prompt-cache-mib", "1"]));
    }

    [Theory]
    [InlineData("f32")]
    [InlineData("f16")]
    [InlineData("q8")]
    public void BoundAndClearThePrefixWithoutReusingGeneratedTokens(string precision)
    {
        using var model = TestModel.Load(cpu: Options.Parse(["bench", "model", "--kv-cache", precision]).Cpu);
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
    [InlineData("f32")]
    [InlineData("f16")]
    [InlineData("q8")]
    public void BranchesSharePartialPagesAndChooseLongestPrefixAcrossEntries(string precision)
    {
        using var model = TestModel.Load(cpu: Options.Parse(["bench", "model", "--kv-cache", precision]).Cpu);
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
    [InlineData("f32")]
    [InlineData("f16")]
    [InlineData("q8")]
    public void EvictingATailReleasesPhysicalStorageAndKeepsSharedKvIntact(string precision)
    {
        using var model = TestModel.Load(cpu: Options.Parse(["bench", "model", "--kv-cache", precision]).Cpu);
        var cache = model.CreatePromptCache(43, 4)!;
        var first = Enumerable.Range(1, 43).ToArray();
        int[] branch = [.. first[..36], 101, 102];

        void Save(int[] ids, int reused)
        {
            var kv = new KvCache(ids.Length, 4, model.Cpu.KvPrecision);
            for (var pos = 0; pos < ids.Length; pos++)
            {
                var x = (float)ids[pos];
                kv.Commit(pos, [x, x, x, x], [-x, -x, -x, -x]);
            }
            cache.Store(null, ids, reused, [new KvHistory(kv)], [ids[^1]], default);
        }

        Save(first, 0);
        Save(branch, 36);
        Assert.Equal(new PromptCacheStats(43, 4, 1, 38, 38 * model.KvBytesPerToken, 1, 1, 1, 45),
            cache.Stats);

        var restored = new KvCache(50, 4, model.Cpu.KvPrecision);
        var matched = cache.Restore(model, null, branch, default)!;
        Assert.Equal(38, matched.Length);
        Assert.Equal(102f, matched.Final.Span[0]);
        new KvHistory(null, matched).CopyRangeTo(restored, 0, branch.Length);
        for (var i = 0; i < branch.Length; i++)
        {
            Assert.Equal(branch[i], restored.ReadKey(i * 4, new float[4])[0]);
            Assert.Equal(-branch[i], restored.ReadValue(i * 4, new float[4])[0]);
        }
        Assert.Equal(36, cache.Restore(model, null, first, default)!.Length);
    }

    [Fact]
    public void CancellationBeforePublishPreservesLruAndPreviousEntries()
    {
        using var model = TestModel.Load();
        var cache = model.CreatePromptCache(64, 1)!;
        var ids = Enumerable.Range(1, 40).ToArray();
        var before = new KvHistory(new KvCache(40, 4, KvPrecision.Float32));
        cache.Store("old", ids, 0, [before], [99f], default);
        var stats = cache.Stats;
        using var cancel = new CancellationTokenSource();
        var changed = new CancelOnRead(ids, cancel, 35);
        Assert.Throws<OperationCanceledException>(() =>
            cache.Store("new", changed, 0, [before], [100f], cancel.Token));
        Assert.Equal(stats, cache.Stats);
        var original = cache.Restore(model, "old", ids, default)!;
        Assert.Equal(40, original.Length);
        Assert.Equal(99f, original.Final.Span[0]);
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
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", "m", "--batch-size", "513"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "m", "--remote", "r", "--prompt-cache", "10"]));
    }
}
