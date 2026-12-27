using System.Security.Cryptography;
using System.Text.Json;

namespace Switchyard.Tests;

public sealed class ExpertMapTests : IDisposable
{
    private readonly DirectoryInfo dir = Directory.CreateTempSubdirectory();
    private string Base => Path.Combine(dir.FullName, "base.gguf");
    private string Donor => Path.Combine(dir.FullName, "donor.gguf");

    public void Dispose() => dir.Delete(true);

    private string WriteMap(int[] layers, string? donorHash = null, int version = 1)
    {
        var path = Path.Combine(dir.FullName, "map.json");
        File.WriteAllText(path, JsonSerializer.Serialize(new
        {
            version,
            baseSha256 = Digest(Base),
            donorSha256 = donorHash ?? Digest(Donor),
            donor = Path.GetFileName(Donor),
            donorLayers = layers
        }));
        return path;

        static string Digest(string path) => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path)));
    }

    private void WritePair(uint baseType = 12)
    {
        MoeFixture.Write(Base, layers: new([baseType, baseType]));
        // The donor has a different output head. The base head must win.
        MoeFixture.Write(Donor, layers: new([14, 14], Head: 2));
    }

    [Theory]
    [InlineData(1, true, 11u)]
    [InlineData(0, false)]
    [InlineData(1, false)]
    [InlineData(1, true)]
    [InlineData(2, true)]
    public void MatchesIndependentSingleFileControl(int promoted, bool quantize, uint baseType = 12)
    {
        WritePair(baseType);
        var ids = Enumerable.Range(2 - promoted, promoted).ToArray();
        var control = Path.Combine(dir.FullName, "control.gguf");
        MoeFixture.Write(control, layers: new([promoted == 2 ? 14u : baseType, promoted >= 1 ? 14u : baseType]));
        using var original = new Gguf(Base);
        using var mixed = new Gguf(Base, WriteMap(ids));
        using var assembled = new Gguf(control);
        var config = new ModelConfig(mixed);
        var plan = LayerPlan.Create(2);
        var cpu = new CpuOptions(threads: 1, quantize: quantize);
        var before = config.ExpertBytes(original, plan, cpu);
        var after = config.ExpertBytes(mixed, plan, cpu);
        Assert.Equal(before + promoted * 3L * 3 * 256 * (210 - KQuant.BlockBytes(baseType)), after);
        Assert.Equal(config.WeightBytes(assembled, plan, cpu), config.WeightBytes(mixed, plan, cpu));
        var cuda = new CudaOptions(WeightLimit: long.MaxValue);
        var preview = CudaPlacementPreview.Create(mixed, config, plan, cpu, cuda);
        Assert.Equal(after, preview.ExpertBytes);
        Assert.Equal(6, preview.Resident.Length);
        var partial = cuda with { WeightLimit = preview.SharedBytes + 230 * 1024 };
        Assert.Equal(CudaPlacementPreview.Create(assembled, config, plan, cpu, partial).Resident,
            CudaPlacementPreview.Create(mixed, config, plan, cpu, partial).Resident);

        using var expected = new TransformerModel(assembled, cpu: cpu);
        using var actual = new TransformerModel(mixed, cpu: cpu);
        var a = expected.CreateSession("ABCCBAC", 5);
        var b = actual.CreateSession("ABCCBAC", 5);
        a.Prefill(default);
        b.Prefill(default);
        while (a.FinishReason == null)
        {
            Assert.Equal(a.Decode(default), b.Decode(default));
            Assert.Equal(a.LastLogits.ToArray(), b.LastLogits.ToArray());
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    public void PackPreservesTargetAndIsSelfContained(int count)
    {
        WritePair();
        var path = Path.Combine(dir.FullName, "packed.gguf");
        string id;
        float[] logits;
        using (var file = new Gguf(Base, WriteMap(Enumerable.Range(0, count).ToArray())))
        {
            id = file.Map!.Id;
            logits = Evaluate(file);
            file.Pack(path);
            Assert.Throws<IOException>(() => file.Pack(path));
        }
        File.Delete(Base);
        File.Delete(Donor);
        using var packed = new Gguf(path);
        Assert.Equal(id, packed.Map!.Id);
        Assert.Empty(packed.Map.Donor);
        Assert.Equal(0u, packed.Get("general.file_type", 0u));
        Assert.Equal(logits, Evaluate(packed));
        Assert.Equal(count > 0 ? 14u : 12u, packed.TensorType("blk.0.ffn_gate_exps.weight"));
        Assert.Equal(count > 1 ? 14u : 12u, packed.TensorType("blk.1.ffn_down_exps.weight"));
        Assert.Throws<ArgumentException>(() => new Gguf(path, "ignored.json"));

        static float[] Evaluate(Gguf file)
        {
            using var model = new TransformerModel(file);
            var session = model.CreateSession("ABC", 3);
            session.Prefill(default);
            session.Decode(default);
            return session.LastLogits.ToArray();
        }
    }

    [Fact]
    public void IncrementalSelectionReplaysEveryRemainingLayerAndWritesAPortableMap()
    {
        WritePair();
        var corpus = Path.Combine(dir.FullName, "texts.json");
        var report = Path.Combine(dir.FullName, "scores.json");
        var output = Path.Combine(dir.CreateSubdirectory("export").FullName, "selected.json");
        File.WriteAllText(corpus, """["ABCABC","BAC"]""");
        var options = Options.Parse(["bench", Base, "--expert-map", WriteMap([0, 1]), "--expert-sweep", corpus,
            "--select-layers", "2", "--output", output, "--report", report]);
        Benchmark.Run(Base, options);
        using var chosen = new Gguf(Base, output);
        using var json = JsonDocument.Parse(File.ReadAllText(report));
        var data = json.RootElement;
        Assert.Equal(chosen.Map!.Id, data.GetProperty("id").GetString());
        Assert.True(data.GetProperty("loss").GetDouble() <= data.GetProperty("baseLoss").GetDouble());
        var remaining = new HashSet<int> { 0, 1 };
        foreach (var round in data.GetProperty("rounds").EnumerateArray())
        {
            Assert.Equal(remaining.Order(), round.GetProperty("trials").EnumerateArray().Select(t => t.GetProperty("layer").GetInt32()));
            if (round.GetProperty("winner").ValueKind != JsonValueKind.Null)
                Assert.True(remaining.Remove(round.GetProperty("winner").GetInt32()));
        }
        Assert.Equal(2 - remaining.Count, chosen.Map.DonorLayers.Length);
        Assert.Throws<IOException>(() => Benchmark.Run(Base, options));
    }

    [Fact]
    public void SelectionRequiresPositiveMarginalGainAndRanksByByte()
    {
        TransformerModel.Promotion[] trials = [new(0, 100, 0.8, 0.2), new(1, 10, 0.9, 0.1), new(2, 1, 1.5, -0.5)];
        Assert.Equal(1, TransformerModel.BestPromotion(trials)!.Layer);
        Assert.Null(TransformerModel.BestPromotion(trials[2..]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["pack", "m", "--output", "file.gguf"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "m", "--select-layers", "1"]));
    }

    [Fact]
    public void CanonicalIdentityPinsBothFilesAndLayerSelection()
    {
        WritePair();
        using var a = new Gguf(Base, WriteMap([1, 0]));
        using var b = new Gguf(Base, WriteMap([0, 1]));
        using var c = new Gguf(Base, WriteMap([1]));
        Assert.Equal(a.Map!.Id, b.Map!.Id);
        Assert.NotEqual(a.Map.Id, c.Map!.Id);
        Assert.Same(c, c.ExpertSource(0));
        Assert.NotSame(c, c.ExpertSource(1));
        Assert.Throws<InvalidDataException>(() => new Gguf(Base, WriteMap([0, 0])));
        Assert.Throws<InvalidDataException>(() => new Gguf(Base, WriteMap([-1])));
        Assert.Throws<InvalidDataException>(() => new Gguf(Base, WriteMap([2])));
        Assert.Throws<InvalidDataException>(() => new Gguf(Base, WriteMap([1], version: 2)));
        Assert.Throws<InvalidDataException>(() => new Gguf(Base, WriteMap([1], new string('0', 64))));
        var path = WriteMap([1]);
        File.AppendAllText(path, "{}");
        Assert.Throws<JsonException>(() => new Gguf(Base, path));
    }

    [Fact]
    public void UnusedDonorPaddingIdDoesNotReplaceBaseMetadata()
    {
        MoeFixture.Write(Base, layers: new([11, 11], Padding: 257));
        MoeFixture.Write(Donor, layers: new([14, 14], Padding: 256));
        var path = Path.Combine(dir.FullName, "packed.gguf");
        using var mixed = new Gguf(Base, WriteMap([1]));
        Assert.Equal(257u, mixed.Get<uint>("tokenizer.ggml.padding_token_id"));
        mixed.Pack(path);
        using var packed = new Gguf(path);
        Assert.Equal(257u, packed.Get<uint>("tokenizer.ggml.padding_token_id"));
        Assert.Equal(11u, packed.TensorType("blk.0.ffn_gate_exps.weight"));
        Assert.Equal(14u, packed.TensorType("blk.1.ffn_gate_exps.weight"));
    }

    [Fact]
    public void MatchingDigestsDoNotExcuseIncompatibleSources()
    {
        WritePair();
        MoeFixture.Write(Donor, layers: new([14, 14], Router: 0.5f));
        Assert.Throws<InvalidDataException>(() => new Gguf(Base, WriteMap([0])));
        MoeFixture.Write(Donor, layers: new([14, 14], Eos: 257));
        Assert.Throws<InvalidDataException>(() => new Gguf(Base, WriteMap([1])));
        MoeFixture.Write(Donor, layers: new([14]));
        Assert.Throws<InvalidDataException>(() => new Gguf(Base, WriteMap([0])));
        WritePair();
        using (var file = File.OpenWrite(Donor))
            file.SetLength(file.Length - 100);
        Assert.Throws<InvalidDataException>(() => new Gguf(Base, WriteMap([0])));
    }

    [Fact]
    public void TrialScratchReusesOnlyReleasedPackedBuffersOfTheRightSize()
    {
        var scratch = new LayerScratch();
        var first = scratch.Next(144);
        var second = scratch.Next(144);
        Assert.NotSame(first, second);
        scratch.Reset();
        Assert.Same(first, scratch.Next(144));
        Assert.Equal(210, scratch.Next(210).Length);
        scratch.Reset();
        Assert.Same(first, scratch.Next(144));
        Assert.NotSame(second, scratch.Next(144));
    }

    [Fact]
    public void SweepResetsEachPrefixAndReportsOnlyMeasurements()
    {
        WritePair();
        var corpus = Path.Combine(dir.FullName, "texts.json");
        var report = Path.Combine(dir.FullName, "scores.json");
        File.WriteAllText(corpus, """["ABCABC","BAC"]""");
        var options = Options.Parse(["bench", Base, "--expert-map", WriteMap([0, 1]),
            "--expert-sweep", corpus, "--batch-size", "3", "--report", report]);
        Benchmark.Run(Base, options);
        var json = File.ReadAllText(report);
        Assert.DoesNotContain("ABCABC", json);
        using var doc = JsonDocument.Parse(json);
        Assert.Equal(7, doc.RootElement.GetProperty("positions").GetInt32());
        var scores = doc.RootElement.GetProperty("scores");
        Assert.Equal(2, scores.GetArrayLength());
        Assert.Equal(7, scores[0].GetProperty("downstreamGroups").GetInt32());
        Assert.Equal(0, scores[1].GetProperty("downstreamGroups").GetInt32());
        foreach (var row in scores.EnumerateArray())
        {
            Assert.True(row.GetProperty("meanKl").GetDouble() > 0);
            Assert.True(row.GetProperty("outputRmse").GetDouble() > 0);
            Assert.Equal(152064, row.GetProperty("bytesSaved").GetInt32());
            Assert.Equal(14, row.GetProperty("selectionCounts").EnumerateArray().Sum(n => n.GetInt32()));
            Assert.Equal(7, row.GetProperty("routingWeightSums").EnumerateArray().Sum(n => n.GetDouble()), 5);
        }
        Assert.Throws<IOException>(() => Benchmark.Run(Base, options));
    }

    [Fact]
    public void HeldOutMapsIncludeBaseAndRestoreReference()
    {
        WritePair();
        var corpus = Path.Combine(dir.FullName, "texts.json");
        var report = Path.Combine(dir.FullName, "scores.json");
        File.WriteAllText(corpus, """["ABCABC","BAC"]""");
        var single = Path.Combine(dir.FullName, "single.json");
        File.Move(WriteMap([1]), single);
        var map = WriteMap([0, 1]);
        var options = Options.Parse(["bench", Base, "--expert-map", map, "--expert-sweep", corpus,
            "--compare-maps", $"{single},{map},{single}", "--report", report]);
        Benchmark.Run(Base, options);
        using var doc = JsonDocument.Parse(File.ReadAllText(report));
        var rows = doc.RootElement.GetProperty("comparisons");
        Assert.Equal(4, rows.GetArrayLength());
        Assert.Equal(0, rows[0].GetProperty("donorLayers").GetArrayLength());
        Assert.True(rows[0].GetProperty("meanKl").GetDouble() > 0);
        Assert.True(rows[1].GetProperty("meanKl").GetDouble() > 0);
        Assert.Equal(0, rows[2].GetProperty("meanKl").GetDouble(), 10);
        Assert.Equal(0, rows[2].GetProperty("changedArgmax").GetInt32());
        Assert.Equal(rows[1].GetRawText(), rows[3].GetRawText());
        File.Delete(report);
        File.Delete(single);
        File.Move(WriteMap([1], new string('0', 64)), single);
        WriteMap([0, 1]);
        Assert.Throws<InvalidDataException>(() => Benchmark.Run(Base, options));
        Assert.False(File.Exists(report));
    }

    [Fact]
    public void StableLossAndDivergenceUseTheGivenNextToken()
    {
        var same = TransformerModel.CompareLogits([1024, 1024], [-1024, -1024], 1);
        Assert.Equal(Math.Log(2), same.Loss, 10);
        Assert.Equal(0, same.Kl);
        Assert.False(same.Changed);
        var different = TransformerModel.CompareLogits([0, 0], [0, MathF.Log(3)], 0);
        Assert.Equal(Math.Log(4), different.Loss, 6);
        Assert.Equal(0.5 * Math.Log(4.0 / 3), different.Kl, 6);
        Assert.True(different.Changed);
        Assert.Equal(different.Loss, TransformerModel.NextTokenLoss([0, MathF.Log(3)], 0), 10);
        Assert.Throws<InvalidDataException>(() => TransformerModel.NextTokenLoss([float.NaN, 1], 1));
    }

    [Fact]
    public void RejectConflictingOptions()
    {
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "m", "--remote", "host", "--expert-map", "map"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["plan", "m", "--skip-layers", "1", "--expert-map", "map"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "m", "--expert-sweep", "corpus"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "m", "--expert-map", "map", "--expert-sweep", "texts", "--cuda"]));
    }
}
