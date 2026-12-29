using System.Security.Cryptography;

namespace Switchyard.Tests;

public class FidelityTests
{
    [Fact]
    public void ScoresUseAllLogitsAndDistinguishRankFromMembership()
    {
        var scores = new FidelityScores();
        Assert.Throws<InvalidDataException>(() => scores.Finish());
        scores.Add(3, [0, 0, 0, 0, 0, 0], [2, 2, 2, 2, 2, 2], 0);
        scores.AddRoutes([1, 2], [2, 1], 3);
        var exact = scores.Finish();
        Assert.Equal(6, exact.Perplexity, 10);
        Assert.Equal(0, exact.MeanKl, 10);
        Assert.Equal(1, exact.ExpertOverlap);
        Assert.Equal(0, exact.FirstExpert);
        var window = new FidelityScores();
        window.Add(10, [5, 3, 2, 1, 0, -1], [-1, 3, 2, 1, 0, 5], 0);
        window.AddRoutes([1, 2], [1, 0], 3);
        scores.Merge(window);
        var result = scores.Finish();
        Assert.Equal(10, result.WorstPosition);
        Assert.Equal(2, result.LargestDisagreementMargin);
        Assert.Equal(0.5, result.Top1);
        Assert.Equal(0.9, result.Top5Overlap);
        Assert.Equal(3, result.DeltaNll, 10);
        Assert.True(result.MeanKl > 0);
        Assert.Equal(result.MaxKl, result.P95Kl);
        Assert.Equal(0.75, result.ExpertOverlap);
        Assert.Equal(0.5, result.FirstExpert);
        Assert.Throws<InvalidDataException>(() => scores.Add(0, [1, 2, 3, 4, 5], [1, 2, float.NaN, 4, 5], 0));
        Assert.Throws<InvalidDataException>(() => scores.AddRoutes([1, 2], [2, 2], 3));
        Assert.Throws<InvalidDataException>(() => scores.AddRoutes([-1], [1], 3));
    }

    [Fact]
    public void CaptureReplaysSeparatedWindowsAndRejectsMismatches()
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, attention: true);
            using var file = new Gguf(path);
            using var model = new TransformerModel(file);
            var hash = new string('a', 64);
            using var data = new MemoryStream();
            using var writer = new BinaryWriter(data);
            writer.Write("SYF1"u8);
            writer.Write(hash.ToCharArray());
            const string text = "ABCA";
            foreach (var dim in new[] { 259, 1, 2, text.Length, text.Length, 2, 1 })
                writer.Write(dim);
            writer.Write(text.ToCharArray());
            int tokenOffset = (int)data.Position;
            foreach (var id in text)
                writer.Write((int)id);
            foreach (int start in new[] { 0, 2 })
            {
                var session = model.CreateSession(text[..(start + 1)], 1);
                session.Prefill(default);
                session.Decode(default);
                writer.Write(start);
                writer.Write(start);
                writer.Write(start == 0 ? 1 : 0);
                foreach (var value in session.LastLogits)
                    writer.Write(value);
            }

            var bytes = data.ToArray();
            var result = model.ReadFidelity(new MemoryStream(bytes), hash);
            Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(bytes)), result.Hash);
            Assert.Equal(2, result.Total.Rows);
            Assert.Equal(1, result.Total.ExpertOverlap);
            Assert.Equal(0, result.Total.MeanKl, 9);
            Assert.Equal([0, 2], result.Windows.Keys);
            Assert.Throws<InvalidDataException>(() => model.ReadFidelity(new MemoryStream(bytes), new string('b', 64)));
            Assert.Throws<EndOfStreamException>(() => model.ReadFidelity(new MemoryStream(bytes[..^1]), hash));
            Assert.Throws<InvalidDataException>(() => model.ReadFidelity(new MemoryStream([.. bytes, 0]), hash));
            var invalid = bytes.ToArray();
            invalid[tokenOffset + text.Length * 4] = 3;
            Assert.Throws<InvalidDataException>(() => model.ReadFidelity(new MemoryStream(invalid), hash));
            bytes[tokenOffset]++;
            Assert.Throws<InvalidDataException>(() => model.ReadFidelity(new MemoryStream(bytes), hash));
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void ReplayAndTensorPrefillAreExplicitOptions()
    {
        string[] args = ["bench", "test.gguf", "--fidelity", "ref.bin", "--report", "out.json"];
        Assert.Equal("ref.bin", Options.Parse(args).Fidelity);
        Assert.Throws<ArgumentException>(() => Options.Parse([.. args, "--tasks", "tasks.json"]));
        Assert.Throws<ArgumentException>(() => Options.Parse([.. args, "--cuda-tensor-prefill"]));
        var options = Options.Parse([.. args, "--cuda-tensor-prefill", "--cuda-kv", "512", "--kv-cache", "f16", "--batch-size", "16"]);
        Assert.True(options.Cuda?.TensorPrefill);
    }
}
