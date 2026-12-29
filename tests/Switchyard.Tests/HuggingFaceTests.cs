using System.Net;
using System.Net.Http.Json;
using System.Security.Cryptography;

namespace Switchyard.Tests;

public sealed class HuggingFaceTests : IDisposable
{
    private const string Commit = "0123456789abcdef0123456789abcdef01234567";
    private const string Repo = "Publisher/Model-GGUF";
    private readonly DirectoryInfo root = Directory.CreateTempSubdirectory();
    private readonly StringWriter output = new();
    private readonly StringWriter progress = new();
    private readonly HubHandler handler = new();
    private string Models => Path.Combine(root.FullName, "models");

    public void Dispose()
    {
        handler.Dispose();
        root.Delete(recursive: true);
    }

    private sealed class HubHandler : HttpMessageHandler
    {
        public List<Uri> Requests { get; } = [];
        public Queue<HttpResponseMessage> Responses { get; } = new();

        public void Json(object body) =>
            Responses.Enqueue(new HttpResponseMessage { Content = JsonContent.Create(body) });

        public void Weights(byte[] data) =>
            Responses.Enqueue(new HttpResponseMessage { Content = new ByteArrayContent(data) });

        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken token)
        {
            Requests.Add(request.RequestUri!);
            return Task.FromResult(Responses.Dequeue());
        }
    }

    private async Task Run(params string[] args)
    {
        using var client = new HttpClient(handler, disposeHandler: false);
        await new HuggingFace(client, Models, output, progress).ExecuteAsync(args, CancellationToken.None);
    }

    private static object Metadata(byte[] data, params string[] names) => new
    {
        id = Repo,
        sha = Commit,
        siblings = names.Select(rfilename => new
        {
            rfilename,
            size = data.Length,
            lfs = new { sha256 = Convert.ToHexStringLower(SHA256.HashData(data)) }
        })
    };

    [Fact]
    public async Task SearchEscapesTheQueryAndFiltersOutShardsAndProjectors()
    {
        handler.Json(new[]
        {
            new { id = Repo, downloads = 42, siblings = new[] { new { rfilename = "weights.gguf" }, new { rfilename = "README.md" } } },
            new { id = "a/split", downloads = 2, siblings = new[] { new { rfilename = "model-00001-of-00003.gguf" }, new { rfilename = "mmproj-F16.gguf" } } }
        });
        await Run("search", "a & b", "--limit", "3");
        var url = Assert.Single(handler.Requests);
        Assert.Equal("https://huggingface.co/api/models", url.GetLeftPart(UriPartial.Path));
        Assert.Contains("search=a%20%26%20b", url.Query);
        Assert.Contains("filter=gguf", url.Query);
        Assert.Contains("gated=false", url.Query);
        Assert.Contains("limit=3", url.Query);
        Assert.Contains(Repo, output.ToString());
        Assert.Contains("weights.gguf", output.ToString());
        Assert.DoesNotContain("a/split", output.ToString());
        Assert.False(Directory.Exists(Models));
    }

    [Fact]
    public async Task ListAndAmbiguousSelectionsNeverDownloadWeights()
    {
        var metadata = Metadata(new byte[32], "a/Q4_K_M.gguf", "v2-Q4_K_M.gguf", "v2-Q8_0.gguf");
        for (var i = 0; i < 4; i++)
            handler.Json(metadata);
        await Run("pull", Repo, "--list");
        Assert.Contains("a/Q4_K_M.gguf", output.ToString());
        Assert.Contains("v2-Q8_0.gguf", output.ToString());
        Assert.Contains("MiB", output.ToString());
        await Assert.ThrowsAsync<ArgumentException>(() => Run("pull", Repo));
        await Assert.ThrowsAsync<ArgumentException>(() => Run("pull", Repo, "--quant", "Q4_K_M"));
        await Assert.ThrowsAsync<ArgumentException>(() => Run("pull", Repo, "--file", "missing.gguf"));
        Assert.Contains("v2-Q4_K_M.gguf", progress.ToString());
        Assert.False(Directory.Exists(Models));
    }

    [Fact]
    public async Task PullPinsResolvedCommitFlattensSubdirectoriesAndReusesVerifiedWeights()
    {
        var fixture = Path.Combine(root.FullName, "fixture.gguf");
        MoeFixture.Write(fixture);
        var data = await File.ReadAllBytesAsync(fixture);
        var metadata = Metadata(data, "folder A/name-Q8_0.gguf", "name-Q4_K_M.gguf");
        handler.Json(metadata);
        handler.Weights(data);
        handler.Json(metadata);

        await Run("pull", Repo, "--revision", "release", "--quant", "q8_0");
        var file = Path.Combine(Models, "name-Q8_0.gguf");
        Assert.Equal(file, output.ToString().Trim());
        Assert.Equal(file, Assert.Single(Directory.GetFiles(Models)));
        using (var model = new Gguf(file))
            Assert.Equal(3, model.Config.ExpertCount);
        await Run("pull", Repo, "--file", "folder A/name-Q8_0.gguf");
        Assert.Contains("Already downloaded", progress.ToString());
        Assert.Equal(3, handler.Requests.Count);
        Assert.Equal($"/api/models/{Repo}/revision/release?blobs=true", handler.Requests[0].PathAndQuery);
        Assert.Equal($"/{Repo}/resolve/{Commit}/folder%20A/name-Q8_0.gguf", handler.Requests[1].PathAndQuery);
        Assert.Equal($"/api/models/{Repo}?blobs=true", handler.Requests[2].PathAndQuery);
    }

    [Fact]
    public async Task PullRefusesToOverwriteDifferentContentsEvenAtTheSameSize()
    {
        Directory.CreateDirectory(Models);
        var path = Path.Combine(Models, "same.gguf");
        var original = new byte[24];
        await File.WriteAllBytesAsync(path, original);
        handler.Json(Metadata(Enumerable.Repeat((byte)1, 24).ToArray(), "same.gguf"));
        await Assert.ThrowsAsync<IOException>(() => Run("pull", Repo));
        Assert.Equal(original, await File.ReadAllBytesAsync(path));
        Assert.Single(handler.Requests);
    }

    [Theory]
    [InlineData("incorrect hash", "SHA-256")]
    [InlineData("truncated", "bytes")]
    [InlineData("bad header", "GGUF version 3")]
    public async Task FailedVerificationLeavesNoPartialFile(string failure, string message)
    {
        var data = new byte[32];
        handler.Json(Metadata(data, "model.gguf"));
        var body = (byte[])data.Clone();
        if (failure == "incorrect hash")
            body[0] = 1;
        handler.Weights(failure == "truncated" ? body[..24] : body);

        var error = await Assert.ThrowsAsync<InvalidDataException>(() => Run("pull", Repo));
        Assert.Contains(message, error.Message);
        Assert.Empty(Directory.GetFiles(Models));
        Assert.Equal("", output.ToString());
    }

    [Theory]
    [InlineData("../bad.gguf")]
    [InlineData("bad/../file.gguf")]
    [InlineData("/root/file.gguf")]
    [InlineData("C:\\file.gguf")]
    [InlineData("bad\nfile.gguf")]
    [InlineData("mmproj.gguf")]
    [InlineData("weights-00001-of-00002.gguf")]
    [InlineData("NUL.gguf")]
    public async Task RejectsUnsafeOrUnsupportedPathsFromHub(string path)
    {
        handler.Json(Metadata(new byte[24], path));
        await Assert.ThrowsAsync<InvalidDataException>(() => Run("pull", Repo));
        Assert.Single(handler.Requests);
        Assert.Empty(root.GetFileSystemInfos());
    }

    [Fact]
    public async Task RequiresDigestAndHonorsExplicitCommit()
    {
        handler.Json(new { sha = Commit, siblings = new[] { new { rfilename = "model.gguf", size = 24 } } });
        handler.Json(Metadata(new byte[24], "model.gguf"));
        await Assert.ThrowsAsync<InvalidDataException>(() => Run("pull", Repo));
        await Assert.ThrowsAsync<InvalidDataException>(() => Run("pull", Repo, "--revision", new string('a', 40)));
        Assert.False(Directory.Exists(Models));
    }

    [Fact]
    public async Task BadArgumentsFailBeforeAnyRequest()
    {
        await Assert.ThrowsAsync<ArgumentException>(() => Run("search", "x", "--limit", "0"));
        await Assert.ThrowsAsync<ArgumentException>(() => Run("search", "x", "--limit", "51"));
        await Assert.ThrowsAsync<ArgumentException>(() => Run("pull", "https://example.com/foo"));
        await Assert.ThrowsAsync<ArgumentException>(() => Run("pull", Repo, "--file", "../x.gguf"));
        await Assert.ThrowsAsync<ArgumentException>(() => Run("pull", Repo, "--revision", ".."));
        await Assert.ThrowsAsync<ArgumentException>(() => Run("pull", Repo, "--list", "--quant", "Q8_0"));
        await Assert.ThrowsAsync<ArgumentException>(() => Run("pull", Repo, "--file", "x.gguf", "--quant", "Q8_0"));
        Assert.Empty(handler.Requests);
    }

    [Fact]
    public async Task CancellationWhileStreamingRemovesTheTemporaryFile()
    {
        using var cancel = new CancellationTokenSource();
        using var client = new HttpClient(handler, disposeHandler: false);
        var body = new byte[32];
        handler.Json(Metadata(body, "model.gguf"));
        handler.Responses.Enqueue(new HttpResponseMessage { Content = new StreamContent(new CancelOnRead(body, cancel)) });
        var hub = new HuggingFace(client, Models, output, progress);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => hub.ExecuteAsync(["pull", Repo], cancel.Token));
        Assert.Empty(Directory.GetFiles(Models));
        Assert.Equal("", output.ToString());
    }

    private sealed class CancelOnRead(byte[] body, CancellationTokenSource cancel) : MemoryStream(body)
    {
        public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken cancellationToken = default)
        {
            cancel.Cancel();
            return base.ReadAsync(buffer, cancellationToken);
        }
    }

    [Fact]
    public async Task ExplainsGatedDownloadFailure()
    {
        handler.Json(Metadata(new byte[32], "gated.gguf"));
        handler.Responses.Enqueue(new HttpResponseMessage(HttpStatusCode.Forbidden));
        var error = await Assert.ThrowsAsync<HttpRequestException>(() => Run("pull", Repo));
        Assert.Contains("ungated", error.Message);
        Assert.Empty(Directory.GetFiles(Models));
    }
}
