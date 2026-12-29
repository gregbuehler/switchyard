using System.Diagnostics;

namespace Switchyard.Tests;

public sealed class CliTests
{
    [Fact]
    public async Task InspectReportsModelSizeThroughAFileLink()
    {
        // Unprivileged Windows runners cannot always create symbolic links.
        if (OperatingSystem.IsWindows())
            return;
        var directory = Directory.CreateTempSubdirectory();
        try
        {
            var file = Path.Combine(directory.FullName, "original.gguf");
            var link = Path.Combine(directory.FullName, "alias.gguf");
            MoeFixture.Write(file, width: 128);
            File.CreateSymbolicLink(link, file);
            var expected = new FileInfo(file).Length / 1048576.0;
            Assert.True(expected > 0.1);
            Assert.Contains($"({expected:F1} MiB)", await Run("inspect", link));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    [Fact]
    public async Task ExecutableOffersModelDiscoveryWithoutNetworkAccessForHelp()
    {
        var help = await Run("--help");
        Assert.Contains(HuggingFace.SearchHelp, help);
        Assert.Contains(HuggingFace.PullHelp, help);
        Assert.Equal(HuggingFace.SearchHelp, await Run("search", "--help"));
        Assert.Equal(HuggingFace.PullHelp, await Run("pull", "--help"));
    }

    [Fact]
    public async Task ExecutableReportsVersionAndRunsChat()
    {
        var version = typeof(Options).Assembly.GetName().Version!.ToString(3);
        Assert.Equal($"Switchyard {version}", await Run("--version"));
        var model = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(model, generated: ["OK"], direct: true);
            Assert.Equal("OK", await Run("run", model, "Hello", "--chat", "--temperature", "0", "--max-tokens", "4"));
        }
        finally
        {
            File.Delete(model);
        }
    }

    // The release job supplies the executable extracted from the archive.
    private static async Task<string> Run(params string[] args)
    {
        var binary = Environment.GetEnvironmentVariable("SWITCHYARD_TEST_BINARY");
        var start = new ProcessStartInfo(binary ?? "dotnet")
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };
        if (binary == null)
            start.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "Switchyard.dll"));
        foreach (var arg in args)
            start.ArgumentList.Add(arg);

        using var process = Process.Start(start)!;
        var output = process.StandardOutput.ReadToEndAsync();
        var error = process.StandardError.ReadToEndAsync();
        using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(30));
        try
        {
            await process.WaitForExitAsync(deadline.Token);
        }
        catch (OperationCanceledException)
        {
            process.Kill(entireProcessTree: true);
            throw;
        }
        Assert.True(process.ExitCode == 0, await error);
        return (await output).TrimEnd();
    }
}
