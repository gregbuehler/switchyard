using System.Security.Cryptography;

namespace Switchyard;

internal sealed partial class HuggingFace
{
    private async Task DownloadAsync(string url, string target, long size, string sha256, CancellationToken token)
    {
        if (File.Exists(target))
        {
            progress.WriteLine($"Checking {target}…");
            await using var existing = File.OpenRead(target);
            if (existing.Length != size || !Matches(await SHA256.HashDataAsync(existing, token), sha256))
                throw new IOException($"{target} already exists with different contents. Move it before pulling this file.");
            CheckVersion(existing);
            progress.WriteLine("Already downloaded. SHA-256 verified.");
            return;
        }

        Directory.CreateDirectory(directory);
        progress.WriteLine($"Downloading {Path.GetFileName(target)} ({size / 1048576d:F1} MiB)");
        using var response = await http.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, token);
        CheckStatus(response);
        if (response.Content.Headers.ContentLength is long length && length != size)
            throw new InvalidDataException($"Expected {size} bytes from Hugging Face, received a length of {length}.");
        await using var source = await response.Content.ReadAsStreamAsync(token);

        // A partial or unverified file must never appear in the model library.
        var temporary = Path.Combine(directory, $".{Guid.NewGuid():N}.gguf.part");
        var file = new FileStream(temporary, FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None,
            bufferSize: 1, FileOptions.Asynchronous | FileOptions.SequentialScan);
        try
        {
            await using (file)
            {
                await CopyAsync(source, file, size, sha256, token);
                CheckVersion(file);
            }
            token.ThrowIfCancellationRequested();
            File.Move(temporary, target);
            progress.WriteLine("SHA-256 verified.");
        }
        finally
        {
            File.Delete(temporary);
        }
    }

    private async Task CopyAsync(Stream source, Stream file, long size, string sha256, CancellationToken token)
    {
        // ResponseHeadersRead ends HttpClient's timeout at the headers. Time out
        // stalled reads without putting a deadline on the entire download.
        using var idle = CancellationTokenSource.CreateLinkedTokenSource(token);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var buffer = new byte[256 * 1024];
        long total = 0;
        var next = 10;
        while (true)
        {
            idle.CancelAfter(TimeSpan.FromMinutes(2));
            var count = await source.ReadAsync(buffer, idle.Token);
            if (count == 0)
                break;
            if (count > size - total)
                throw new InvalidDataException($"Download exceeded the expected {size} bytes.");
            hash.AppendData(buffer, 0, count);
            await file.WriteAsync(buffer.AsMemory(0, count), token);
            total += count;
            var percent = (int)(100d * total / size);
            if (percent >= next)
            {
                progress.WriteLine($"{percent,3}%  {total / 1048576d:F1} MiB");
                next = (percent / 10 + 1) * 10;
            }
        }
        if (total != size)
            throw new InvalidDataException($"Incomplete download. Expected {size} bytes, received {total}.");
        if (!Matches(hash.GetHashAndReset(), sha256))
            throw new InvalidDataException("Downloaded file failed SHA-256 verification.");
    }

    private static bool Matches(byte[] hash, string sha256) =>
        Convert.ToHexString(hash).Equals(sha256, StringComparison.OrdinalIgnoreCase);

    private static void CheckVersion(Stream stream)
    {
        stream.Position = 0;
        using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: true);
        Gguf.CheckVersion(reader);
    }
}
