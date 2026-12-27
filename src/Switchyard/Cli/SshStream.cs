using System.Diagnostics;

namespace Switchyard;

// A pooled HTTP connection owns one OpenSSH stdio forward to the remote
// loopback service. No local listener or background tunnel is needed.
internal sealed class SshStream : Stream
{
    private readonly Process process;
    private readonly Stream input, output;

    public static HttpClient Connect(Uri address)
    {
        var handler = new SocketsHttpHandler
        {
            UseProxy = false,
            AllowAutoRedirect = false,
            ConnectCallback = (_, token) =>
            {
                token.ThrowIfCancellationRequested();
                return ValueTask.FromResult<Stream>(new SshStream(address));
            }
        };
        return new HttpClient(handler) { BaseAddress = new Uri($"http://127.0.0.1:{address.Port}/") };
    }

    private SshStream(Uri address)
    {
        var start = new ProcessStartInfo("ssh") { UseShellExecute = false, RedirectStandardInput = true, RedirectStandardOutput = true };
        foreach (var arg in new[] { "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=6",
            "-o", "LogLevel=ERROR", "-W", $"127.0.0.1:{address.Port}" })
            start.ArgumentList.Add(arg);
        if (address.UserInfo.Length > 0)
        {
            start.ArgumentList.Add("-l");
            start.ArgumentList.Add(address.UserInfo);
        }
        start.ArgumentList.Add("--");
        start.ArgumentList.Add(address.IdnHost);
        process = Process.Start(start) ?? throw new IOException("Could not start OpenSSH.");
        input = process.StandardOutput.BaseStream;
        output = process.StandardInput.BaseStream;
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing && Interlocked.Exchange(ref disposed, 1) == 0)
        {
            input.Dispose();
            output.Dispose();
            try
            {
                if (!process.HasExited)
                    process.Kill();
            }
            catch (InvalidOperationException) { } // ssh exited after closing its pipes.
            finally { process.Dispose(); }
        }
        base.Dispose(disposing);
    }

    private int disposed;
    public override bool CanRead => input.CanRead;
    public override bool CanWrite => output.CanWrite;
    public override bool CanSeek => false;
    public override long Length => throw new NotSupportedException();
    public override long Position { get => throw new NotSupportedException(); set => throw new NotSupportedException(); }
    public override long Seek(long offset, SeekOrigin origin) => throw new NotSupportedException();
    public override void SetLength(long value) => throw new NotSupportedException();
    public override void Flush() => output.Flush();
    public override Task FlushAsync(CancellationToken token) => output.FlushAsync(token);
    public override int Read(byte[] buffer, int offset, int count) => input.Read(buffer, offset, count);
    public override void Write(byte[] buffer, int offset, int count) => output.Write(buffer, offset, count);
    public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken token = default) =>
        input.ReadAsync(buffer, token);
    public override ValueTask WriteAsync(ReadOnlyMemory<byte> buffer, CancellationToken token = default) =>
        output.WriteAsync(buffer, token);
}
