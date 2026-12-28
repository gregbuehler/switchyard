using System.Net;
using System.Net.Http.Json;
using System.Text.Json;

namespace Switchyard.Tests;

public sealed class QueueTests
{
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    public async Task BusyServiceReportsQueueRejectsExcessAndReleasesCancelledWaiters(int capacity)
    {
        var path = Path.GetTempFileName();
        try
        {
            MoeFixture.Write(path, generated: ["OK"], direct: true);
            using var file = new Gguf(path);
            using var model = new TransformerModel(file);
            using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(20));
            var token = deadline.Token;
            var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            using var release = new ManualResetEventSlim();
            var admitted = 0;
            model.OnRoute = (_, position, _) =>
            {
                // This fixture routes position zero exactly once per admitted request.
                if (position != 0 || Interlocked.Increment(ref admitted) != 1)
                    return;
                started.SetResult();
                release.Wait(token);
            };

            await using var app = Service.Create(model, "fixture", 0, monitor: true, queueSize: capacity);
            await app.StartAsync(token);
            using var client = new HttpClient { BaseAddress = new Uri(app.Urls.Single()) };
            Task<HttpResponseMessage> Submit(CancellationToken cancellation) =>
                client.PostAsJsonAsync("v1/chat/completions", new
                {
                    model = "fixture",
                    messages = new[] { new { role = "user", content = "Hello" } },
                    max_tokens = 2,
                    temperature = 0
                }, cancellation);

            async Task WaitForStatus(string phase, int queued)
            {
                while (true)
                {
                    var status = await client.GetFromJsonAsync<ServiceStatus>("switchyard/v1/status", token);
                    Assert.Equal(capacity, status!.QueueCapacity);
                    if (status.Phase == phase && status.Queued == queued)
                        return;
                    await Task.Delay(10, token);
                }
            }

            try
            {
                var first = Submit(token);
                await started.Task.WaitAsync(token);
                await WaitForStatus("prefill", 0);

                using var cancel = CancellationTokenSource.CreateLinkedTokenSource(token);
                var waiting = capacity == 0 ? null : Submit(cancel.Token);
                await WaitForStatus("prefill", capacity);
                using var excess = await Submit(token);
                Assert.Equal(HttpStatusCode.TooManyRequests, excess.StatusCode);
                var body = await excess.Content.ReadFromJsonAsync<JsonElement>(token);
                Assert.Equal("server_busy", body.GetProperty("error").GetProperty("code").GetString());

                Task<HttpResponseMessage>? replacement = null;
                if (waiting != null)
                {
                    Assert.False(waiting.IsCompleted);
                    cancel.Cancel();
                    await Assert.ThrowsAnyAsync<OperationCanceledException>(() => waiting);
                    await WaitForStatus("prefill", 0);
                    replacement = Submit(token);
                    await WaitForStatus("prefill", 1);
                }

                Assert.Equal(1, Volatile.Read(ref admitted));
                release.Set();
                using var initial = await first;
                initial.EnsureSuccessStatusCode();
                if (replacement == null)
                    await WaitForStatus("idle", 0);
                using var next = await (replacement ?? Submit(token));
                next.EnsureSuccessStatusCode();
                await WaitForStatus("idle", 0);
                Assert.Equal(2, Volatile.Read(ref admitted));
            }
            finally
            {
                release.Set();
                await app.StopAsync();
            }
        }
        finally
        {
            File.Delete(path);
        }
    }
}
