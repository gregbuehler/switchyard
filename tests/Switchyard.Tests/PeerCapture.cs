namespace Switchyard.Tests;

internal static class PeerCapture
{
    private sealed record Reference(int[] Prompt, Step[] Steps);
    private sealed record Step(int[][] Experts, int[] Ids, float[] Logits);

    public static (int Matched, int Overlap, int RankOne, double Rms, float MaxError)
        Compare(TransformerModel model, string resource, string prompt)
    {
        using var source = typeof(PeerCapture).Assembly.GetManifestResourceStream(resource)!;
        var reference = System.Text.Json.JsonSerializer.Deserialize<Reference>(source,
            System.Text.Json.JsonSerializerOptions.Web)!;
        var session = model.CreateChat([new("user", prompt)], new Reasoning(false),
            new SamplingOptions(Temperature: 0), reference.Steps.Length);
        Assert.Equal(reference.Prompt, session.PromptIds);
        var prefix = reference.Prompt.ToList();
        var routes = new int[reference.Steps[0].Experts.Length][];
        int matched = 0, overlap = 0, rankOne = 0;
        double squaredError = 0;
        float maxError = 0;
        model.OnRoute = (layer, position, choices) =>
        {
            if (position == prefix.Count - 1)
                routes[layer] = choices.ToArray().Select(x => x.Id).ToArray();
        };
        for (var i = 0; i < reference.Steps.Length; i++)
        {
            var step = reference.Steps[i];
            // After any disagreement evaluate the peer prefix. Never compare
            // distributions or expert IDs conditioned on different text.
            if (matched < i)
                session = new TransformerModel.Session(model, prefix.ToArray(), 1, [], Sampling.Greedy, null, null);
            if (session.CompletionTokens == 0)
                session.Prefill(default);
            if (session.Decode(default).Id == step.Ids[0])
                matched++;
            for (var layer = 0; layer < routes.Length; layer++)
            {
                Assert.NotNull(routes[layer]);
                overlap += routes[layer].Intersect(step.Experts[layer]).Count();
                rankOne += routes[layer][0] == step.Experts[layer][0] ? 1 : 0;
            }
            for (var j = 0; j < step.Ids.Length; j++)
            {
                var error = Math.Abs(session.LastLogits[step.Ids[j]] - step.Logits[j]);
                squaredError += error * error;
                maxError = Math.Max(maxError, error);
            }
            prefix.Add(step.Ids[0]);
            Array.Clear(routes);
        }
        model.OnRoute = null;
        int steps = reference.Steps.Length, layers = routes.Length;
        var rms = Math.Sqrt(squaredError / reference.Steps.Sum(s => s.Ids.Length));
        var choices = reference.Steps.Sum(s => s.Experts.Sum(e => e.Length));
        Console.WriteLine($"Peer top-1 {matched}/{steps}, expert overlap {overlap}/{choices}, first expert {rankOne}/{steps * layers}, logit RMS {rms:F5}, max {maxError:F5}");
        return (matched, overlap, rankOne, rms, maxError);
    }
}
