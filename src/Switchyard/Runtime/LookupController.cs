namespace Switchyard;

// A longer match may be profitable even if a common four-token suffix
// repeatedly predicts the wrong continuation. Learn separately per request.
internal sealed class LookupController
{
    private readonly Window[] windows = new Window[3];
    private double singleMs;
    public int Skipped { get; private set; }

    private struct Window
    {
        public double Cost, Budget;
        public int Samples, Pause, Backoff;
    }

    private ref Window For(int suffix) => ref windows[suffix <= 5 ? 0 : suffix <= 8 ? 1 : 2];

    public bool ShouldSkip(int suffix)
    {
        ref var window = ref For(suffix);
        if (window.Pause == 0)
            return false;
        window.Pause--;
        Skipped++;
        return true;
    }

    // Compare the entire batch with the time to decode the committed
    // prefix plus correction/bonus. Acceptance rate alone misses the cost
    // of touching disjoint experts on partially resident models.
    public void Record(int suffix, int committed, double elapsedMs)
    {
        if (suffix == 0)
        {
            singleMs = singleMs == 0 ? elapsedMs : singleMs + (elapsedMs - singleMs) / 8;
            return;
        }
        if (singleMs == 0)
            return;
        ref var window = ref For(suffix);
        window.Cost += elapsedMs;
        window.Budget += singleMs * committed;
        if (++window.Samples < 4)
            return;
        var pause = window.Cost > window.Budget ? Math.Min(32, Math.Max(8, window.Backoff * 2)) : 0;
        window = new Window { Backoff = pause, Pause = pause };
    }
}
