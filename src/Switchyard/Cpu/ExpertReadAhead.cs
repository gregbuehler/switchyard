using System.Runtime.Intrinsics.X86;

namespace Switchyard;

internal sealed partial class TransformerModel
{
    private sealed partial class State
    {
        private ExpertReadAhead? readAhead;

        // Attention already owns a pinned copy of Normalized. Use the pre-attention
        // residual to guess which host weights to warm while the stream runs.
        // RunLayers overwrites both scratch vectors and routes from the real residual.
        public void WarmHostExperts(Layer layer, int position)
        {
            if (owner.Cpu.Kernel != CpuKernel.Avx2 || !owner.Cpu.Quantize || owner.workers.Count < 2 ||
                layer.Router is not { Device: null } router || !Array.Exists(layer.Experts, static e => !e.Resident))
                return;

            var budget = Math.Min(owner.workers.Count, 8) * (2L << 20);
            if (ExpertReadAhead.Size(layer.Experts[0]) > budget)
                return;

            owner.Normalize(X, layer.FeedForwardNorm, Normalized);
            MatVec.Multiply(Normalized, router, RouterScores);
            readAhead ??= new ExpertReadAhead(owner.workers, owner.expertsUsed);
            readAhead.Run(layer.Experts, RouterScores, budget, position);
        }
    }

    private sealed class ExpertReadAhead(CpuWorkers workers, int active)
    {
        public const int LongContext = 1024;
        private const int MaxExperts = 4;
        private readonly ExpertChoice[] guesses = new ExpertChoice[active];
        private readonly WeightMatrix[] matrices = new WeightMatrix[3 * MaxExperts];
        private Action<int>? prefetch;
        private int count, stride;

        public static long Size(Expert expert) =>
            expert.Gate.Packed && expert.Up.Packed && expert.Down.Packed
                ? (long)expert.Gate.RawBytes.Length + expert.Up.RawBytes.Length + expert.Down.RawBytes.Length
                : long.MaxValue;

        public void Run(Expert[] experts, ReadOnlySpan<float> scores, long remaining, int position)
        {
            if (!ExpertRouting.TryRank(scores, guesses))
                return;

            // A longer KV scan leaves more time to retry hints the CPU drops
            // while earlier misses are outstanding. Keep the byte cap fixed.
            var limit = position < LongContext ? 2 : MaxExperts;
            stride = position < LongContext ? 32 : position < 4096 ? 16 : 8;
            count = 0;
            foreach (var guess in guesses)
            {
                var expert = experts[guess.Id];
                if (expert.Resident)
                    continue;
                remaining -= Size(expert);
                if (remaining < 0)
                    break;
                matrices[count++] = expert.Gate;
                matrices[count++] = expert.Up;
                matrices[count++] = expert.Down;
                if (count == 3 * limit)
                    break;
            }
            if (count != 0)
                workers.Run(prefetch ??= Prefetch);
        }

        private unsafe void Prefetch(int worker)
        {
            var step = stride;
            for (var j = 0; j < count; j++)
            {
                var bytes = matrices[j].RawBytes;
                long first = (long)bytes.Length * worker / workers.Count;
                long end = (long)bytes.Length * (worker + 1) / workers.Count;
                fixed (byte* data = bytes)
                {
                    for (var i = first; i < end; i += step)
                        Sse.Prefetch0(data + i);
                }
            }
        }
    }
}
