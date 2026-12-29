namespace Switchyard;

internal sealed partial class TransformerModel
{
    private sealed partial class State
    {
        private int PrefillPairs(IReadOnlyList<int> ids, int start, int end, int size, CancellationToken cancellation)
        {
            var gpu = owner.Cuda!;
            var limit = Math.Min(end, gpu.KvTokens);
            if (limit - start < 2 * size || owner.expertCount == 0 || ObserveExperts != null ||
                gpu.Stats.Experts == (long)owner.expertCount * owner.layers.Length ||
                !owner.layers.All(layer => layer.Router != null && owner.CanOffload(layer)))
                return start;

            cancellation.ThrowIfCancellationRequested();
            var first = new PromptBatch(owner, size);
            var second = new PromptBatch(owner, size);
            // Only diagnostics need to retain the second block's routes.
            var deferred = owner.OnRoute == null ? null :
                new ExpertChoice[checked(owner.layers.Length * size * owner.expertsUsed)];
            while (limit - start >= 2 * size)
            {
                cancellation.ThrowIfCancellationRequested();
                ForwardPair(first, second, ids, start, deferred, cancellation);
                start += 2 * size;
            }
            return start;
        }

        public sealed class PromptBatch
        {
            public readonly Lane[] Lanes;
            public readonly CpuMatVec[] Products;
            public int Start, Index;
            public bool Ready;

            public PromptBatch(TransformerModel model, int size)
            {
                Lanes = new Lane[size];
                Products = new CpuMatVec[size];
                for (var i = 0; i < size; i++)
                {
                    Lanes[i] = new Lane(model);
                    Products[i] = Lanes[i].MatVec;
                }
            }
        }

        private void SelectBatch(PromptBatch batch)
        {
            batchStart = batch.Start;
            batchLength = batch.Lanes.Length;
            layerIndex = batch.Index;
            lanes = batch.Lanes;
            products = batch.Products;
        }

        // Interleave two full batches A and B, visiting A0, B0, A1, B1...
        // B sees A's committed prefix at each layer. A can start the next
        // layer as soon as its own experts finish, independently of B.
        private void ForwardPair(PromptBatch first, PromptBatch second, IReadOnlyList<int> ids, int start,
            ExpertChoice[]? deferred, CancellationToken cancellation)
        {
            var size = first.Lanes.Length;
            var depth = owner.layers.Length;
            first.Start = start;
            second.Start = start + size;
            for (var i = 0; i < size; i++)
            {
                owner.Embed(first.Lanes[i], ids[start + i], start + i);
                owner.Embed(second.Lanes[i], ids[second.Start + i], second.Start + i);
            }

            var stride = size * owner.expertsUsed;
            var current = first;
            var next = second;
            current.Index = 0;
            current.Ready = false;
            SelectBatch(current);
            Run(Stage.DeviceInput);
            for (var step = 0; step < 2 * depth; step++)
            {
                cancellation.ThrowIfCancellationRequested();
                var layer = owner.layers[current.Index];
                if (!current.Ready)
                    owner.DeviceAttention(layer, current.Index, Cache[current.Index], current.Lanes, current.Start);
                Run(Stage.GateUp);

                var more = step + 1 < 2 * depth;
                if (more)
                {
                    next.Index = (step + 1) / 2;
                    next.Ready = false;
                    SelectBatch(next);
                    Run(Stage.DeviceInput);
                }
                var pending = current == second && deferred != null
                    ? deferred.AsSpan(current.Index * stride, stride) : default;
                EvaluateExperts(layer, current.Lanes, current.Start, cancellation, more ? next : null, pending, prefillLayer: current.Index);
                (current, next) = (next, current);
            }

            // Keep callback order identical to the serial schedule.
            if (deferred != null)
                for (var i = 0; i < depth; i++)
                    for (var t = 0; t < size; t++)
                        owner.OnRoute?.Invoke(owner.layers[i].Id, second.Start + t,
                            deferred.AsSpan(i * stride + t * owner.expertsUsed, owner.expertsUsed));
            var last = second.Lanes[^1];
            owner.AddResidual(last.X, last.Projected);
            owner.Normalize(last.X, owner.outputNorm, X);
        }
    }
}
