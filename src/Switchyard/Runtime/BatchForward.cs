namespace Switchyard;

internal sealed partial class TransformerModel
{
    // A batch contains consecutive positions of one sequence. Only token-local
    // activations scale with the batch size. KV and attention scratch are shared.
    private sealed partial class State
    {
        private Lane[] lanes = [];
        private CpuMatVec[] products = [];
        private int batchLength, batchStart, layerIndex;
        private Action<int>? runStage;
        private Stage stage;
        private enum Stage { DeviceInput, QueryKeyValue, Commit, Attention, GateUp, Down, DeviceFeedForward }

        public void Prefill(IReadOnlyList<int> ids, int start, int end, CancellationToken cancellation)
        {
            if (owner.Cuda?.Moe != null && ObserveExperts == null && start < end)
                start = owner.PrefillMoe(this, ids, start, end, cancellation);
            if (start == end)
                return;
            // DeltaNet updates the same per-layer state at every position.
            var size = owner.loop == null && !owner.hybrid ? owner.Cpu.BatchSize : 1;
            Span<int> block = stackalloc int[size];
            if (size > 1 && owner.Cuda != null && end - start >= 2 * size)
                start = PrefillPairs(ids, start, end, size, cancellation);
            while (start < end)
            {
                cancellation.ThrowIfCancellationRequested();
                var n = Math.Min(size, end - start);
                if (n == 1)
                    owner.Forward(this, ids[start], start, cancellation);
                else
                {
                    for (var t = 0; t < n; t++)
                        block[t] = ids[start + t];
                    ForwardBlock(block[..n], start, cancellation, prefill: true);
                    if (start + n == end)
                        lanes[n - 1].X.CopyTo(X, 0);
                }
                start += n;
            }
        }

        public Action<int, int, Lane>? ObserveExperts { get; init; }
        private float[][] verificationLogits = [];

        public float[][] ScoreBlock(ReadOnlySpan<int> inputs, int start, CancellationToken cancellation)
        {
            if (owner.hybrid)
                throw new NotSupportedException("Hybrid recurrent models require causal single-position scoring.");
            ForwardBlock(inputs, start, cancellation);
            if (verificationLogits.Length < inputs.Length)
                Array.Resize(ref verificationLogits, inputs.Length);
            for (var t = 0; t < inputs.Length; t++)
            {
                var scores = verificationLogits[t] ??= new float[Logits.Length];
                products[t].Prepare(lanes[t].X, new CpuMatVec.Projection(owner.output, scores));
            }
            CpuMatVec.ProjectBatch(products, inputs.Length);
            for (var t = 0; t < inputs.Length; t++)
                Scale(verificationLogits[t], owner.scales.Logits);
            return verificationLogits;
        }

        internal void ForwardBlock(ReadOnlySpan<int> tokens, int start, CancellationToken cancellation,
            bool prefill = false)
        {
            batchStart = start;
            batchLength = tokens.Length;
            if (lanes.Length < batchLength)
            {
                var old = lanes.Length;
                Array.Resize(ref lanes, batchLength);
                Array.Resize(ref products, batchLength);
                for (var i = old; i < batchLength; i++)
                {
                    lanes[i] = new Lane(owner);
                    products[i] = lanes[i].MatVec;
                }
            }
            for (var t = 0; t < batchLength; t++)
                owner.Embed(lanes[t], tokens[t], start + t);

            for (layerIndex = 0; layerIndex < Cache.Length; layerIndex++)
            {
                cancellation.ThrowIfCancellationRequested();
                var layer = owner.layers[layerIndex];
                if (owner.UseDeviceAttention(layer, start + batchLength))
                {
                    Run(Stage.DeviceInput);
                    owner.DeviceAttention(layer, layerIndex, Cache[layerIndex], lanes.AsSpan(0, batchLength), start);
                }
                else
                {
                    Run(Stage.QueryKeyValue);
                    // Commit every earlier K/V before evaluating causal attention.
                    Run(Stage.Commit);
                    Run(Stage.Attention);
                }
                if (layer.Router == null && layer.Experts[0].Resident)
                {
                    Run(Stage.DeviceFeedForward);
                    owner.DenseCuda(layer.Experts[0], lanes.AsSpan(0, batchLength));
                }
                else
                {
                    Run(Stage.GateUp);
                    if (layer.Router == null)
                        Run(Stage.Down);
                    else
                    {
                        EvaluateExperts(layer, lanes.AsSpan(0, batchLength), start, cancellation, prefillLayer: prefill ? layerIndex : -1);
                        if (ObserveExperts != null)
                            for (var t = 0; t < batchLength; t++)
                                ObserveExperts(layer.Id, start + t, lanes[t]);
                    }
                }
            }
            for (var t = 0; t < batchLength; t++)
            {
                owner.AddResidual(lanes[t].X, lanes[t].Projected);
                owner.Normalize(lanes[t].X, owner.outputNorm, lanes[t].X);
            }
        }

        private void Run(Stage next)
        {
            stage = next;
            chunks = Math.Min(Math.Min(jobs, owner.workers.Count), batchLength);
            if (chunks == 1)
                ProcessStage(0);
            else
                owner.workers.Run(runStage ??= ProcessStage);
            if (next is not (Stage.DeviceInput or Stage.Commit or Stage.DeviceFeedForward))
                CpuMatVec.ProjectBatch(products, batchLength);
        }

        private void ProcessStage(int index)
        {
            if (index >= chunks)
                return;
            var layer = owner.layers[layerIndex];
            var cache = Cache[layerIndex];
            for (var t = index; t < batchLength; t += chunks)
            {
                var x = lanes[t];
                var pos = batchStart + t;
                switch (stage)
                {
                    case Stage.DeviceInput:
                    case Stage.QueryKeyValue:
                        if (layerIndex > 0)
                            owner.AddResidual(x.X, x.Projected);
                        owner.Normalize(x.X, layer.AttentionNorm, x.Normalized);
                        if (stage == Stage.DeviceInput)
                            break;
                        x.MatVec.Prepare(x.Normalized, new(layer.Query, x.Query),
                            new(layer.Key, x.Key), new(layer.Value, x.Value));
                        break;
                    case Stage.Commit:
                        owner.TransformHeads(x, layer);
                        cache.Commit(pos, x.Key, x.Value);
                        break;
                    case Stage.Attention:
                        AttendHeads(x, cache, pos, index, 0, jobs);
                        x.MatVec.Prepare(x.Attention, new CpuMatVec.Projection(layer.AttentionOutput, x.Projected));
                        break;
                    case Stage.DeviceFeedForward:
                    case Stage.GateUp:
                        owner.AddResidual(x.X, x.Projected);
                        owner.Normalize(x.X, layer.FeedForwardNorm, x.Normalized);
                        if (stage == Stage.DeviceFeedForward)
                            break;
                        if (layer.Router != null)
                            x.MatVec.Prepare(x.Normalized, new CpuMatVec.Projection(layer.Router, x.RouterScores));
                        else
                        {
                            var dense = layer.Experts[0];
                            x.MatVec.Prepare(x.Normalized, new(dense.Gate, x.Gate), new(dense.Up, x.Up));
                        }
                        break;
                    case Stage.Down:
                        Activate(x);
                        x.MatVec.Prepare(x.Gate, new CpuMatVec.Projection(layer.Experts[0].Down, x.Projected));
                        break;
                }
            }
        }
    }
}
