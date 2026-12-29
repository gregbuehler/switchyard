namespace Switchyard;

internal sealed partial class TransformerModel
{
    public CudaBackend? Cuda { get; }

    private CudaBackend LoadCuda(CudaOptions options, ModelConfig config, LayerPlan plan)
    {
        // Sparse batches use one tile per four assignments to the same
        // expert, at worst one per assignment. Allow distinct float and
        // rounded inputs and an output slot for every routed contribution.
        var logits = options.Verification ? Math.Min(8, Cpu.BatchSize) : 1;
        var elements = checked(Math.Max(logits * (Tokenizer.Count + width),
            Cpu.BatchSize * Math.Max(Math.Max(width + queryWidth + 2 * kvWidth, queryWidth + width),
                expertCount == 0 ? 2 * (width + hiddenWidth) :
                2 * width + expertsUsed * (CudaBackend.TileFloats + 1 + width + hiddenWidth))));
        DeviceRouter.Validate(options, config);
        if (options.DeviceRouting)
        {
            deviceRouters = new DeviceRouter?[layers.Length];
            elements = checked(elements + expertCount + 2 * expertsUsed);
        }
        var kvBytes = CudaBackend.KvReservation(options, config, plan, Cpu);
        var prefillBytes = CudaBackend.PrefillReservation(options, config, Cpu, kvBytes);
        if (prefillBytes > 0 && (plan.Repeat != null || layers.All(l => ExpertSize(l.Experts[0]) > prefillBytes)))
            throw new ArgumentException("CUDA prefill needs a non-looping plan and room for at least one complete expert.");
        if (kvBytes != 0)
        {
            // Dense models may have just enough scratch for attention's output.
            // Reserve two history splits at full batch for Tensor Core prefill.
            int partials = options.TensorPrefill ? checked(2 * heads * (headWidth + 2)) : 0;
            elements = Math.Max(elements, checked(2 * headWidth +
                Cpu.BatchSize * (headWidth + 2 * width + 2 * queryWidth + 2 * kvWidth + partials)));
            if (options.Graphs)
                elements = checked(elements + CudaBackend.PositionHeader);
        }
        var moe = MoeShape.Create(options, config, Cpu);
        if (moe != null && layers.Any(l => l.Router?.Type != 0 || l.Query.Type != 8 || l.Key.Type != 8 ||
            l.Value.Type != 8 || l.AttentionOutput.Type != 8 ||
            l.Experts.Any(e => e.Gate.Type != 12 || e.Up.Type != 12 || e.Down.Type != 12)))
            throw new ArgumentException("CUDA MoE prefill needs Q4_K experts, Q8_0 attention projections and FP32 routers.");
        var device = new CudaBackend(options, elements);
        try
        {
            if (kvBytes != 0)
                device.ReserveKv(options.KvTokens, layers.Length, kvBytes, Cpu.KvPrecision);
            if (moe != null)
                device.InitializeMoe(moe, options.MoeMinimum, output);
            if (prefillBytes > 0)
                device.ReservePrefill(prefillBytes);
            device.Reserve(false, output);
            foreach (var layer in layers)
            {
                device.Reserve(false, layer.Query, layer.Key, layer.Value);
                device.Reserve(false, layer.AttentionOutput);
                if (layer.Router == null)
                {
                    var dense = layer.Experts[0];
                    device.Reserve(false, dense.Gate, dense.Up);
                    device.Reserve(false, dense.Down);
                }
            }
            if (expertCount > 0)
            {
                var ids = layers.Select(l => l.Id).ToArray();
                var costs = layers.Select(l => ExpertSize(l.Experts[0])).ToArray();
                if (options.KvExperts)
                    device.ReserveKvExperts(costs, expertCount);
                var resident = new int[layers.Length];
                foreach (var (index, id) in CudaPlacementPlanner.Order(options, ids, expertCount, costs))
                {
                    var e = layers[index].Experts[id];
                    var before = device.WeightBytes;
                    device.Reserve(true, e.Gate, e.Up, e.Down);
                    if (deviceRouters != null && device.WeightBytes > before &&
                        ++resident[index] == expertCount && DeviceRouter.Bytes(config) <= device.Budget - device.WeightBytes)
                    {
                        var router = new DeviceRouter(layers[index].Router!);
                        device.Reserve(false, router.Weights, router.Table);
                        deviceRouters[index] = router;
                    }
                }
                if (options.Placement == CudaPlacement.Adaptive)
                    adaptive = new AdaptivePlacement(options, ids, expertCount, costs);
                if (options.Placement is CudaPlacement.Rolling or CudaPlacement.Smoothed or CudaPlacement.Prefetch or CudaPlacement.Cost)
                {
                    rollingCosts = costs;
                    rollingBenefit = options.SavingsUs?.Select((us, i) => us / costs[i]).ToArray();
                }
            }
            options.ExpectedResidency?.RequireMatch(device.Residency);
            if (deviceRouters != null && deviceRouters.All(r => r == null))
                throw new ArgumentException(DeviceRouter.NoLayer);
            device.Upload();
            if (deviceRouters != null)
                for (var index = 0; index < layers.Length; index++)
                    if (deviceRouters[index] is { } router)
                    {
                        var experts = layers[index].Experts;
                        device.UploadTable(router, id => (experts[id].Gate, experts[id].Up, experts[id].Down));
                    }
            if (moe != null && !layers.All(CanOffload))
                throw new ArgumentException("CUDA MoE prefill needs all attention projections resident. Increase the GPU budget.");
            if (kvBytes != 0 && !layers.Any(CanOffload))
                throw new ArgumentException("CUDA KV needs a complete resident attention layer. Increase the GPU budget.");
            if (options.AdaptivePrefill)
                CalibratePrefill(device);
            return device;
        }
        catch
        {
            // Load-time calibration may already have started the CPU team.
            try { device.Dispose(); }
            finally { workers.Dispose(); }
            throw;
        }
    }

    private void EnqueueFeedForward(CudaBackend gpu, Expert expert, int offset, int work, int n)
    {
        var elements = n * width;
        var hidden = n * hiddenWidth;
        var gate = 2 * work;
        gpu.UploadInput(offset, elements);
        // In mixed groups the F32 sibling must see the original input.
        if (!expert.Gate.Packed)
            gpu.Multiply(expert.Gate, offset, gate, n);
        if (!expert.Up.Packed)
            gpu.Multiply(expert.Up, offset, gate + hidden, n);
        if (Cpu.Quantize && (expert.Gate.Packed || expert.Up.Packed))
            gpu.Round(offset, elements);
        if (expert.Gate.Packed)
            gpu.Multiply(expert.Gate, offset, gate, n);
        if (expert.Up.Packed)
            gpu.Multiply(expert.Up, offset, gate + hidden, n);
        gpu.Activate(gate, gate + hidden, hidden, Cpu.Quantize && expert.Down.Packed);
        gpu.Multiply(expert.Down, gate, work + offset, n);
        gpu.Download(work + offset, elements);
    }

    private void DenseCuda(Expert expert, ReadOnlySpan<Lane> tokens)
    {
        var gpu = Cuda!;
        using var scope = gpu.Enter();
        for (var i = 0; i < tokens.Length; i++)
            tokens[i].Normalized.CopyTo(gpu.Host(i * width, width));
        var work = tokens.Length * width;
        try
        {
            EnqueueFeedForward(gpu, expert, 0, work, tokens.Length);
        }
        finally
        {
            gpu.Finish();
        }
        for (var i = 0; i < tokens.Length; i++)
            gpu.Host(work + i * width, width).CopyTo(tokens[i].Projected);
    }

    private sealed partial class State
    {
        private int expertResult;
        private MixedReduction? mixed;

        private sealed class MixedReduction(TransformerModel model, CudaBackend gpu)
        {
            // Zero denotes a CPU contribution. Positive indices are one-based
            // locations in the pinned download, after any reduced prefixes.
            private readonly int[] slots = new int[checked(model.Cpu.BatchSize * model.expertsUsed)];
            private readonly int[] prefixes = new int[model.Cpu.BatchSize];
            private readonly int[] histogram = new int[model.expertsUsed + 1];
            private readonly Lane[] batch = new Lane[model.Cpu.BatchSize];
            private int length, start, next;
            private Action<int>? reduce;
            public RankPrefix Prefix { get; private set; }

            public void Begin(Layer layer, ReadOnlySpan<Lane> tokens, ExpertGroups groups, int meta)
            {
                Array.Clear(slots, 0, tokens.Length * model.expertsUsed);
                next = 0;
                Prefix = default;
                if (tokens.Length == 1 || model.expertsUsed < 2)
                    return;

                Array.Clear(histogram);
                for (var t = 0; t < tokens.Length; t++)
                {
                    var leading = 0;
                    foreach (var choice in tokens[t].Choices)
                    {
                        if (!groups.OnDevice(layer.Experts[choice.Id], choice.Id))
                            break;
                        leading++;
                    }
                    prefixes[t] = leading;
                    histogram[leading]++;
                }
                Prefix = RankPrefix.Choose(histogram, model.width);
                if (Prefix.Tokens == 0)
                    return;

                var weights = gpu.Host(meta, Prefix.Inputs);
                int index = 0;
                for (var t = 0; t < tokens.Length; t++)
                {
                    if (prefixes[t] < Prefix.Ranks)
                    {
                        prefixes[t] = -1;
                        continue;
                    }
                    prefixes[t] = index++;
                    for (var rank = 0; rank < Prefix.Ranks; rank++)
                        weights[prefixes[t] * Prefix.Ranks + rank] = tokens[t].Choices[rank].Weight;
                }
            }

            // Tile outputs for prefixes form a dense tail in rank order.
            // The remaining ranks occupy the front in arbitrary tile order.
            public int Assign(int t, int rank, int selected)
            {
                if (rank < Prefix.Ranks && prefixes[t] >= 0)
                    return selected - Prefix.Inputs + prefixes[t] * Prefix.Ranks + rank;
                var slot = next++;
                slots[t * model.expertsUsed + rank] = Prefix.Tokens + slot + 1;
                return slot;
            }

            // The caller has fenced the download and owns the device lock
            // until the whole CPU team returns. No worker makes a driver call.
            public void Run(ReadOnlySpan<Lane> tokens, int result)
            {
                start = result;
                var workers = model.workers;
                if (workers.Count == 1 || tokens.Length < workers.Count ||
                    (long)tokens.Length * model.expertsUsed * model.width < 8192L * workers.Count)
                {
                    for (var t = 0; t < tokens.Length; t++)
                        Reduce(tokens[t], t);
                    return;
                }
                length = tokens.Length;
                tokens.CopyTo(batch);
                try { workers.Run(reduce ??= Partition); }
                finally { Array.Clear(batch, 0, length); }
            }

            private void Partition(int worker)
            {
                for (var t = worker; t < length; t += model.workers.Count)
                    Reduce(batch[t], t);
            }

            private void Reduce(Lane lane, int t)
            {
                var width = model.width;
                var first = 0;
                if (Prefix.Tokens > 0 && prefixes[t] >= 0)
                {
                    gpu.Host(start + prefixes[t] * width, width).CopyTo(lane.Projected);
                    first = Prefix.Ranks;
                }
                else
                    Array.Clear(lane.Projected);
                for (var rank = first; rank < lane.Choices.Length; rank++)
                {
                    var slot = slots[t * model.expertsUsed + rank];
                    var values = slot == 0
                        ? lane.ExpertOutputs.AsSpan(rank * width, width)
                        : gpu.Host(start + (slot - 1) * width, width);
                    Accumulate(lane.Projected, values, lane.Choices[rank].Weight);
                }
            }
        }

        private int EnqueueExperts(CudaBackend gpu, Layer layer, ReadOnlySpan<Lane> tokens,
            ExpertGroups groups, CancellationToken cancellation)
        {
            var width = owner.width;
            var ranks = owner.expertsUsed;
            int selected = 0, tiles = 0;
            foreach (var id in groups.Active)
                if (groups.OnDevice(layer.Experts[id], id))
                {
                    var count = groups.For(id).Length;
                    selected += count;
                    tiles += (count + 3) / 4;
                }
            gpu.Routed(selected, tokens.Length * ranks);
            if (selected == 0)
                return 0;
            if (tiles > 65535)
                throw new NotSupportedException("Too many CUDA tiles. Use a smaller --batch-size.");
            var full = selected == tokens.Length * ranks;
            var offset = tiles * CudaBackend.TileFloats;
            if (!full)
                (mixed ??= new MixedReduction(owner, gpu)).Begin(layer, tokens, groups, offset);
            var prefix = full ? default : mixed!.Prefix;
            int tile = 0;
            Span<int> indices = stackalloc int[4];
            Span<int> slots = stackalloc int[4];
            foreach (var id in groups.Active)
            {
                var group = groups.For(id);
                var e = layer.Experts[id];
                if (!groups.OnDevice(e, id))
                    continue;
                cancellation.ThrowIfCancellationRequested();
                for (var j = 0; j < group.Length; j += 4)
                {
                    var n = Math.Min(4, group.Length - j);
                    for (var k = 0; k < n; k++)
                    {
                        var (t, rank) = group[j + k];
                        indices[k] = t;
                        slots[k] = full ? t * ranks + rank : mixed!.Assign(t, rank, selected);
                    }
                    gpu.SetTile(tile++, e.Gate, e.Up, e.Down, indices[..n], slots[..n], groups.Prefill?.Slots[id] ?? default);
                }
            }

            offset += prefix.Inputs;
            if (full)
            {
                var weights = gpu.Host(offset, selected);
                for (var t = 0; t < tokens.Length; t++)
                    for (var r = 0; r < ranks; r++)
                        weights[t * ranks + r] = tokens[t].Choices[r].Weight;
                offset += selected;
            }
            for (var t = 0; t < tokens.Length; t++)
                tokens[t].Normalized.CopyTo(gpu.Host(offset + t * width, width));

            // Expert slices in a layer share the parent tensor's encoding.
            var format = layer.Experts[0];
            var q = owner.Cpu.Quantize;
            expertResult = gpu.RunTiles(tiles, tokens.Length, ranks, selected, width, owner.hiddenWidth,
                q && format.Gate.Packed, q && format.Up.Packed, q && format.Down.Packed, prefix: prefix);
            return selected;
        }

        private void CollectExperts(CudaBackend gpu, ReadOnlySpan<Lane> tokens, bool full)
        {
            if (!full)
            {
                mixed!.Run(tokens, expertResult);
                return;
            }
            var offset = expertResult;
            foreach (var token in tokens)
            {
                gpu.Host(offset, owner.width).CopyTo(token.Projected);
                offset += owner.width;
            }
        }
    }
}

internal sealed partial class CpuMatVec
{
    private void ProjectCuda(CudaBackend device)
    {
        using var scope = device.Enter();
        var n = batch == null ? 1 : batchCount;
        var width = input.Length;
        for (var t = 0; t < n; t++)
            (batch?[t] ?? this).input.CopyTo(device.Host(t * width, width));
        var start = device.Profiling ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
        try
        {
            device.Project(group.AsSpan(0, count), quantized, width, n);
        }
        finally
        {
            device.FinishProjection(start, count == 3);
        }
        var result = checked(n * width);
        for (var i = 0; i < count; i++)
        {
            var rows = group[i].Matrix.Rows;
            for (var t = 0; t < n; t++)
            {
                device.Host(result, rows).CopyTo((batch?[t] ?? this).group[i].Output.Span);
                result += rows;
            }
        }
    }
}
