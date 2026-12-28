namespace Switchyard;

internal sealed partial class TransformerModel
{
    public CudaBackend? Cuda { get; }

    private CudaBackend LoadCuda(CudaOptions options, ModelConfig config, LayerPlan plan)
    {
        // Sparse batches use one tile per four assignments to the same
        // expert, at worst one per assignment. Allow distinct float and
        // rounded inputs and an output slot for every routed contribution.
        var elements = checked(Math.Max(Tokenizer.Count + width,
            Cpu.BatchSize * Math.Max(Math.Max(width + queryWidth + 2 * kvWidth, queryWidth + width),
                expertCount == 0 ? 2 * (width + hiddenWidth) :
                2 * width + expertsUsed * (CudaBackend.TileFloats + 1 + width + hiddenWidth))));
        var kvBytes = CudaBackend.KvReservation(options, config, plan, Cpu);
        if (kvBytes != 0)
            elements = Math.Max(elements, checked(2 * headWidth +
                Cpu.BatchSize * (headWidth + 2 * width + 2 * queryWidth + 2 * kvWidth)));
        var device = new CudaBackend(options, elements);
        try
        {
            if (kvBytes != 0)
                device.ReserveKv(options.KvTokens, layers.Length, kvBytes);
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
                foreach (var (index, id) in CudaPlacementPlanner.Order(options, ids, expertCount, costs))
                {
                    var e = layers[index].Experts[id];
                    device.Reserve(true, e.Gate, e.Up, e.Down);
                }
                if (options.Placement == CudaPlacement.Adaptive)
                    adaptive = new AdaptivePlacement(options, ids, expertCount, costs);
                if (options.Placement is CudaPlacement.Rolling or CudaPlacement.Prefetch or CudaPlacement.Cost)
                {
                    rollingCosts = costs;
                    rollingBenefit = options.SavingsUs?.Select((us, i) => us / costs[i]).ToArray();
                }
            }
            options.ExpectedResidency?.RequireMatch(device.Residency);
            device.Upload();
            if (kvBytes != 0 && !layers.Any(CanOffload))
                throw new ArgumentException("CUDA KV needs a complete resident attention layer. Increase the GPU budget.");
            return device;
        }
        catch
        {
            device.Dispose();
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

        private int EnqueueExperts(CudaBackend gpu, Layer layer, ReadOnlySpan<Lane> tokens,
            ExpertGroups groups, CancellationToken cancellation)
        {
            var width = owner.width;
            var ranks = owner.expertsUsed;
            int selected = 0, tiles = 0;
            foreach (var id in groups.Active)
                if (layer.Experts[id].Resident)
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
            int tile = 0, slot = 0;
            Span<int> indices = stackalloc int[4];
            Span<int> slots = stackalloc int[4];
            foreach (var id in groups.Active)
            {
                var group = groups.For(id);
                var e = layer.Experts[id];
                if (!e.Resident)
                    continue;
                cancellation.ThrowIfCancellationRequested();
                for (var j = 0; j < group.Length; j += 4)
                {
                    var n = Math.Min(4, group.Length - j);
                    for (var k = 0; k < n; k++)
                    {
                        var (t, rank) = group[j + k];
                        indices[k] = t;
                        slots[k] = full ? t * ranks + rank : slot++;
                    }
                    gpu.SetTile(tile++, e.Gate, e.Up, e.Down, indices[..n], slots[..n]);
                }
            }

            var offset = tiles * CudaBackend.TileFloats;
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
                q && format.Gate.Packed, q && format.Up.Packed, q && format.Down.Packed);
            return selected;
        }

        private void CollectExperts(CudaBackend gpu, Layer layer, ReadOnlySpan<Lane> tokens, ExpertGroups groups, bool full)
        {
            var offset = expertResult;
            if (full)
            {
                foreach (var token in tokens)
                {
                    gpu.Host(offset, owner.width).CopyTo(token.Projected);
                    offset += owner.width;
                }
                return;
            }

            foreach (var id in groups.Active)
            {
                if (!layer.Experts[id].Resident)
                    continue;
                foreach (var (token, rank) in groups.For(id))
                {
                    gpu.Host(offset, owner.width).CopyTo(tokens[token].ExpertOutputs.AsSpan(rank * owner.width));
                    offset += owner.width;
                }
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
