namespace Switchyard;

internal sealed partial class DenseModel
{
    public CudaBackend? Cuda { get; }

    private CudaBackend LoadCuda(CudaOptions options)
    {
        // Space for one projection group, or every routed input and output
        // in a batch plus a reusable pair of intermediate expert vectors.
        var elements = checked(Math.Max(Tokenizer.Count + width,
            Cpu.BatchSize * Math.Max(Math.Max(width + queryWidth + 2 * kvWidth, queryWidth + width),
                2 * width * Math.Max(1, expertsUsed) + 2 * hiddenWidth)));
        var device = new CudaBackend(options, elements);
        try
        {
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
            // Round-robin across layers before taking another expert per layer.
            for (var id = 0; id < expertCount; id++)
                foreach (var layer in layers)
                {
                    var e = layer.Experts[id];
                    device.Reserve(true, e.Gate, e.Up, e.Down);
                }
            device.Upload();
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
        gpu.Copy(offset, elements, true);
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
        gpu.Copy(work + offset, elements, false);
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
        // The stream owns a scratch interval for every active expert output.
        // The CPU can process nonresident experts until the final reduction.
        private void EnqueueExperts(CudaBackend gpu, Layer layer, ReadOnlySpan<Lane> tokens,
            ExpertGroups groups, CancellationToken cancellation)
        {
            var work = tokens.Length * owner.expertsUsed * owner.width;
            var offset = 0;
            for (var id = 0; id < layer.Experts.Length; id++)
            {
                var group = groups.For(id);
                var expert = layer.Experts[id];
                if (group.IsEmpty || expert.Gate.Device == null)
                    continue;
                cancellation.ThrowIfCancellationRequested();
                var n = group.Length;
                var elements = n * owner.width;
                for (var i = 0; i < n; i++)
                {
                    var lane = tokens[group[i].Token];
                    lane.Normalized.CopyTo(gpu.Host(offset + i * owner.width, owner.width));
                }
                owner.EnqueueFeedForward(gpu, expert, offset, work, n);
                offset += elements;
            }
            gpu.Routed(offset / owner.width, tokens.Length * owner.expertsUsed);
        }

        private void CollectExperts(CudaBackend gpu, Layer layer, ReadOnlySpan<Lane> tokens, ExpertGroups groups)
        {
            var offset = tokens.Length * owner.expertsUsed * owner.width;
            for (var id = 0; id < layer.Experts.Length; id++)
            {
                if (layer.Experts[id].Gate.Device == null)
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
        var elements = checked(n * width);
        for (var t = 0; t < n; t++)
            (batch?[t] ?? this).input.CopyTo(device.Host(t * width, width));
        try
        {
            device.Copy(0, elements, true);
            var offset = elements;
            // Float siblings need the unrounded input before a packed sibling
            // can quantize it in-place. Keep fixed output offsets in both passes.
            for (var pass = 0; pass < (quantized ? 2 : 1); pass++)
            {
                if (pass == 1)
                    device.Round(0, elements);
                offset = elements;
                for (var i = 0; i < count; i++)
                {
                    var matrix = group[i].Matrix;
                    if ((quantized && matrix.Packed) == (pass == 1))
                        device.Multiply(matrix, 0, offset, n);
                    offset += n * matrix.Rows;
                }
            }
            device.Copy(elements, offset - elements, false);
        }
        finally
        {
            device.Finish();
        }
        var result = elements;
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
