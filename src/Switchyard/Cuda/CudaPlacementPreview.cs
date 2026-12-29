namespace Switchyard;

// Metadata-only simulation of the allocator at an explicit weight cap.
// Actual device availability and workspace reservation can lower that cap.
internal sealed record CudaPlacementPreview(long SharedBytes, long ExpertBytes, (int LayerIndex, int ExpertId)[] Resident)
{
    public static CudaPlacementPreview Create(Gguf file, ModelConfig config, LayerPlan plan, CpuOptions cpu,
        CudaOptions options)
    {
        DeviceRouter.Validate(options, config);
        var cap = options.WeightLimit ?? throw new ArgumentException("Set --cuda-mib to simulate CUDA residency.");
        var kv = CudaBackend.KvReservation(options, config, plan, cpu);
        var moe = MoeShape.Create(options, config, cpu);
        cap -= kv + CudaBackend.PrefillReservation(options, config, cpu, kv);
        if (moe != null)
            cap -= moe.ExtraBytes(config.Output.Bytes(file, cpu.Packed), cap);
        long used = 0;
        bool Reserve(long size)
        {
            if (size > cap - used)
                return false;
            used += size;
            return true;
        }

        static long Align(long size) => checked(size + 255) & ~255L;
        long Matrix(MatrixSpec spec) => Align(spec.Bytes(file, cpu.Packed));

        var hasAttention = false;
        var expertBytes = new long[plan.Layers.Length];
        checked
        {
            Reserve(Matrix(config.Output));
            for (var i = 0; i < plan.Layers.Length; i++)
            {
                var id = plan.Layers[i];
                var layer = config.Layer(id);
                var qkv = Reserve(Matrix(layer.Query) + Matrix(layer.Key) + Matrix(layer.Value));
                var projection = Reserve(Matrix(layer.Output));
                if (moe != null && (!qkv || !projection))
                    throw new ArgumentException("CUDA MoE prefill needs all attention projections resident. Increase the GPU budget.");
                if (options.KvTokens > 0 && qkv && projection)
                {
                    var packed = layer.Query.IsPacked(file, cpu);
                    hasAttention |= !cpu.Quantize || packed == layer.Key.IsPacked(file, cpu) &&
                        packed == layer.Value.IsPacked(file, cpu);
                }
                var ff = layer.FeedForward;
                if (layer.Router == null)
                {
                    Reserve(Matrix(ff.Gate) + Matrix(ff.Up));
                    Reserve(Matrix(ff.Down));
                }
                else
                {
                    var source = file.ExpertSource(id);
                    long Expert(MatrixSpec spec) => Align(spec.Bytes(source, cpu.Packed) / spec.Experts);
                    expertBytes[i] = Expert(ff.Gate) + Expert(ff.Up) + Expert(ff.Down);
                }
            }
        }

        if (options.KvTokens > 0 && !hasAttention)
            throw new ArgumentException("CUDA KV needs a complete resident attention layer. Increase the GPU budget.");
        if (options.PrefillBytes > 0 && (plan.Repeat != null || expertBytes.Min() > options.PrefillBytes))
            throw new ArgumentException("CUDA prefill needs a non-looping plan and room for at least one complete expert.");
        if (options.KvExperts && expertBytes.Min() > kv / expertBytes.Length)
            throw new ArgumentException("CUDA KV must fit at least one expert within a layer.");
        var shared = used;
        var order = CudaPlacementPlanner.Order(options, plan.Layers, config.ExpertCount, expertBytes);
        var resident = new List<(int LayerIndex, int ExpertId)>();
        var counts = new int[plan.Layers.Length];
        var routerSize = DeviceRouter.Bytes(config);
        var routed = 0;
        foreach (var pair in order)
        {
            if (!Reserve(expertBytes[pair.LayerIndex]))
                continue;
            resident.Add(pair);
            if (options.DeviceRouting && ++counts[pair.LayerIndex] == config.ExpertCount && Reserve(routerSize))
            {
                shared += routerSize;
                routed++;
            }
        }
        if (options.DeviceRouting && routed == 0)
            throw new ArgumentException(DeviceRouter.NoLayer);
        return new CudaPlacementPreview(shared, used - shared, resident.ToArray());
    }

    public long Covered(RoutingTrace trace) => Resident.Sum(pair => trace.Counts[pair.LayerIndex][pair.ExpertId]);

    public void Print(ModelConfig config, LayerPlan plan, RoutingTrace? calibration, RoutingTrace? evaluation)
    {
        Console.WriteLine($"At cap        {SharedBytes / 1048576.0:F2} MiB shared · {ExpertBytes / 1048576.0:F2} MiB experts · before available-memory limits");
        if (SharedBytes + ExpertBytes == 0)
            Console.WriteLine("              No complete projection group fits this budget.");
        if (config.ExpertCount == 0)
            return;

        var perLayer = new int[plan.Layers.Length];
        foreach (var pair in Resident)
            perLayer[pair.LayerIndex]++;
        Console.WriteLine($"Resident      {Resident.Length}/{(long)config.ExpertCount * plan.Layers.Length} experts · per layer [{string.Join(", ", perLayer)}]");
        if (calibration != null)
            PrintCoverage("Calibration", calibration);
        if (evaluation != null)
            PrintCoverage("Held out", evaluation);
    }

    private void PrintCoverage(string label, RoutingTrace trace)
    {
        var hits = Covered(trace);
        var total = trace.Selections;
        Console.WriteLine(FormattableString.Invariant(
            $"{label,-14}{hits}/{total} projected GPU assignments · {100.0 * hits / total:F2}%"));
    }
}
