namespace Switchyard;

// Metadata-only simulation of the allocator at an explicit weight cap.
// Actual device availability and workspace reservation can lower that cap.
internal sealed record CudaPlacementPreview(long SharedBytes, long ExpertBytes, (int LayerIndex, int ExpertId)[] Resident)
{
    public static CudaPlacementPreview Create(Gguf file, DenseConfig config, LayerPlan plan, CpuOptions cpu,
        CudaOptions options)
    {
        var cap = options.WeightLimit ?? throw new ArgumentException("Set --cuda-mib to simulate CUDA residency.");
        cap -= CudaBackend.KvReservation(options, config, plan, cpu);
        long used = 0;
        bool Reserve(long size)
        {
            if (size > cap - used)
                return false;
            used += size;
            return true;
        }

        static long Align(long size) => checked(size + 255) & ~255L;
        long Matrix(string name, int width, int height) => Align(file.StorageBytes(name, cpu.Packed, width, height));
        long Expert(Gguf source, string name, int width, int height) =>
            Align(source.StorageBytes(name, cpu.Packed, width, height, config.ExpertCount) / config.ExpertCount);

        var hasAttention = false;
        var expertBytes = new long[plan.Layers.Length];
        checked
        {
            var output = file.HasTensor("output.weight") ? "output.weight" : "token_embd.weight";
            Reserve(Matrix(output, config.Width, file.Get<string[]>("tokenizer.ggml.tokens").Length));
            for (var i = 0; i < plan.Layers.Length; i++)
            {
                var prefix = $"blk.{plan.Layers[i]}.";
                var qkv = Reserve(Matrix(prefix + "attn_q.weight", config.Width, config.QueryWidth) +
                    Matrix(prefix + "attn_k.weight", config.Width, config.KvWidth) +
                    Matrix(prefix + "attn_v.weight", config.Width, config.KvWidth));
                var projection = Reserve(Matrix(prefix + "attn_output.weight", config.QueryWidth, config.Width));
                if (options.KvTokens > 0 && qkv && projection)
                {
                    bool Packed(string name) => cpu.Packed && file.TensorType(prefix + name + ".weight") != 0;
                    hasAttention |= !cpu.Quantize || Packed("attn_q") == Packed("attn_k") && Packed("attn_q") == Packed("attn_v");
                }
                if (config.ExpertCount == 0)
                {
                    Reserve(Matrix(prefix + "ffn_gate.weight", config.Width, config.Hidden) +
                        Matrix(prefix + "ffn_up.weight", config.Width, config.Hidden));
                    Reserve(Matrix(prefix + "ffn_down.weight", config.Hidden, config.Width));
                }
                else
                {
                    var source = file.ExpertSource(plan.Layers[i]);
                    expertBytes[i] = Expert(source, prefix + "ffn_gate_exps.weight", config.Width, config.Hidden) +
                        Expert(source, prefix + "ffn_up_exps.weight", config.Width, config.Hidden) +
                        Expert(source, prefix + "ffn_down_exps.weight", config.Hidden, config.Width);
                }
            }
        }

        if (options.KvTokens > 0 && !hasAttention)
            throw new ArgumentException("CUDA KV needs a complete resident attention layer. Increase the GPU budget.");
        var shared = used;
        var order = CudaPlacementPlanner.Order(options, plan.Layers, config.ExpertCount, expertBytes);
        var resident = new List<(int LayerIndex, int ExpertId)>();
        foreach (var pair in order)
            if (Reserve(expertBytes[pair.LayerIndex]))
                resident.Add(pair);
        return new CudaPlacementPreview(shared, used - shared, resident.ToArray());
    }

    public long Covered(RoutingTrace trace) => Resident.Sum(pair => trace.Counts[pair.LayerIndex][pair.ExpertId]);

    public void Print(DenseConfig config, LayerPlan plan, RoutingTrace? calibration, RoutingTrace? evaluation)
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
