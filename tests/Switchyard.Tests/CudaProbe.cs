using System.Buffers.Binary;

namespace Switchyard.Tests;

// Also compilable into a standalone Windows/Linux test executable.
internal static class CudaProbe
{
    public static float CheckProjections()
    {
        const int width = 512, rows = 13, count = 7;
        var random = new Random(321);
        var inputs = Enumerable.Range(0, count).Select(_ => Enumerable.Range(0, width)
            .Select(_ => random.NextSingle() - 0.5f).ToArray()).ToArray();
        var max = 0f;
        using var workers = new CpuWorkers(1);
        foreach (var type in new uint[] { 0, 1, 2, 3, 8, 10, 11, 12, 13, 14, 20, 23, 30, 40 })
        {
            var cpu = Matrix(type);
            var gpu = Matrix(type);
            using var backend = new CudaBackend(new(), count * (width + rows));
            backend.Reserve(false, gpu);
            backend.Upload();
            foreach (var q in new[] { false, true })
            {
                var options = new CpuOptions(threads: 1, quantize: q);
                var lanes = inputs.Select(_ => new CpuMatVec(options, width, workers)).ToArray();
                var outputs = inputs.Select(_ => new float[rows]).ToArray();
                for (var i = 0; i < count; i++)
                    lanes[i].Prepare(inputs[i], new CpuMatVec.Projection(gpu, outputs[i]));
                CpuMatVec.ProjectBatch(lanes, count);
                var single = new float[rows];
                lanes[0].Multiply(inputs[0], gpu, single);
                if (type is 1 or 2 or 3 or 10 or 12 or 14 or 20 or 23 or 30 or 40 && !single.AsSpan().SequenceEqual(outputs[0]))
                    throw new InvalidDataException($"CUDA type {type}, Q8={q} changed between batch and decode.");
                var expected = new float[rows];
                for (var i = 0; i < count; i++)
                {
                    lanes[i].Multiply(inputs[i], cpu, expected);
                    for (var j = 0; j < rows; j++)
                    {
                        var error = Math.Abs(outputs[i][j] - expected[j]);
                        if (i == 0)
                            error = Math.Max(error, Math.Abs(single[j] - expected[j]));
                        if (!float.IsFinite(error) || error > 0.0001f * Math.Max(1f, Math.Abs(expected[j])))
                            throw new InvalidDataException($"CUDA type {type}, Q8={q} diverged at {i}/{j} by {error}.");
                        max = Math.Max(max, error);
                    }
                }
            }
        }
        return max;
    }

    internal static WeightMatrix Matrix(uint type, int width = 512, int rows = 13, int seed = 88)
    {
        var rng = new Random(seed);
        if (type == 0)
            return new WeightMatrix(width, rows, Enumerable.Range(0, rows * width)
                .Select(_ => rng.NextSingle() - 0.5f).ToArray());
        var (elements, bytes) = WeightMatrix.BlockFormat(type);
        var packed = new byte[width / elements * rows * bytes];
        rng.NextBytes(packed);
        for (var p = 0; p < packed.Length; p += bytes)
        {
            var scale = (Half)((rng.NextSingle() - 0.5f) * 0.001f);
            if (type == 30)
            {
                BinaryPrimitives.WriteUInt16LittleEndian(packed.AsSpan(p), (ushort)(BitConverter.SingleToUInt32Bits((float)scale) >> 16));
                continue;
            }
            if (type == 40)
            {
                for (var group = 0; group < 4; group++)
                    packed[p + group] = (byte)rng.Next(32);
                continue;
            }
            var offset = type switch { 1 or 2 or 3 or 20 or 23 => 0, 10 => 80, _ => KQuant.ScaleOffset(type) };
            BinaryPrimitives.WriteHalfLittleEndian(packed.AsSpan(p + offset), scale);
            if (type == 10)
                BinaryPrimitives.WriteHalfLittleEndian(packed.AsSpan(p + 82), (Half)0.001f);
            if (type is 3 or 12 or 13)
                BinaryPrimitives.WriteHalfLittleEndian(packed.AsSpan(p + 2), (Half)0.005f);
        }
        return new WeightMatrix(width, rows, packed, type, false);
    }

    public static void CheckHybrid(string path)
    {
        MoeFixture.Write(path);
        using var file = new Gguf(path);
        using var cpu = new TransformerModel(file);
        const int budget = 18 * 1024;
        using var hybrid = new TransformerModel(file, cuda: new CudaOptions(WeightLimit: budget));
        if (hybrid.Cuda!.Stats is not { Experts: 1, WeightBytes: <= budget })
            throw new InvalidDataException("Expected one resident expert within the configured budget.");
        var a = cpu.CreateSession("ABCABC", 5);
        var b = hybrid.CreateSession("ABCABC", 5);
        a.Prefill(default);
        b.Prefill(default);
        while (a.FinishReason == null)
        {
            if (a.Decode(default) != b.Decode(default))
                throw new InvalidDataException("Hybrid decode disagrees with CPU.");
            for (var j = 0; j < a.LastLogits.Length; j++)
                if (!(Math.Abs(a.LastLogits[j] - b.LastLogits[j]) <= 0.0001f))
                    throw new InvalidDataException("Hybrid expert logits disagree with CPU.");
        }
        if (hybrid.Cuda.Stats is not { Launches: > 0, UploadedBytes: > 0, DownloadedBytes: > 0, DeviceAssignments: > 0, HostAssignments: > 0 })
            throw new InvalidDataException("Expected GPU work and transfers.");
    }
}
