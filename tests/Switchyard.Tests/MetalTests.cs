using System.Buffers.Binary;

namespace Switchyard.Tests;

public class MetalTests
{
    public sealed class MetalFactAttribute : FactAttribute
    {
        public MetalFactAttribute(bool qwen = false)
        {
            if (!File.Exists(Path.Combine(AppContext.BaseDirectory, "libswitchyard_metal.dylib")))
                Skip = "Build the optional bridge with -p:EnableMetal=true on Apple silicon.";
            else if (qwen && !File.Exists(QwenTests.ModelPath))
                Skip = "Download the Qwen3-0.6B benchmark fixture from the README.";
        }
    }

    [Fact]
    public void MetalRequiresExplicitBenchmarkAndPackedVocabulary()
    {
        Assert.False(Options.Parse(["bench"]).MetalOutput);
        Assert.True(Options.Parse(["bench", "--metal-output"]).MetalOutput);
        foreach (var command in new[] { "serve", "run", "plan" })
            Assert.Throws<ArgumentException>(() => Options.Parse([command, "model", "--metal-output"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--metal-output", "--weights", "f32"]));
        var matrix = new WeightMatrix(32, 2, new float[64]);
        Assert.Throws<NotSupportedException>(() => matrix.CreateMetalOutput(false));
    }

    [MetalFact]
    public void PackedRowsMatchCpuIncludingPartialGroupsAndRepeatedCalls()
    {
        // Cover incomplete SIMD groups, several blocks per lane, and an
        // incomplete final threadgroup. Exercise both packed layouts.
        foreach (var (width, rows) in new[] { (96, 7), (1056, 16) })
        {
            foreach (var quantized in new[] { false, true })
            {
                var options = new CpuOptions(threads: 1, quantize: quantized);
                using var workers = new CpuWorkers(1);
                var cpu = new CpuMatVec(options, width, workers);
                var bytes = new byte[rows * (width / WeightMatrix.Block) * WeightMatrix.BlockBytes];
                var random = new Random(42);
                random.NextBytes(bytes);
                for (var i = 0; i < bytes.Length; i += WeightMatrix.BlockBytes)
                    BinaryPrimitives.WriteHalfLittleEndian(bytes.AsSpan(i), (Half)((random.NextSingle() - 0.5f) / 128));
                var matrix = new WeightMatrix(width, rows, bytes, options.InterleaveRows);
                using var gpu = matrix.CreateMetalOutput(quantized);
                var input = new float[width];
                var expected = new float[rows];
                var actual = new float[rows];
                for (var pass = 0; pass < 3; pass++)
                {
                    for (var i = 0; i < width; i++)
                        input[i] = pass == 2 ? 0 : random.NextSingle() - 0.5f;
                    cpu.Multiply(input, matrix, expected);
                    cpu.Multiply(input, gpu, actual);
                    for (var row = 0; row < rows; row++)
                        Assert.InRange(MathF.Abs(expected[row] - actual[row]), 0, 0.0001f);
                }
                Assert.Throws<ArgumentException>(() => cpu.Multiply(new float[31], gpu, actual));
                Assert.Throws<ArgumentException>(() => cpu.Multiply(input, gpu, new float[rows - 1]));
                gpu.Dispose();
                Assert.Throws<ObjectDisposedException>(() => cpu.Multiply(input, gpu, actual));
            }
        }
    }
}
