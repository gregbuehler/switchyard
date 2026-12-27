using System.Buffers.Binary;

namespace Switchyard.Tests;

public class CpuTests
{
    [Fact]
    public void LocalCpuOptionsAndDispatch()
    {
        var defaults = Options.Parse(["bench"]).Cpu;
        Assert.Equal(CpuOptions.Native, defaults.Kernel);
        Assert.True(defaults.Packed);
        Assert.False(defaults.Quantize);
        Assert.InRange(defaults.Threads, 1, Environment.ProcessorCount);
        foreach (var command in new[] { "bench", "plan", "run", "serve" })
        {
            var cpu = Options.Parse([command, "model", "--threads", "1", "--kernel", "scalar",
                "--weights", "packed", "--activations", "q8"]).Cpu;
            Assert.Equal(new CpuOptions(CpuKernel.Scalar, 1, quantize: true), cpu);
        }
        var unavailable = defaults.Kernel == CpuKernel.Neon ? CpuKernel.Avx2 : CpuKernel.Neon;
        Assert.Throws<NotSupportedException>(() => new CpuOptions(unavailable));
    }

    [Fact]
    public void RejectIncompatibleOrInvalidCpuOptions()
    {
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--weights", "f32", "--activations", "q8"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--threads", "0"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["run", "--threads", "1", "--remote", "host"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["inspect", "model", "--weights", "packed"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["serve", "model", "--kernel", "unsupported"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--activations", "q4"]));
        Assert.Throws<ArgumentException>(() => Options.Parse(["bench", "--weights", "q4"]));
        Assert.Throws<ArgumentException>(() => TestModel.Load(cpu: new CpuOptions(quantize: true)));
    }

    [Theory]
    [InlineData(3)]
    [InlineData(16)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(67)]
    [InlineData(513)]
    public void FloatKernelHandlesTailsAndMixedPrecision(int width)
    {
        const int rows = 517;
        var values = Enumerable.Range(0, width * rows).Select(i => (i % 23 - 11) * 0.025f).ToArray();
        var input = Enumerable.Range(0, width).Select(i => (i % 9 - 4) * 0.3f).ToArray();
        var matrix = new WeightMatrix(width, rows, values);
        var actual = Product(matrix, input, new CpuOptions(quantize: true));
        var reference = Product(matrix, input, new CpuOptions(CpuKernel.Scalar, 1));
        for (var i = 0; i < rows; i++)
            Close(reference[i], actual[i]);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PackedRowsMatchIndependentReference(bool quantize)
    {
        // Odd row count spans several worker partitions. Include negative scales,
        // signed extremes, a zero activation block and ties at half steps.
        const int rows = 1031, width = 288;
        var random = new Random(127);
        var blocks = new byte[rows * (width / 32) * 34];
        var input = new float[width];
        for (var j = 32; j < width; j++)
            input[j] = (j % 32) switch
            {
                0 => 127,
                1 => -127,
                2 => 2.5f,
                3 => -3.5f,
                _ => random.Next(-100, 101) + 0.25f
            } * (j / 32);
        var expected = new float[rows];
        for (int r = 0, p = 0; r < rows; r++)
        {
            double sum = 0;
            for (var j = 0; j < width; j += 32, p += 34)
            {
                var scale = (Half)((r % 7 - 3) / 128f);
                BinaryPrimitives.WriteHalfLittleEndian(blocks.AsSpan(p), scale);
                for (var i = 0; i < 32; i++)
                {
                    int w = i switch { 0 => -128, 1 => 127, _ => random.Next(-128, 128) };
                    blocks[p + i + 2] = unchecked((byte)w);
                    var x = input[j + i];
                    if (quantize && j > 0)
                        x = MathF.Round(x / (j / 32)) * (j / 32);
                    sum += (double)w * (float)scale * x;
                }
            }
            expected[r] = (float)sum;
        }

        var matrix = new WeightMatrix(width, rows, blocks);
        var single = Product(matrix, input, new CpuOptions(threads: 1, quantize: quantize));
        var parallel = Product(matrix, input, new CpuOptions(quantize: quantize));
        var scalar = Product(matrix, input, new CpuOptions(CpuKernel.Scalar, 1, quantize: quantize));
        Assert.Equal(single, parallel);
        for (var r = 0; r < rows; r++)
        {
            Close(expected[r], single[r]);
            Close(expected[r], scalar[r]);
        }
    }

    [Fact]
    public void ReusingScratchResetsZeroBlocks()
    {
        using var team = new CpuWorkers(1);
        var cpu = new CpuMatVec(new CpuOptions(threads: 1, quantize: true), 64, team);
        byte[] blocks = Enumerable.Repeat((byte)1, 68).ToArray();
        BinaryPrimitives.WriteHalfLittleEndian(blocks, (Half)1);
        BinaryPrimitives.WriteHalfLittleEndian(blocks.AsSpan(34), (Half)1);
        var matrix = new WeightMatrix(64, 1, blocks);
        var result = new float[1];
        cpu.Multiply(Enumerable.Repeat(2f, 64).ToArray(), matrix, result);
        Close(128, result[0]);
        cpu.Multiply(new float[64], matrix, result);
        Assert.Equal(0, result[0]);
        Assert.Throws<InvalidDataException>(() => cpu.Multiply(Enumerable.Repeat(float.NaN, 64).ToArray(), matrix, result));
    }

    [Fact]
    public void InterleavedBlocksPreserveEmbeddingLookup()
    {
        const int width = 96, rows = 24;
        var data = Blocks(width, rows);
        var original = new WeightMatrix(width, rows, data);
        var tiled = new WeightMatrix(width, rows, data.ToArray(), interleave: true);
        Assert.Equal(8, tiled.RowGroup);
        var expected = new float[width];
        var actual = new float[width];
        for (var row = 0; row < rows; row++)
        {
            original.ReadRow(row, expected);
            tiled.ReadRow(row, actual);
            Assert.Equal(expected, actual);
        }
        Assert.Throws<ArgumentException>(() =>
            tiled.MultiplyRows(CpuKernel.Neon, 1, new float[8], actual, [], []));
        Assert.Throws<ArgumentException>(() =>
            tiled.MultiplyRows(CpuKernel.Neon, 0, new float[7], actual, [], []));

        var remainder = new WeightMatrix(width, 23, Blocks(width, 23), interleave: true);
        Assert.Equal(1, remainder.RowGroup);
        Assert.False(new CpuOptions(CpuKernel.Scalar).InterleaveRows);
        Assert.False(new CpuOptions(packed: false).InterleaveRows);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void GroupedRowsMatchOriginalDotOrder(bool quantize)
    {
        // 129 groups split unevenly between workers. The small sibling has
        // just one group, so several workers get an empty output slice.
        const int width = 288, rows = 1032;
        var options = new CpuOptions(quantize: quantize);
        var input = Enumerable.Range(0, width).Select(i => MathF.Cos(i)).ToArray();
        var data = Blocks(width, rows);
        var matrix = new WeightMatrix(width, rows, data.ToArray(), options.InterleaveRows);
        var small = new WeightMatrix(width, 8, data[..(width / 32 * 34 * 8)], options.InterleaveRows);
        var serial = new CpuOptions(threads: 1, quantize: quantize);
        var expected = Product(new WeightMatrix(width, rows, data), input, serial);
        var output = new float[rows + 2];
        var sibling = new float[8];
        output[0] = output[^1] = -123f;
        using var workers = new CpuWorkers(options.Threads);
        var cpu = new CpuMatVec(options, width, workers);
        cpu.Project(input, new(matrix, output.AsMemory(1, rows)), new(small, sibling));
        Assert.Equal(-123f, output[0]);
        Assert.Equal(-123f, output[^1]);
        Assert.Equal(expected, output[1..^1]);
        Assert.Equal(expected[..8], sibling);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BatchedProjectionsMatchIndividualPositionsAcrossTilesAndTails(bool quantize)
    {
        const int width = 288, rows = 1032;
        var options = new CpuOptions(quantize: quantize);
        var matrix = new WeightMatrix(width, rows, Blocks(width, rows), options.InterleaveRows);
        var odd = new WeightMatrix(width, 23, Blocks(width, 23), options.InterleaveRows);
        var weights = new[] { matrix, odd, new WeightMatrix(width, 8, Blocks(width, 8), options.InterleaveRows) };
        using var workers = new CpuWorkers(options.Threads);
        var inputs = Enumerable.Range(0, 11).Select(t =>
            Enumerable.Range(0, width).Select(i => MathF.Cos(i + t)).ToArray()).ToArray();
        var lanes = inputs.Select(_ => new CpuMatVec(options, width, workers)).ToArray();
        var results = inputs.Select(_ => weights.Select(w => new float[w.Rows]).ToArray()).ToArray();
        for (var t = 0; t < inputs.Length; t++)
            lanes[t].Prepare(inputs[t], weights.Select((w, i) => new CpuMatVec.Projection(w, results[t][i])).ToArray());
        CpuMatVec.ProjectBatch(lanes, lanes.Length);
        for (var t = 0; t < inputs.Length; t++)
            for (var i = 0; i < weights.Length; i++)
                Assert.Equal(Product(weights[i], inputs[t], options), results[t][i]);
    }

    private static byte[] Blocks(int width, int rows)
    {
        var data = new byte[width / 32 * 34 * rows];
        var random = new Random(42);
        random.NextBytes(data);
        for (var i = 0; i < data.Length; i += 34)
            BinaryPrimitives.WriteHalfLittleEndian(data.AsSpan(i), (Half)(random.NextSingle() - 0.5f));
        return data;
    }

    [Fact]
    public void ShapesCheckedBeforeVectorLoads()
    {
        Assert.Throws<ArgumentException>(() => new WeightMatrix(31, 1, new byte[34]));
        Assert.Throws<ArgumentException>(() => new WeightMatrix(32, 1, new byte[33]));
        var matrix = new WeightMatrix(32, 1, new byte[34]);
        using var team = new CpuWorkers(1);
        var cpu = new CpuMatVec(new CpuOptions(threads: 1), 32, team);
        Assert.Throws<ArgumentException>(() => cpu.Multiply(new float[31], matrix, new float[1]));
        Assert.Throws<ArgumentException>(() => cpu.Multiply(new float[32], matrix, new float[2]));
        Assert.Throws<ArgumentException>(() => matrix.ReadRow(1, new float[32]));
    }

    [Fact]
    public void SharedInputHandlesMixedTypesAndUnequalRowCounts()
    {
        const int width = 256;
        var options = new CpuOptions(quantize: true);
        using var workers = new CpuWorkers(options.Threads);
        var cpu = new CpuMatVec(options, width, workers);
        var input = Enumerable.Range(0, width).Select(i => MathF.Sin(i * 0.3f)).ToArray();
        var packed = new WeightMatrix(width, 509, PackedBlocks(509));
        var small = new WeightMatrix(width, 127, PackedBlocks(127));
        var floats = new WeightMatrix(width, 255, Enumerable.Repeat(0.25f, width * 255).ToArray());
        var a = new float[509];
        var b = new float[255];
        var c = new float[129];
        c[0] = c[^1] = -42;
        var serial = new CpuOptions(threads: 1, quantize: true);

        cpu.Project(input, new(packed, a), new(floats, b), new(small, c.AsMemory(1, 127)));
        Assert.Equal(Product(packed, input, serial), a);
        Assert.Equal(Product(floats, input, serial), b);
        Assert.Equal(Product(small, input, serial), c[1..^1]);
        Assert.Equal(-42, c[0]);
        Assert.Equal(-42, c[^1]);
        Array.Reverse(input);
        cpu.Project(input, new(floats, b), new(packed, a));
        Assert.Equal(Product(floats, input, serial), b);
        Assert.Equal(Product(packed, input, serial), a);
        Assert.Throws<ArgumentException>(() => cpu.Project(input, new(packed, a), new(floats, a)));

        static byte[] PackedBlocks(int rows)
        {
            var data = new byte[rows * (width / 32) * 34];
            new Random(rows).NextBytes(data);
            for (var p = 0; p < data.Length; p += 34)
                BinaryPrimitives.WriteHalfLittleEndian(data.AsSpan(p), (Half)0.125f);
            return data;
        }
    }

    [Fact]
    public void VectorQuantizationMatchesScalarCodes()
    {
        // A packed identity projects each rounded code back to its FP32 value.
        const int width = 128;
        var data = new byte[width * 4 * 34];
        var input = new float[width];
        var random = new Random(9);
        for (var i = 0; i < width; i++)
        {
            var p = (i * 4 + i / 32) * 34;
            BinaryPrimitives.WriteHalfLittleEndian(data.AsSpan(p), (Half)1);
            data[p + 2 + i % 32] = 1;
            input[i] = i < 32 ? i * float.Epsilon : (random.NextSingle() - 0.5f) * (i + 1);
        }
        var matrix = new WeightMatrix(width, width, data);
        var native = new CpuOptions(quantize: true);
        Assert.Equal(Product(matrix, input, new CpuOptions(CpuKernel.Scalar, 1, quantize: true)),
            Product(matrix, input, native));
        input[5] = float.NegativeInfinity;
        Assert.Throws<InvalidDataException>(() => Product(matrix, input, native));
        input[5] = float.NaN;
        Assert.Throws<InvalidDataException>(() => Product(matrix, input, native));
    }

    private static float[] Product(WeightMatrix matrix, float[] input, CpuOptions options)
    {
        var output = new float[matrix.Rows + 2];
        output[0] = output[^1] = float.PositiveInfinity;
        using var team = new CpuWorkers(options.Threads);
        new CpuMatVec(options, input.Length, team).Multiply(input, matrix, output.AsMemory(1, matrix.Rows));
        Assert.True(float.IsPositiveInfinity(output[0]) && float.IsPositiveInfinity(output[^1]));
        return output[1..^1];
    }

    private static void Close(float expected, float actual) =>
        Assert.InRange(Math.Abs(expected - actual), 0, 0.0001f + Math.Abs(expected) * 0.00001f);
}
