using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Security.Cryptography;

namespace Switchyard.Tests;

public class KQuantTests
{
    [Theory]
    [InlineData(11u, 110, "228E29802F66DF0C4193AC945AA6F77691AAFEB78B734C1977CC85C8263CBBB0")]
    [InlineData(12u, 144, "285AA77AD3B23F98D1F15B41A59D5D33762C6640ED0BF7CC3A95C11BF6572BCF")]
    [InlineData(13u, 176, "F3A9C686D34A74ACC7BAEEB9F5C96A53A24AED2708194C64560FCF4AB6B2D862")]
    [InlineData(14u, 210, "9A9695651274599155E21531712B5E7C213D15D157220A7742C0E53F10265282")]
    public void PackedBlocksMatchIndependentGgmlReference(uint type, int bytes, string expected)
    {
        // Precomputed with GGML dequantize_row_q3_K and llama.cpp b13729 q{4,5,6}_K
        // on three deterministic blocks. Compare all 768 little-endian FP32 values.
        var data = Blocks(type, bytes, 3);
        var matrix = new WeightMatrix(768, 1, data, type, interleave: true);
        var output = new float[768];
        matrix.ReadRow(0, output);
        var raw = new byte[output.Length * sizeof(float)];
        for (var i = 0; i < output.Length; i++)
            BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(i * sizeof(float)), output[i]);
        Assert.Equal(expected, Convert.ToHexString(SHA256.HashData(raw)));
        Assert.Equal(1, matrix.RowGroup);
        Assert.Equal(3 * bytes, matrix.Stride);
        Assert.True(matrix.RawBytes.SequenceEqual(data));
        Assert.Throws<NotSupportedException>(() => matrix.CreateMetalOutput(false));
        Assert.Throws<ArgumentException>(() => new WeightMatrix(128, 2, new byte[bytes], type, false));
    }

    [Theory]
    [InlineData(0u, 1024)]
    [InlineData(8u, 272)]
    [InlineData(11u, 110)]
    [InlineData(12u, 144)]
    [InlineData(13u, 176)]
    [InlineData(14u, 210)]
    public void ExpertSlicesUseOnDiskStrideAndValidateEntireTensor(uint type, int bytes)
    {
        var data = Blocks(type, bytes, 24);
        var path = Path.GetTempFileName();
        try
        {
            Write(path, type, [256, 8, 3], data);
            using (var file = new Gguf(path))
            {
                Assert.Equal(data.Length, file.StorageBytes("weight", true, 256, 8, 3));
                Assert.Equal(256 * 8 * 3 * 4, file.StorageBytes("weight", false, 256, 8, 3));
                var all = file.ReadTensor("weight", 256, 8, 3);
                var output = new float[256];
                foreach (var packed in new[] { true, false })
                    foreach (var expert in new[] { 2, 0, 1 })
                    {
                        var matrix = file.ReadExpertMatrix("weight", 256, 8, 3, expert, packed, interleave: true);
                        Assert.Equal(packed ? type : 0u, matrix.Type);
                        for (var row = 0; row < 8; row++)
                        {
                            matrix.ReadRow(row, output);
                            Assert.True(all.AsSpan((expert * 8 + row) * 256, 256).SequenceEqual(output));
                        }
                    }
                Assert.Throws<ArgumentOutOfRangeException>(() => file.ReadExpertMatrix("weight", 256, 8, 3, 3, true));
                Assert.Throws<InvalidDataException>(() => file.ReadExpertMatrix("weight", 256, 3, 8, 0, true));
            }

            using (var stream = File.OpenWrite(path))
                stream.SetLength(stream.Length - 1);
            using var truncated = new Gguf(path);
            Assert.Throws<InvalidDataException>(() => truncated.ReadExpertMatrix("weight", 256, 8, 3, 0, true));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(11u, 110)]
    [InlineData(12u, 144)]
    [InlineData(13u, 176)]
    [InlineData(14u, 210)]
    public void LoaderHandlesMatrixRowsAndRejectsBlocksCrossingRows(uint type, int bytes)
    {
        var path = Path.GetTempFileName();
        try
        {
            var data = Blocks(type, bytes, 24);
            Write(path, type, [512, 12], data);
            using (var file = new Gguf(path))
            {
                var packed = file.ReadMatrix("weight", 512, 12, true);
                var expanded = file.ReadMatrix("weight", 512, 12, false);
                var row = new float[512];
                packed.ReadRow(11, row);
                Assert.True(MemoryMarshal.Cast<byte, float>(expanded.RawBytes)[^512..].SequenceEqual(row));
            }
            Write(path, type, [128, 48], data);
            using var malformed = new Gguf(path);
            Assert.Throws<InvalidDataException>(() => malformed.StorageBytes("weight", true, 128, 48));
            Assert.Throws<InvalidDataException>(() => malformed.ReadMatrix("weight", 128, 48, false));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(false, true, 11u)]
    [InlineData(false, false, 11u)]
    public void MixedProjectionsMatchIndependentDotAndSerial(bool scalar, bool quantize, uint firstType = 12)
    {
        const int width = 512, rows = 96;
        var options = new CpuOptions(scalar ? CpuKernel.Scalar : CpuKernel.Auto, quantize: quantize);
        using var team = new CpuWorkers(options.Threads);
        var weights = new[]
        {
            new WeightMatrix(width, rows, Blocks(firstType, KQuant.BlockBytes(firstType), rows * 2), firstType, true),
            new WeightMatrix(width, rows, Blocks(13, 176, rows * 2), 13, true),
            new WeightMatrix(width, rows, Blocks(14, 210, rows * 2), 14, true)
        };
        var lanes = Enumerable.Range(0, 15).Select(_ => new CpuMatVec(options, width, team)).ToArray();
        var expected = new float[lanes.Length][][];
        var actual = new float[lanes.Length][][];
        var row = new float[width];
        for (var t = 0; t < lanes.Length; t++)
        {
            // Exactly representable Q8 values with differing scales per block.
            var input = Enumerable.Range(0, width).Select(i =>
                ((i % 32 == 0) ? 127 : (i * 43 + t * 19) % 255 - 127) * (1 + (i / 32 + t) % 4) / 128f).ToArray();
            expected[t] = weights.Select(_ => new float[rows]).ToArray();
            actual[t] = weights.Select(_ => new float[rows]).ToArray();
            for (var w = 0; w < weights.Length; w++)
            {
                lanes[t].Multiply(input, weights[w], expected[t][w]);
                for (var r = 0; r < rows; r++)
                {
                    weights[w].ReadRow(r, row);
                    double dot = 0;
                    for (var i = 0; i < width; i++)
                        dot += (double)row[i] * input[i];
                    Assert.InRange(Math.Abs(dot - expected[t][w][r]), 0, 0.005 + Math.Abs(dot) * 0.00001);
                }
            }
            lanes[t].Prepare(input, weights.Select((w, i) => new CpuMatVec.Projection(w, actual[t][i])).ToArray());
        }
        CpuMatVec.ProjectBatch(lanes, lanes.Length);
        for (var t = 0; t < lanes.Length; t++)
            for (var w = 0; w < weights.Length; w++)
                Assert.Equal(expected[t][w], actual[t][w]);
    }

    [Fact]
    public void Q4OctetsMatchScalarAcrossTilesAndChangingBatchSizes()
    {
        const int width = 2048, rows = 97;
        var raw = Blocks(12, 144, rows * (width / 256));
        for (var p = 0; p < raw.Length; p += 144)
        {
            if (p % 432 == 0)
                raw.AsSpan(p + 16, 128).Fill(255);
            if (p % 576 == 0)
                BinaryPrimitives.WriteHalfLittleEndian(raw.AsSpan(p + 2), (Half)0);
            else
                raw[p + 8] &= 0xc0;
        }
        var matrix = new WeightMatrix(width, rows, raw, 12, false);
        var options = new CpuOptions(threads: Math.Min(2, Environment.ProcessorCount), quantize: true);
        using var team = new CpuWorkers(options.Threads);
        using var serial = new CpuWorkers(1);
        var reference = new CpuMatVec(new CpuOptions(CpuKernel.Scalar, threads: 1, quantize: true), width, serial);
        var lanes = Enumerable.Range(0, 23).Select(_ => new CpuMatVec(options, width, team)).ToArray();
        var expected = lanes.Select(_ => new float[rows]).ToArray();
        var actual = lanes.Select(_ => new float[rows]).ToArray();
        foreach (var count in new[] { 8, 23, 7, 16 })
        {
            for (var t = 0; t < count; t++)
            {
                var input = Enumerable.Range(0, width).Select(j => t switch
                {
                    0 => 1f,
                    1 => -1f,
                    2 => 0f,
                    _ => MathF.Sin(j + count + 0.37f * t)
                }).ToArray();
                reference.Multiply(input, matrix, expected[t]);
                Array.Fill(actual[t], float.NaN);
                lanes[t].Prepare(input, new CpuMatVec.Projection(matrix, actual[t]));
            }
            CpuMatVec.ProjectBatch(lanes, count);
            for (var t = 0; t < count; t++)
                Assert.True(MemoryMarshal.AsBytes(expected[t].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual[t].AsSpan())));
        }
    }

    [Fact]
    public void Q6BatchMatchesSingleAcrossWeightTileAndTokenTails()
    {
        // 156 rows fit in 256 KiB. Exercise the last partial tile as well
        // as the four-, two- and one-input kernels with distinct activations.
        const int width = 2048, rows = 161;
        var matrix = new WeightMatrix(width, rows, Blocks(14, 210, rows * (width / 256)), 14, true);
        var options = new CpuOptions(threads: 1, quantize: true);
        using var workers = new CpuWorkers(1);
        var lanes = Enumerable.Range(0, 7).Select(_ => new CpuMatVec(options, width, workers)).ToArray();
        var expected = lanes.Select(_ => new float[rows]).ToArray();
        var actual = lanes.Select(_ => new float[rows]).ToArray();
        for (var i = 0; i < lanes.Length; i++)
        {
            var input = Enumerable.Range(0, width).Select(j => MathF.Sin(j + 0.3f * i)).ToArray();
            lanes[i].Multiply(input, matrix, expected[i]);
            lanes[i].Prepare(input, new CpuMatVec.Projection(matrix, actual[i]));
        }
        CpuMatVec.ProjectBatch(lanes, lanes.Length);
        for (var i = 0; i < lanes.Length; i++)
            Assert.Equal(expected[i], actual[i]);
    }

    [Fact]
    public void CachedScalesPreserveEveryBinary16Value()
    {
        for (var i = 0; i <= ushort.MaxValue; i++)
        {
            var expected = (float)BitConverter.UInt16BitsToHalf((ushort)i);
            var actual = CpuKernels.HalfValue((ushort)i);
            Assert.Equal(BitConverter.SingleToInt32Bits(expected), BitConverter.SingleToInt32Bits(actual));
        }
    }

    [Fact]
    public void ActivationSumsUseSignedCodesAndDoNotCrossGroups()
    {
        var codes = new sbyte[96];
        codes.AsSpan(0, 32).Fill(-128);
        codes.AsSpan(32, 32).Fill(127);
        for (var i = 64; i < codes.Length; i++)
            codes[i] = (sbyte)(i - 80);
        var sums = new int[3];
        KQuant.SumCodes(codes, sums);
        Assert.Equal([-4096, 4064, -16], sums);
        Assert.Throws<ArgumentException>(() => KQuant.SumCodes(codes, new int[2]));
        Assert.Throws<ArgumentException>(() => KQuant.SumCodes(codes.AsSpan(0, 95), sums));
    }

    [Theory]
    [InlineData(11u)]
    [InlineData(12u)]
    [InlineData(13u)]
    [InlineData(14u)]
    public void NativeKernelsMatchScalarAcrossSuperblocksAndExtremeInputs(uint type)
    {
        CheckNative(type, 768, 41);
    }

    [Fact]
    public void Q6NativeMatchesScalarAtAndBeyondBiasScratchLimit()
    {
        CheckNative(14, 8192, 3);
        CheckNative(14, 8192 + KQuant.Block, 3);
    }

    private static void CheckNative(uint type, int width, int rows)
    {
        var random = new Random(1234);
        var bytes = KQuant.BlockBytes(type);
        var data = Blocks(type, bytes, width / KQuant.Block * rows);
        for (var p = 0; p < data.Length; p += bytes)
        {
            // Exercise the largest possible four-code sums with both
            // signs of the activation and distinct scales for each half.
            if (type == 14 && p == 0)
                data.AsSpan(0, 192).Fill(0xff);
            var value = (Half)(random.NextSingle() * 0.003f);
            var offset = KQuant.ScaleOffset(type);
            BinaryPrimitives.WriteHalfLittleEndian(data.AsSpan(p + offset), value);
            if (type is 12 or 13)
            {
                // Include zero minima. The reference uses two separately
                // scaled half-products in these groups, even for Q4 and Q5.
                switch (p / bytes % 3)
                {
                    case 0:
                        BinaryPrimitives.WriteHalfLittleEndian(data.AsSpan(p + 2), (Half)0);
                        break;
                    case 1:
                        data[p + 8] &= 0xc0;
                        break;
                    case 2:
                        // Both four-group vectors must take the integer path.
                        // A subnormal minimum is nonzero even at scale one.
                        BinaryPrimitives.WriteHalfLittleEndian(data.AsSpan(p + 2), Half.Epsilon);
                        for (var j = 0; j < 4; j++)
                        {
                            data[p + 8 + j] |= 1;
                            data[p + 12 + j] |= 0x10;
                        }
                        break;
                }
            }
        }

        var input = new float[width];
        var codes = new sbyte[4][];
        var scales = new float[4][];
        var sums = new int[4][];
        var expected = new float[4][];
        var actual = new float[4][];
        for (var lane = 0; lane < 4; lane++)
        {
            codes[lane] = new sbyte[width];
            random.NextBytes(MemoryMarshal.AsBytes(codes[lane].AsSpan()));
            codes[lane].AsSpan(0, 32).Fill(lane % 2 == 0 ? (sbyte)-128 : (sbyte)127);
            scales[lane] = Enumerable.Range(0, width / 32).Select(_ => random.NextSingle() * 0.02f).ToArray();
            sums[lane] = new int[scales[lane].Length];
            expected[lane] = new float[rows];
            actual[lane] = new float[rows];
            KQuant.SumCodes(codes[lane], sums[lane]);
            KQuant.Multiply(type, CpuKernel.Scalar, data, input, codes[lane], scales[lane], expected[lane]);
            KQuant.Multiply(type, CpuOptions.Native, data, input, codes[lane], scales[lane], actual[lane], sums[lane]);
            Assert.Equal(expected[lane], actual[lane]);
            Array.Fill(actual[lane], float.NaN);
        }

        // Interleaved prompt positions share the unpacked weights. Check
        // each lane against its own reference, including mixed zero minima.
        var inputs = new CpuKernels.Quartet[width / WeightMatrix.Block];
        var totals = new Vector128<int>[inputs.Length];
        for (var j = 0; j < inputs.Length; j++)
        {
            var offset = j * WeightMatrix.Block;
            CpuKernels.Activation Load(int i) => new(Vector128.LoadUnsafe(ref codes[i][offset]),
                Vector128.LoadUnsafe(ref codes[i][offset + 16]));
            inputs[j] = new(Load(0), Load(1), Load(2), Load(3),
                Vector128.Create(scales[0][j], scales[1][j], scales[2][j], scales[3][j]));
            totals[j] = Vector128.Create(sums[0][j], sums[1][j], sums[2][j], sums[3][j]);
        }
        KQuant.MultiplyFour(type, data, inputs, actual[0], actual[1], actual[2], actual[3], totals);
        for (var i = 0; i < 4; i++)
        {
            Assert.Equal(expected[i], actual[i]);
            Array.Fill(actual[i], float.NaN);
        }

        if (CpuOptions.Native == CpuKernel.Avx2)
        {
            KQuant.Lane Lane(int i) => new(codes[i], scales[i], sums[i], actual[i]);
            KQuant.MultiplyTwoAvx(type, data, Lane(0), Lane(1));
            Assert.Equal(expected[0], actual[0]);
            Assert.Equal(expected[1], actual[1]);
            Assert.Throws<ArgumentException>(() => KQuant.MultiplyTwoAvx(type, data.AsSpan(1), Lane(0), Lane(1)));
            KQuant.MultiplyFourAvx(type, data, Lane(0), Lane(1), Lane(2), Lane(3));
            for (var i = 0; i < 4; i++)
                Assert.Equal(expected[i], actual[i]);
            Assert.Throws<ArgumentException>(() => KQuant.MultiplyFourAvx(type, data.AsSpan(1),
                Lane(0), Lane(1), Lane(2), Lane(3)));
        }
    }

    private static byte[] Blocks(uint type, int bytes, int count)
    {
        var data = new byte[bytes * count];
        for (var seed = 0; seed < count; seed++)
        {
            var block = data.AsSpan(seed * bytes, bytes);
            for (var i = 0; i < bytes; i++)
                block[i] = unchecked((byte)(i * 257 + i * i * 111 + i / 3 * 427 + seed * 311 + i * seed * 7));
            if (type == 0)
                for (var i = 0; i < bytes; i += 4)
                    BinaryPrimitives.WriteSingleLittleEndian(block[i..], seed + i / 256f);
            else if (type == 8)
                for (var i = 0; i < bytes; i += 34)
                    BinaryPrimitives.WriteHalfLittleEndian(block[i..], (Half)((seed + 1) / 128f));
            else if (type is 11 or 14)
                BinaryPrimitives.WriteHalfLittleEndian(block[KQuant.ScaleOffset(type)..], (Half)(-(seed % 7 + 1) / 1024f));
            else
            {
                BinaryPrimitives.WriteHalfLittleEndian(block, (Half)((seed % 7 + 1) / 128f));
                BinaryPrimitives.WriteHalfLittleEndian(block[2..], (Half)((seed % 7 + 1) / 32f));
            }
        }
        return data;
    }

    private static void Write(string path, uint type, int[] dimensions, byte[] data)
    {
        using var file = File.Create(path);
        using var writer = new BinaryWriter(file);
        writer.Write("GGUF"u8);
        writer.Write(3);
        writer.Write(1L);
        writer.Write(0L);
        writer.Write(6L);
        writer.Write("weight"u8);
        writer.Write(dimensions.Length);
        foreach (var dimension in dimensions)
            writer.Write((long)dimension);
        writer.Write(type);
        writer.Write(32L);
        while (file.Position % 32 != 0)
            writer.Write((byte)0);
        writer.Write(new byte[32]);
        writer.Write(data);
    }
}
