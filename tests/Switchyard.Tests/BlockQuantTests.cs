using System.Buffers.Binary;
using System.Security.Cryptography;

namespace Switchyard.Tests;

public class BlockQuantTests
{
    [Theory]
    [InlineData(1u, 1536, "0D6074E02504AF9E71297D9BF99946331FFDC6645FC837F662C3C4758BA997AD")]
    [InlineData(2u, 432, "78490CBFA553E9001BBD1F5F2A5127A27E4EC3AB970F093B7DD9CFBE29FC1BBB")]
    [InlineData(3u, 480, "4454F14213610A9C43DDC093F81DD1B175D72BB4BD84083207D21337315E8AF6")]
    [InlineData(10u, 252, "519E3D375A128504ECEDBC26E68ABE8F4651DBEB3F689EBC9EE01D31C8258005")]
    [InlineData(20u, 432, "6345C9246C7C16A05B85F36A463B6FDC635AECDD913AC1A817B20CDCDBD20716")]
    [InlineData(23u, 408, "8911FEF21CB0C87C1D684267A8C228E3B6B911AB2E811413CCD1704C94022174")]
    [InlineData(30u, 1536, "EFB79DE7FEF0BBC1104744F820189A4F7E00417AC2AF0ED2F8A255235DA16743")]
    [InlineData(40u, 432, "ACF33B60EA9BCFD8FF6712556AAFB0DC5D55BF6BBBC4408E878DE13EA1216639")]
    public void EveryDecodedValueMatchesGgml(uint type, int bytes, string expected)
    {
        // GGML a7309679, ggml_{fp16,bf16}_to_fp32_row and dequantize_row_*
        // on the same deterministic bytes. Include signed zeros in the comparison.
        var data = Blocks(type, 768);
        var matrix = new WeightMatrix(768, 1, data, type, interleave: true);
        Assert.Equal(bytes, matrix.Stride);
        Assert.Equal(1, matrix.RowGroup);
        Assert.True(matrix.RawBytes.SequenceEqual(data));
        var values = new float[768];
        matrix.ReadRow(0, values);
        var raw = new byte[values.Length * sizeof(float)];
        for (var i = 0; i < values.Length; i++)
            BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(i * sizeof(float)), values[i]);
        Assert.Equal(expected, Convert.ToHexString(SHA256.HashData(raw)));
        Assert.Throws<NotSupportedException>(() => matrix.CreateMetalOutput(false));
    }

    [Theory]
    [InlineData(1u, 37)]
    [InlineData(2u, 32)]
    [InlineData(3u, 32)]
    [InlineData(20u, 32)]
    [InlineData(30u, 37)]
    [InlineData(10u, 256)]
    [InlineData(23u, 256)]
    [InlineData(40u, 64)]
    public void ExpertSlicesUseEncodedStridesAndRejectTruncation(uint type, int width)
    {
        const int rows = 5, experts = 3;
        var data = Blocks(type, width * rows * experts);
        var path = Path.GetTempFileName();
        try
        {
            Write(path, type, [width, rows, experts], data);
            using (var file = new Gguf(path))
            {
                Assert.Equal(data.Length, file.StorageBytes(Name, true, width, rows, experts));
                Assert.Equal(width * rows * experts * 4, file.StorageBytes(Name, false, width, rows, experts));
                var all = file.ReadTensor(Name, width, rows, experts);
                foreach (var packed in new[] { true, false })
                    foreach (var expert in new[] { 2, 0, 1 })
                    {
                        var matrix = file.ReadExpertMatrix(Name, width, rows, experts, expert, packed);
                        Assert.Equal(packed ? type : 0u, matrix.Type);
                        var result = new float[width];
                        for (var r = 0; r < rows; r++)
                        {
                            matrix.ReadRow(r, result);
                            Assert.True(all.AsSpan((expert * rows + r) * width, width).SequenceEqual(result));
                        }
                    }
            }
            using (var stream = File.OpenWrite(path))
                stream.SetLength(stream.Length - 1);
            using var truncated = new Gguf(path);
            Assert.Throws<InvalidDataException>(() =>
                truncated.ReadExpertMatrix(Name, width, rows, experts, 0, true));
        }
        finally { File.Delete(path); }
    }

    [Theory]
    [InlineData(2u, 16)]
    [InlineData(3u, 16)]
    [InlineData(10u, 128)]
    [InlineData(20u, 16)]
    [InlineData(23u, 128)]
    [InlineData(40u, 32)]
    public void BlocksCannotCrossRows(uint type, int columns)
    {
        var path = Path.GetTempFileName();
        try
        {
            Write(path, type, [columns, 2], Blocks(type, columns * 2));
            using var file = new Gguf(path);
            Assert.Throws<InvalidDataException>(() => file.StorageBytes(Name, true, columns, 2));
            Assert.Throws<InvalidDataException>(() => file.ReadMatrix(Name, columns, 2, false));
        }
        finally { File.Delete(path); }
    }

    [Theory]
    [InlineData(".scale")]
    [InlineData(".weight_scale_2")]
    [InlineData(".input_scale")]
    public void Nvfp4NeverSilentlyDropsExternalScales(string suffix)
    {
        var path = Path.GetTempFileName();
        try
        {
            Write(path, 40, [64, 2], Blocks(40, 128), "projection" + suffix);
            using var file = new Gguf(path);
            Assert.Contains(suffix, Assert.Throws<NotSupportedException>(file.ValidateTypes).Message);
            Assert.Throws<NotSupportedException>(() => file.StorageBytes(Name, true, 64, 2));
            Assert.Throws<NotSupportedException>(() => file.ReadMatrix(Name, 64, 2, false));
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void Nvfp4RejectsNonFiniteOrSignedScalesBeforeProjection()
    {
        var data = Blocks(40, 128);
        foreach (var invalid in new byte[] { 127, 128, 255 })
        {
            data[39] = invalid;
            Assert.Throws<InvalidDataException>(() => new WeightMatrix(64, 2, data, 40, false));
            Assert.Throws<InvalidDataException>(() => WeightMatrix.Expand(40, data, new float[128]));
        }
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void MixedBatchMatchesSerialAndReferenceDot(bool scalar, bool quantize)
    {
        const int width = 512, rows = 72;
        var options = new CpuOptions(scalar ? CpuKernel.Scalar : CpuKernel.Auto, quantize: quantize);
        using var team = new CpuWorkers(options.Threads);
        var lanes = Enumerable.Range(0, 7).Select(_ => new CpuMatVec(options, width, team)).ToArray();
        var row = new float[width];
        foreach (var types in new uint[][] { [1, 10, 23], [40, 8, 30], [2, 3, 20] })
        {
            var weights = types.Select(t =>
                new WeightMatrix(width, rows, Blocks(t, rows * width), t, options.InterleaveRows)).ToArray();
            var serial = new float[lanes.Length][][];
            var batched = new float[lanes.Length][][];
            for (var t = 0; t < lanes.Length; t++)
            {
                // The first input sets an exact binary scale in each group.
                var input = Enumerable.Range(0, width).Select(i =>
                    ((i % 32 == 0) ? 127 : (i * 43 + t * 19) % 255 - 127) * (1 + (i / 32 + t) % 4) / 128f).ToArray();
                serial[t] = types.Select(_ => new float[rows]).ToArray();
                batched[t] = types.Select(_ => new float[rows]).ToArray();
                for (var m = 0; m < types.Length; m++)
                {
                    lanes[t].Multiply(input, weights[m], serial[t][m]);
                    for (var r = 0; r < rows; r++)
                    {
                        weights[m].ReadRow(r, row);
                        double dot = 0;
                        for (var i = 0; i < width; i++)
                            dot += (double)row[i] * input[i];
                        Assert.InRange(Math.Abs(dot - serial[t][m][r]), 0, 0.005 + Math.Abs(dot) * 0.00001);
                    }
                }
                lanes[t].Prepare(input, weights.Select((m, i) => new CpuMatVec.Projection(m, batched[t][i])).ToArray());
            }
            CpuMatVec.ProjectBatch(lanes, lanes.Length);
            for (var t = 0; t < lanes.Length; t++)
                for (var m = 0; m < types.Length; m++)
                    Assert.Equal(serial[t][m], batched[t][m]);
        }
    }

    private static byte[] Blocks(uint type, int elements)
    {
        var (size, bytes) = WeightMatrix.BlockFormat(type);
        var data = new byte[elements / size * bytes];
        for (var seed = 0; seed < elements / size; seed++)
        {
            var b = data.AsSpan(seed * bytes, bytes);
            for (var i = 0; i < bytes; i++)
                b[i] = unchecked((byte)(i * 199 + seed * 223 + seed * i * 17 + i * i * 11 + i / 3 * 47));
            switch (type)
            {
                case 1:
                    BinaryPrimitives.WriteHalfLittleEndian(b, (Half)((seed * 47 % 257 - 128) / 64f));
                    break;
                case 2 or 3 or 20:
                    BinaryPrimitives.WriteHalfLittleEndian(b, (Half)((seed % 9 - 4) / 128f));
                    if (type == 3)
                        BinaryPrimitives.WriteHalfLittleEndian(b[2..], (Half)((seed % 13 - 6) / 64f));
                    break;
                case 8:
                    BinaryPrimitives.WriteHalfLittleEndian(b, (Half)(1 / 128f));
                    break;
                case 10:
                    BinaryPrimitives.WriteHalfLittleEndian(b[80..], (Half)((seed % 7 + 1) / 64f));
                    BinaryPrimitives.WriteHalfLittleEndian(b[82..], (Half)((seed % 5 + 1) / 32f));
                    break;
                case 23:
                    BinaryPrimitives.WriteHalfLittleEndian(b, (Half)(-(seed % 5 + 1) / 4096f));
                    break;
                case 30:
                    BinaryPrimitives.WriteUInt16LittleEndian(b, (ushort)(0x3b00 + seed * 47 % 1300 + seed % 2 * 32768));
                    break;
                case 40:
                    for (var i = 0; i < 4; i++)
                        b[i] = (byte)((seed * 37 + i * 13 + 24) % 64);
                    if (seed == 0)
                        (b[0], b[1], b[2], b[3]) = (0, 1, 56, 126);
                    break;
            }
        }
        return data;
    }

    private const string Name = "projection.weight";

    private static void Write(string path, uint type, int[] shape, byte[] data, string? scale = null)
    {
        using var writer = new BinaryWriter(File.Create(path));
        writer.Write("GGUF"u8);
        writer.Write(3);
        writer.Write(scale == null ? 1L : 2L);
        writer.Write(0L);
        Tensor(Name, shape, type, 0);
        if (scale != null)
            Tensor(scale, [1], 0, 96);
        while (writer.BaseStream.Position % 32 != 0)
            writer.Write((byte)0);
        writer.Write(data);
        if (scale != null)
        {
            writer.Write(new byte[96 - data.Length]);
            writer.Write(2f);
        }

        void Tensor(string name, int[] dimensions, uint encoding, long offset)
        {
            writer.Write((long)name.Length);
            writer.Write(System.Text.Encoding.ASCII.GetBytes(name));
            writer.Write(dimensions.Length);
            foreach (var dimension in dimensions)
                writer.Write((long)dimension);
            writer.Write(encoding);
            writer.Write(offset);
        }
    }
}
