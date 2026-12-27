namespace Switchyard.Tests;

public class GgufTests
{
    [Fact]
    public void QuantizedBlocksPreserveSignedValuesAcrossPartialReadBatch()
    {
        const int count = 65;
        var path = Path.GetTempFileName();
        try
        {
            using (var file = File.Create(path))
            using (var writer = new BinaryWriter(file))
            {
                writer.Write("GGUF"u8);
                writer.Write(3);
                writer.Write(1L);  // tensor count
                writer.Write(0L);  // metadata count
                writer.Write(4L);
                writer.Write("test"u8);
                writer.Write(2);
                writer.Write(32L);
                writer.Write((long)count);
                writer.Write(8);   // Q8_0
                writer.Write(32L); // nonzero tensor offset
                while (file.Position % 32 != 0)
                    writer.Write((byte)0);
                writer.Write(new byte[32]);
                for (var i = 0; i < count; i++)
                {
                    writer.Write((Half)(i + 0.5f));
                    for (var j = 0; j < 32; j++)
                        writer.Write((sbyte)(j - 16));
                }
            }

            using var gguf = new Gguf(path);
            var values = gguf.ReadTensor("test", 32, count);
            for (var i = 0; i < values.Length; i++)
                Assert.Equal((i / 32 + 0.5f) * (i % 32 - 16), values[i]);
            foreach (var packed in new[] { true, false })
            {
                var matrix = gguf.ReadMatrix("test", 32, count, packed);
                Assert.Equal(packed, matrix.Packed);
                Assert.Equal(count * (packed ? 34L : 128L), gguf.StorageBytes("test", packed, 32, count));
                var row = new float[32];
                matrix.ReadRow(count - 1, row);
                Assert.Equal(values[^32..], row);
            }
            Assert.Throws<InvalidDataException>(() => gguf.ReadMatrix("test", count, 32, true));
            gguf.Dispose();
            using (var output = File.OpenWrite(path))
                output.SetLength(output.Length - 1);
            using var truncated = new Gguf(path);
            Assert.Throws<InvalidDataException>(() => truncated.ReadMatrix("test", 32, count, true));
        }
        finally
        {
            File.Delete(path);
        }
    }
}
