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
                writer.Write(0L);
                while (file.Position % 32 != 0)
                    writer.Write((byte)0);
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
        }
        finally
        {
            File.Delete(path);
        }
    }
}
