using System.Text;

namespace Switchyard;

internal sealed partial class Gguf
{
    private const string PackedMapKey = "switchyard.expert_map";

    // Keep source encodings, row order and all base tokenizer metadata. Only
    // routed tensors change. Rebuild the directory since their offsets change.
    public void Pack(string destination)
    {
        if (Map == null || donor == null)
            throw new InvalidOperationException("Packing requires a verified pair of source GGUFs.");
        var output = Path.GetFullPath(destination);
        if (File.Exists(output))
            throw new IOException("The packed model already exists.");
        var temp = Path.Combine(Path.GetDirectoryName(output)!, $".{Guid.NewGuid():N}.part");
        try
        {
            using (var writer = new BinaryWriter(new FileStream(temp, FileMode.CreateNew, FileAccess.Write)))
                WritePacked(writer);
            using (var packed = new Gguf(temp, catalog: Catalog))
            {
                var config = packed.Config;
                config.WeightBytes(packed, LayerPlan.Create(config.Depth), new CpuOptions());
                if (packed.Map?.Id != Map.Id)
                    throw new InvalidDataException("Packed model identity mismatch.");
            }
            File.Move(temp, output);
        }
        finally
        {
            File.Delete(temp);
        }
    }

    private void WritePacked(BinaryWriter writer)
    {
        var sources = new Dictionary<string, Gguf>();
        foreach (var id in Map!.DonorLayers)
        {
            var ff = Config.Layer(id).FeedForward;
            foreach (var tensor in new[] { ff.Gate, ff.Up, ff.Down })
                sources.Add(tensor.Name, ExpertSource(id));
        }

        var alignment = Get("general.alignment", 32u);
        long Align(long n) => checked(n + alignment - 1) & -(long)alignment;
        var buffer = new byte[1 << 20];
        void Copy(Gguf file, long start, long length)
        {
            var stream = file.reader.BaseStream;
            stream.Position = start;
            while (length > 0)
            {
                int n = (int)Math.Min(length, buffer.Length);
                stream.ReadExactly(buffer.AsSpan(0, n));
                writer.Write(buffer, 0, n);
                length -= n;
            }
        }
        void WriteString(string text)
        {
            var bytes = Encoding.UTF8.GetBytes(text);
            writer.Write((long)bytes.Length);
            writer.Write(bytes);
        }

        // Copy metadata verbatim, dropping the base file's single quantization
        // label. The embedded record contains digests and layer IDs, no paths.
        Copy(this, 0, 16);
        writer.Write((long)metadata.Count + (fileTypeEnd == 0 ? 1 : 0));
        if (fileTypeEnd == 0)
            Copy(this, 24, directoryStart - 24);
        else
        {
            Copy(this, 24, fileTypeStart - 24);
            Copy(this, fileTypeEnd, directoryStart - fileTypeEnd);
        }
        WriteString(PackedMapKey);
        writer.Write(8u);
        WriteString(Map.Embedded());

        var chunks = new List<(Gguf File, long Start, long Length, long Offset)>();
        long offset = 0;
        foreach (var (name, original) in tensors.OrderBy(t => t.Value.Offset))
        {
            var source = sources.GetValueOrDefault(name, this);
            var tensor = source.Validate(name, original.Shape);
            var length = EncodedBytes(tensor.Type, tensor.Shape[0], Elements(tensor.Shape));
            WriteString(name);
            writer.Write(tensor.Shape.Length);
            foreach (var axis in tensor.Shape)
                writer.Write((long)axis);
            writer.Write(tensor.Type);
            writer.Write(offset);
            chunks.Add((source, checked(source.tensorData + tensor.Offset), length, offset));
            offset = Align(checked(offset + length));
        }
        var data = Align(writer.BaseStream.Position);
        foreach (var chunk in chunks)
        {
            writer.BaseStream.Position = checked(data + chunk.Offset);
            Copy(chunk.File, chunk.Start, chunk.Length);
        }
    }
}
