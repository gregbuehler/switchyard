using System.Runtime.InteropServices;
using System.Text;

namespace Switchyard;

internal sealed class Gguf : IDisposable
{
    private readonly record struct Tensor(int[] Shape, uint Type, long Offset);

    private readonly BinaryReader reader;
    private readonly Dictionary<string, object> metadata = new();
    private readonly Dictionary<string, Tensor> tensors = new();
    private readonly long tensorData;

    public Gguf(string path)
    {
        reader = new BinaryReader(File.OpenRead(path));
        try
        {
            ReadHeader();
            var alignment = Get("general.alignment", 32u);
            if (alignment == 0 || (alignment & (alignment - 1)) != 0)
                throw new InvalidDataException("Invalid GGUF tensor alignment.");

            var position = reader.BaseStream.Position;
            tensorData = (position + alignment - 1) & -(long)alignment;
        }
        catch
        {
            reader.Dispose();
            throw;
        }
    }

    public T Get<T>(string key) =>
        metadata.TryGetValue(key, out var value) && value is T typed
            ? typed
            : throw new InvalidDataException($"Missing or invalid GGUF metadata: {key}.");

    public T Get<T>(string key, T fallback) => metadata.ContainsKey(key) ? Get<T>(key) : fallback;

    public bool HasTensor(string name) => tensors.ContainsKey(name);

    public IEnumerable<uint> TensorTypes => tensors.Values.Select(t => t.Type).Distinct().Order();
    public int TensorCount => tensors.Count;

    public WeightMatrix ReadMatrix(string name, int columns, int rows, bool packed, bool interleave = false)
    {
        var tensor = Validate(name, [columns, rows]);
        if (!packed || tensor.Type == 0)
            return new WeightMatrix(columns, rows, ReadFloats(tensor, checked(columns * rows)));
        var data = GC.AllocateUninitializedArray<byte>(checked(columns / WeightMatrix.Block * WeightMatrix.BlockBytes * rows));
        reader.BaseStream.Position = tensorData + tensor.Offset;
        reader.BaseStream.ReadExactly(data);
        return new WeightMatrix(columns, rows, data, interleave);
    }

    public float[] ReadTensor(string name, params ReadOnlySpan<int> shape)
    {
        var tensor = Validate(name, shape);
        return ReadFloats(tensor, checked((int)Elements(shape)));
    }

    public long StorageBytes(string name, bool packed, params ReadOnlySpan<int> shape)
    {
        var tensor = Validate(name, shape);
        var count = Elements(shape);
        return checked(packed && tensor.Type == 8
            ? count / WeightMatrix.Block * WeightMatrix.BlockBytes : count * sizeof(float));
    }

    private static long Elements(ReadOnlySpan<int> shape)
    {
        long count = 1;
        foreach (var size in shape)
            count = checked(count * size);
        return count;
    }

    private Tensor Validate(string name, ReadOnlySpan<int> shape)
    {
        if (!tensors.TryGetValue(name, out var tensor) || !tensor.Shape.AsSpan().SequenceEqual(shape))
            throw new InvalidDataException($"Missing or incorrectly shaped tensor: {name}.");

        var count = Elements(shape);
        var bytes = tensor.Type switch
        {
            0 => checked(count * sizeof(float)),
            8 when shape[0] % WeightMatrix.Block == 0 =>
                checked(count / WeightMatrix.Block * WeightMatrix.BlockBytes),
            _ => throw new NotSupportedException($"Unsupported GGUF tensor encoding {tensor.Type} for {name}.")
        };

        var position = checked(tensorData + tensor.Offset);
        if (position > reader.BaseStream.Length || bytes > reader.BaseStream.Length - position)
            throw new InvalidDataException($"Truncated tensor: {name}.");

        return tensor;
    }

    private float[] ReadFloats(Tensor tensor, int count)
    {
        reader.BaseStream.Position = tensorData + tensor.Offset;
        var result = new float[count];
        if (tensor.Type == 0)
        {
            if (BitConverter.IsLittleEndian && count <= int.MaxValue / sizeof(float))
                reader.BaseStream.ReadExactly(MemoryMarshal.AsBytes(result.AsSpan()));
            else
                for (var i = 0; i < count; i++)
                    result[i] = reader.ReadSingle();
            return result;
        }

        ReadQ8(reader.BaseStream, result);
        return result;
    }

    private static void ReadQ8(Stream source, Span<float> destination)
    {
        // Read whole blocks together. Each holds one FP16 scale and 32 signed bytes.
        Span<byte> buffer = stackalloc byte[64 * WeightMatrix.BlockBytes];
        while (!destination.IsEmpty)
        {
            var blocks = Math.Min(64, destination.Length / WeightMatrix.Block);
            var data = buffer[..(blocks * WeightMatrix.BlockBytes)];
            source.ReadExactly(data);
            WeightMatrix.Expand(data, destination[..(blocks * WeightMatrix.Block)]);
            destination = destination[(blocks * WeightMatrix.Block)..];
        }
    }

    private void ReadHeader()
    {
        if (reader.ReadUInt32() != 0x46554747 || reader.ReadUInt32() != 3)
            throw new InvalidDataException("Expected a little-endian GGUF version 3 file.");

        var tensorCount = ReadCount();
        var metadataCount = ReadCount();
        for (var i = 0; i < metadataCount; i++)
        {
            var key = ReadString();
            if (!metadata.TryAdd(key, ReadValue(reader.ReadUInt32())))
                throw new InvalidDataException($"Duplicate GGUF metadata: {key}.");
        }

        for (var i = 0; i < tensorCount; i++)
        {
            var name = ReadString();
            var dimensions = reader.ReadUInt32();
            if (dimensions is < 1 or > 4)
                throw new InvalidDataException($"Invalid tensor rank: {name}.");

            var shape = new int[dimensions];
            for (var axis = 0; axis < shape.Length; axis++)
            {
                shape[axis] = checked((int)reader.ReadUInt64());
                if (shape[axis] == 0)
                    throw new InvalidDataException($"Empty tensor dimension: {name}.");
            }

            var tensor = new Tensor(shape, reader.ReadUInt32(), checked((long)reader.ReadUInt64()));
            if (!tensors.TryAdd(name, tensor))
                throw new InvalidDataException($"Duplicate GGUF tensor: {name}.");
        }
    }

    private int ReadCount()
    {
        var count = reader.ReadUInt64();
        if (count > (ulong)(reader.BaseStream.Length - reader.BaseStream.Position))
            throw new InvalidDataException("GGUF count exceeds the remaining file size.");
        return checked((int)count);
    }

    private string ReadString()
    {
        var length = ReadCount();
        var bytes = reader.ReadBytes(length);
        if (bytes.Length != length)
            throw new EndOfStreamException();
        return Encoding.UTF8.GetString(bytes);
    }

    private object ReadValue(uint type) => type switch
    {
        0 => reader.ReadByte(),
        1 => reader.ReadSByte(),
        2 => reader.ReadUInt16(),
        3 => reader.ReadInt16(),
        4 => reader.ReadUInt32(),
        5 => reader.ReadInt32(),
        6 => reader.ReadSingle(),
        7 => reader.ReadBoolean(),
        8 => ReadString(),
        9 => ReadArray(),
        10 => reader.ReadUInt64(),
        11 => reader.ReadInt64(),
        12 => reader.ReadDouble(),
        _ => throw new InvalidDataException($"Unknown GGUF metadata type: {type}.")
    };

    private Array ReadArray()
    {
        var type = reader.ReadUInt32();
        var count = ReadCount();
        return type switch
        {
            5 => ReadItems(count, reader.ReadInt32),
            6 => ReadItems(count, reader.ReadSingle),
            8 => ReadItems(count, ReadString),
            9 => throw new NotSupportedException("Nested GGUF arrays are outside the supported subset."),
            _ => ReadItems(count, () => ReadValue(type))
        };
    }

    private static T[] ReadItems<T>(int count, Func<T> read)
    {
        var values = new T[count];
        for (var i = 0; i < count; i++)
            values[i] = read();
        return values;
    }

    public void Dispose() => reader.Dispose();
}
