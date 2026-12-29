using System.Runtime.InteropServices;
using System.Text;

namespace Switchyard;

internal sealed partial class Gguf : IDisposable
{
    private readonly record struct Tensor(int[] Shape, uint Type, long Offset);

    private readonly BinaryReader reader;
    private readonly Dictionary<string, object> metadata = new();
    private readonly Dictionary<string, Tensor> tensors = new();
    private readonly long tensorData;
    private long directoryStart, fileTypeStart, fileTypeEnd;

    private ModelConfig? config;
    private ModelText? text;
    internal ModelCatalog Catalog { get; }
    public string ArchitectureId => Get<string>("general.architecture");
    public ModelConfig Config => config ??= new ModelConfig(this);
    public ModelText Text => text ??= Config.Architecture.Text.Create(this);

    public Gguf(string path, string? expertMap = null, ModelCatalog? catalog = null)
    {
        Catalog = catalog ?? ModelCatalog.BuiltIn;
        reader = new BinaryReader(File.OpenRead(path));
        try
        {
            ReadHeader();
            var alignment = Get("general.alignment", 32u);
            if (alignment == 0 || (alignment & (alignment - 1)) != 0)
                throw new InvalidDataException("Invalid GGUF tensor alignment.");

            var position = reader.BaseStream.Position;
            tensorData = (position + alignment - 1) & -(long)alignment;
            if (metadata.ContainsKey(PackedMapKey))
            {
                if (expertMap != null)
                    throw new ArgumentException("Cannot apply another expert map to a packed model.");
                Map = ExpertMap.ReadEmbedded(Get<string>(PackedMapKey), Config.Depth);
            }
            else if (expertMap != null)
                ConfigureExperts(expertMap);
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public T Get<T>(string key) =>
        metadata.TryGetValue(key, out var value) && value is T typed
            ? typed
            : throw new InvalidDataException($"Missing or invalid GGUF metadata: {key}.");

    public T Get<T>(string key, T fallback) => metadata.ContainsKey(key) ? Get<T>(key) : fallback;

    public uint TensorType(string name) => tensors[name].Type;
    internal IEnumerable<string> TensorNames => tensors.Keys;
    public bool HasTensor(string name) => tensors.ContainsKey(name);

    public IEnumerable<uint> TensorTypes => tensors.Values.Select(t => t.Type).Distinct().Order();
    public int TensorCount => tensors.Count;
    public static bool IsSupportedType(uint type) => type is 0 or 1 or 2 or 3 or 8 or 10 or 11 or 12 or 13 or 14 or 20 or 23 or 30 or 40;

    internal void ValidateTypes()
    {
        foreach (var (name, tensor) in tensors)
        {
            if (!IsSupportedType(tensor.Type))
                throw new NotSupportedException($"Unsupported GGUF tensor type {tensor.Type} for {name}.");
            if (tensor.Type == 40)
                ValidateNvfp4(name);
        }
    }

    // NVFP4's four block scales are self-contained. Some exports also
    // require per-tensor or per-expert rescaling outside the block format.
    private void ValidateNvfp4(string name)
    {
        var stem = name.EndsWith(".weight", StringComparison.Ordinal) ? name[..^7] : name;
        foreach (var suffix in Nvfp4Scales)
        {
            var companion = stem + suffix;
            if (tensors.ContainsKey(companion) || metadata.ContainsKey(companion))
                throw new NotSupportedException($"NVFP4 tensor {name} requires unsupported external scale {companion}.");
        }
    }

    private static readonly string[] Nvfp4Scales =
    [
        ".scale", ".input_scale", ".weight_scale", ".weight_scale_2", ".weight_global_scale",
        ".input_global_scale", ".activation_scale", ".global_scale", ".weight.scale", ".weight.input_scale"
    ];

    public WeightMatrix ReadMatrix(string name, int columns, int rows, bool packed, bool interleave = false) =>
        ReadMatrix(Validate(name, [columns, rows]), columns, rows, packed, interleave);

    // A fused expert tensor is contiguous along the first dimension. Keep
    // file offsets 64-bit even when one matrix fits in a managed array.
    public WeightMatrix ReadExpertMatrix(string name, int columns, int rows, int experts, int expert,
        bool packed, bool interleave = false, LayerScratch? scratch = null)
    {
        if (expert < 0 || expert >= experts)
            throw new ArgumentOutOfRangeException(nameof(expert));
        var tensor = Validate(name, [columns, rows, experts]);
        var bytes = EncodedBytes(tensor.Type, columns, (long)columns * rows);
        var slice = tensor with { Offset = checked(tensor.Offset + bytes * expert) };
        return ReadMatrix(slice, columns, rows, packed, interleave, scratch);
    }

    private WeightMatrix ReadMatrix(Tensor tensor, int columns, int rows, bool packed, bool interleave, LayerScratch? scratch = null)
    {
        if (!packed || tensor.Type == 0)
            return new WeightMatrix(columns, rows, ReadFloats(tensor, checked(columns * rows)));
        var length = checked((int)EncodedBytes(tensor.Type, columns, (long)columns * rows));
        var data = scratch?.Next(length) ?? GC.AllocateUninitializedArray<byte>(length);
        reader.BaseStream.Position = tensorData + tensor.Offset;
        reader.BaseStream.ReadExactly(data);
        return new WeightMatrix(columns, rows, data, tensor.Type, interleave);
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
        return packed ? EncodedBytes(tensor.Type, shape[0], count) : checked(count * sizeof(float));
    }

    private static long EncodedBytes(uint type, int columns, long count)
    {
        if (type == 0)
            return checked(count * sizeof(float));
        var (elements, bytes) = WeightMatrix.BlockFormat(type);
        if (columns % elements != 0)
            throw new InvalidDataException($"GGUF encoding {type} requires complete rows of {elements}-element blocks.");
        return checked(count / elements * bytes);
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
        if (tensor.Type == 40)
            ValidateNvfp4(name);

        var bytes = EncodedBytes(tensor.Type, shape[0], Elements(shape));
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

        ReadPacked(reader.BaseStream, tensor.Type, result);
        return result;
    }

    private static void ReadPacked(Stream source, uint type, Span<float> destination)
    {
        var (elements, bytes) = WeightMatrix.BlockFormat(type);
        Span<byte> buffer = stackalloc byte[4096];
        while (!destination.IsEmpty)
        {
            var blocks = Math.Min(buffer.Length / bytes, destination.Length / elements);
            var data = buffer[..(blocks * bytes)];
            source.ReadExactly(data);
            var values = destination[..(blocks * elements)];
            WeightMatrix.Expand(type, data, values);
            destination = destination[values.Length..];
        }
    }

    internal static void CheckVersion(BinaryReader reader)
    {
        if (reader.ReadUInt32() != 0x46554747 || reader.ReadUInt32() != 3)
            throw new InvalidDataException("Expected a little-endian GGUF version 3 file.");
    }

    private void ReadHeader()
    {
        CheckVersion(reader);
        var tensorCount = ReadCount();
        var metadataCount = ReadCount();
        for (var i = 0; i < metadataCount; i++)
        {
            var start = reader.BaseStream.Position;
            var key = ReadString();
            if (!metadata.TryAdd(key, ReadValue(reader.ReadUInt32())))
                throw new InvalidDataException($"Duplicate GGUF metadata: {key}.");
            if (key == "general.file_type")
                (fileTypeStart, fileTypeEnd) = (start, reader.BaseStream.Position);
        }

        directoryStart = reader.BaseStream.Position;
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

    public void Dispose()
    {
        donor?.Dispose();
        reader.Dispose();
    }
}
