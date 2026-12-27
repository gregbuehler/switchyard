using System.Collections.Immutable;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Switchyard;

// The path is relative to the map. Its location is not part of target identity.
internal sealed record ExpertMap(int Version, string BaseSha256, string DonorSha256, string Donor, ImmutableArray<int> DonorLayers)
{
    private static readonly JsonSerializerOptions Json = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        AllowDuplicateProperties = false,
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow,
        RespectNullableAnnotations = true,
        RespectRequiredConstructorParameters = true
    };

    public static ExpertMap Read(string path, int depth)
    {
        using var stream = File.OpenRead(path);
        return Validate(JsonSerializer.Deserialize<ExpertMap>(stream, Json), depth, Path.GetDirectoryName(Path.GetFullPath(path)));
    }

    internal static ExpertMap ReadEmbedded(string json, int depth) =>
        Validate(JsonSerializer.Deserialize<ExpertMap>(json, Json), depth, null);

    internal string Embedded() => JsonSerializer.Serialize(this with { Donor = "" }, Json);

    internal void Save(string path)
    {
        var relative = Path.GetRelativePath(Path.GetDirectoryName(Path.GetFullPath(path))!, Donor);
        using var output = new FileStream(path, FileMode.CreateNew, FileAccess.Write);
        JsonSerializer.Serialize(output, this with { Donor = relative.Replace(Path.DirectorySeparatorChar, '/') }, Json);
    }

    private static ExpertMap Validate(ExpertMap? map, int depth, string? directory)
    {
        if (map == null || map.Version != 1 || (directory == null ? map.Donor != "" : string.IsNullOrWhiteSpace(map.Donor)))
            throw new InvalidDataException("Expected a version 1 expert map with a donor GGUF.");
        if (!IsDigest(map.BaseSha256) || !IsDigest(map.DonorSha256))
            throw new InvalidDataException("Pin both GGUFs with 64-digit SHA-256 digests.");
        var layers = map.DonorLayers.Sort();
        for (var i = 0; i < layers.Length; i++)
            if (layers[i] < 0 || layers[i] >= depth || (i > 0 && layers[i] == layers[i - 1]))
                throw new InvalidDataException($"Invalid or duplicate donor layer {layers[i]}.");
        return map with
        {
            DonorLayers = layers,
            BaseSha256 = map.BaseSha256.ToLowerInvariant(),
            DonorSha256 = map.DonorSha256.ToLowerInvariant(),
            Donor = directory == null ? "" : Path.GetFullPath(map.Donor, directory)
        };

        static bool IsDigest(string value) => value.Length == 64 && value.All(char.IsAsciiHexDigit);
    }

    [JsonIgnore]
    public string Id => "mix-" + Convert.ToHexStringLower(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(
        new { Version, BaseSha256, DonorSha256, DonorLayers })))[..20];
}

internal sealed partial class Gguf
{
    private Gguf? donor;
    public ExpertMap? Map { get; private set; }

    // One binding per original GGUF layer. Planning, CUDA preview and
    // execution all use this lookup for gate, up and down together.
    public Gguf ExpertSource(int layer) =>
        donor != null && Map != null && Map.DonorLayers.BinarySearch(layer) >= 0 ? donor : this;

    private void ConfigureExperts(string path)
    {
        var config = new DenseConfig(this);
        if (config.ExpertCount == 0)
            throw new InvalidDataException("Expert maps require a Qwen3MoE base.");
        var map = ExpertMap.Read(path, config.Depth);
        donor = new Gguf(map.Donor);
        if (donor.Map != null || config != new DenseConfig(donor) || TensorCount != donor.TensorCount)
            throw new InvalidDataException("Incompatible expert donor architecture or dimensions.");

        // Compare the inputs actually used by QwenTokenizer. In particular,
        // a BOS ID can be absent when the tokenizer never inserts a BOS.
        foreach (var key in new[] { "tokens", "token_type", "merges", "eos_token_id", "padding_token_id" })
            CheckTokenizer(key);
        foreach (var key in new[] { "add_bos_token", "add_eos_token" })
            if (Get("tokenizer.ggml." + key, false) != donor.Get("tokenizer.ggml." + key, false))
                throw new InvalidDataException($"Donor tokenizer differs at {key}.");
        if (Get("tokenizer.ggml.add_bos_token", false))
            CheckTokenizer("bos_token_id");
        foreach (var (name, tensor) in tensors)
            donor.Validate(name, tensor.Shape);

        var plan = LayerPlan.Create(config.Depth);
        var cpu = new CpuOptions();
        config.WeightBytes(this, plan, cpu);
        config.WeightBytes(donor, plan, cpu);
        if (RoutingTrace.Create(this, config, plan).RouterDigest != RoutingTrace.Create(donor, config, plan).RouterDigest)
            throw new InvalidDataException("Donor router weights or expert ordering differ from the base.");

        VerifyDigest(map.BaseSha256, "base");
        donor.VerifyDigest(map.DonorSha256, "donor");
        Map = map;

        void CheckTokenizer(string key)
        {
            var name = "tokenizer.ggml." + key;
            metadata.TryGetValue(name, out var a);
            donor.metadata.TryGetValue(name, out var b);
            if (!System.Collections.StructuralComparisons.StructuralEqualityComparer.Equals(a, b))
                throw new InvalidDataException($"Donor tokenizer differs at {name}.");
        }
    }

    private void VerifyDigest(string expected, string role)
    {
        var input = reader.BaseStream;
        input.Position = 0;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var buffer = new byte[1024 * 1024];
        int n;
        while ((n = input.Read(buffer)) != 0)
            hash.AppendData(buffer, 0, n);
        if (Convert.ToHexStringLower(hash.GetHashAndReset()) != expected)
            throw new InvalidDataException($"The {role} GGUF does not match the expert map SHA-256.");
    }
}
