using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Switchyard;

internal sealed record TuningDevice(int Ordinal, long Budget, string Placement, bool Graphs);

internal sealed record TuningKey(int Version, Guid Build, string ModelSha256, string Cpu, int Processors,
    string Platform, string Runtime, string Kernel, TuningDevice? Device)
{
    public const int CurrentVersion = 2;
    // The compiled module includes the CPU kernels and the embedded CUDA PTX.
    public static Guid CurrentBuild => typeof(TransformerModel).Module.ModuleVersionId;

    public static TuningKey Create(string path, CudaOptions? cuda)
    {
        if (cuda != null && (cuda.WeightLimit is null or <= 0 || cuda.KvTokens != 0 ||
            cuda.Placement is not (CudaPlacement.RoundRobin or CudaPlacement.Contiguous)))
            throw new ArgumentException("Tuning requires static CUDA placement, a fixed weight cap and host KV.");
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read,
            bufferSize: 1024 * 1024, FileOptions.SequentialScan);
        var model = Convert.ToHexStringLower(SHA256.HashData(stream));
        var device = cuda == null ? null : new TuningDevice(cuda.Device, cuda.WeightLimit!.Value,
            CudaPlacementPlanner.Name(cuda.Placement), cuda.Graphs);
        return new TuningKey(CurrentVersion, CurrentBuild, model, Processor(), Environment.ProcessorCount,
            $"{RuntimeInformation.OSDescription} {RuntimeInformation.ProcessArchitecture}",
            RuntimeInformation.FrameworkDescription,
            $"{CpuOptions.Native} FMA={Fma.IsSupported} DP={Dp.IsSupported}", device);
    }

    [DllImport("libSystem.dylib", EntryPoint = "sysctlbyname")]
    private static extern int Sysctl(string key, [Out] byte[] value, ref nuint length, nint input, nuint inputLength);

    private static string Processor()
    {
        if (X86Base.IsSupported && (uint)X86Base.CpuId(unchecked((int)0x80000000), 0).Eax >= 0x80000004)
        {
            Span<int> name = stackalloc int[12];
            for (var i = 0; i < name.Length; i += 4)
                (name[i], name[i + 1], name[i + 2], name[i + 3]) =
                    X86Base.CpuId(unchecked((int)0x80000002) + i / 4, 0);
            return Encoding.ASCII.GetString(MemoryMarshal.AsBytes(name)).Trim(' ', '\0');
        }
        if (OperatingSystem.IsMacOS())
        {
            var name = new byte[256];
            nuint length = (nuint)name.Length;
            if (Sysctl("machdep.cpu.brand_string", name, ref length, 0, 0) == 0)
                return Encoding.UTF8.GetString(name).TrimEnd('\0');
        }
        if (OperatingSystem.IsLinux() && File.Exists("/proc/cpuinfo"))
        {
            var fields = File.ReadLines("/proc/cpuinfo").TakeWhile(line => line.Length != 0)
                .Where(line => line.Split(':')[0].Trim() is "model name" or "CPU implementer" or "CPU part");
            var description = string.Join(" ", fields);
            if (description.Length != 0)
                return description;
        }
        return Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER") ?? RuntimeInformation.ProcessArchitecture.ToString();
    }
}

internal sealed record TuningTrial(int Threads, int BatchSize, bool Quantize,
    double FirstMs, double TotalMs, bool Matched);

// For the fixed model, build and static ordering in the key, a change in
// selected groups also changes resident bytes. Free memory itself can vary.
internal sealed record TuningResidency(string Device, long WeightBytes, long WorkspaceBytes,
    int Projections, int Experts)
{
    public void RequireMatch(TuningResidency actual)
    {
        if (Device != actual.Device)
            throw new InvalidDataException("Tuning profile names a different GPU. Run tune on this device.");
        if (this != actual)
            throw new InvalidDataException("CUDA residency differs from the tuning run. Restore available memory or run tune again.");
    }
}

internal sealed record TuningProfile(TuningKey Key, TuningResidency? Residency, int Runs, int PromptTokens,
    int OutputTokens, TuningTrial[] Trials)
{
    private static readonly JsonSerializerOptions Json = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        AllowDuplicateProperties = false,
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow,
        RespectNullableAnnotations = true,
        RespectRequiredConstructorParameters = true,
        WriteIndented = true
    };

    public CpuOptions Select(bool quantize)
    {
        var winner = Trials.Where(t => t.Matched && t.Quantize == quantize).MinBy(t => t.TotalMs)
            ?? throw new InvalidDataException(quantize
                ? "No measured Q8 trial matched the FP32 output. Use --tuned without --activations q8."
                : "No matching FP32 trial. Run tune again.");
        return new CpuOptions(threads: winner.Threads, quantize: quantize, batchSize: winner.BatchSize);
    }

    private void Validate(TuningKey expected)
    {
        if (Key != expected || Key.Version != TuningKey.CurrentVersion || Key.Build != TuningKey.CurrentBuild)
            throw new InvalidDataException("Tuning profile does not match this build, model or hardware.");
        if ((Key.Device == null) != (Residency == null) || Residency is { } gpu &&
            (string.IsNullOrWhiteSpace(gpu.Device) || gpu.WeightBytes <= 0 || gpu.WeightBytes > Key.Device!.Budget ||
            gpu.WeightBytes % 256 != 0 || gpu.WorkspaceBytes <= 0 || gpu.Projections <= 0 ||
            gpu.Experts < 0 || gpu.Experts > gpu.Projections / 3))
            throw new InvalidDataException("Invalid CUDA residency in tuning profile.");
        if (Runs is < 1 or > 1000 || PromptTokens <= 0 || OutputTokens <= 0 || Trials.Length is 0 or > 64)
            throw new InvalidDataException("Invalid tuning sample counts.");

        var unique = new HashSet<(int, int, bool)>();
        foreach (var t in Trials)
        {
            if (t == null || !unique.Add((t.Threads, t.BatchSize, t.Quantize)) ||
                t.Threads <= 0 || t.Threads > Key.Processors || t.BatchSize is not (8 or 32 or 64 or 128) ||
                t.BatchSize == 128 && PromptTokens <= 64 ||
                Key.Device != null && t.BatchSize != CpuOptions.DefaultBatchSize ||
                !double.IsFinite(t.FirstMs) || !double.IsFinite(t.TotalMs) || t.FirstMs <= 0 || t.TotalMs < t.FirstMs)
                throw new InvalidDataException("Invalid tuning trial.");
        }
        var reference = new CpuOptions();
        if (!Trials.Any(t => t.Matched && !t.Quantize && t.Threads == reference.Threads && t.BatchSize == reference.BatchSize))
            throw new InvalidDataException("The FP32 baseline did not reproduce its greedy output.");
    }

    internal static string Location(string directory, TuningKey key)
    {
        var id = Convert.ToHexStringLower(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(key)));
        return Path.Combine(directory, id + ".json");
    }

    public static TuningProfile Load(string directory, TuningKey key)
    {
        var path = Location(directory, key);
        if (!File.Exists(path))
            throw new FileNotFoundException("No matching tuning profile. Run switchyard tune with the same build, model and hardware settings.");
        using var input = File.OpenRead(path);
        if (input.Length > 65536)
            throw new InvalidDataException("Tuning profile is too large.");
        var profile = JsonSerializer.Deserialize<TuningProfile>(input, Json) ??
            throw new InvalidDataException("Empty tuning profile.");
        profile.Validate(key);
        return profile;
    }

    public string Save(string directory)
    {
        Validate(Key);
        Directory.CreateDirectory(directory);
        var path = Location(directory, Key);
        var temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            using (var output = new FileStream(temporary, FileMode.CreateNew, FileAccess.Write, FileShare.None))
                JsonSerializer.Serialize(output, this, Json);
            File.Move(temporary, path, overwrite: true);
        }
        finally
        {
            File.Delete(temporary);
        }
        return path;
    }
}
