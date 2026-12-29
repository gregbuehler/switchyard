using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Switchyard;

internal enum CpuKernel { Auto, Scalar, Neon, Avx2 }
internal enum KvPrecision { Float32, Float16, Q8 }

internal sealed record CpuOptions
{
    public const int DefaultBatchSize = 32;
    public CpuKernel Kernel { get; }
    public int Threads { get; }
    public bool Packed { get; }
    public bool Quantize { get; }
    public KvPrecision KvPrecision { get; }
    public bool TiledAttention { get; }
    public int BatchSize { get; }
    public bool InterleaveRows => Packed && BitConverter.IsLittleEndian && Kernel == CpuKernel.Neon &&
        (!Quantize || Dp.IsSupported);

    public CpuOptions(CpuKernel kernel = CpuKernel.Auto, int? threads = null, bool packed = true,
        bool quantize = false, KvPrecision kvPrecision = KvPrecision.Float32, int batchSize = DefaultBatchSize,
        bool tiledAttention = false)
    {
        Kernel = kernel == CpuKernel.Auto ? Native : kernel;
        if (Kernel != CpuKernel.Scalar && Kernel != Native)
            throw new NotSupportedException($"The {kernel} kernel is unavailable on this CPU/runtime.");
        if (threads is <= 0 || threads > Environment.ProcessorCount)
            throw new ArgumentException($"Use 1 to {Environment.ProcessorCount} CPU threads.");
        if (quantize && !packed)
            throw new ArgumentException("Q8 activations require packed quantized weights.");
        if (batchSize is < 1 or > 512)
            throw new ArgumentException("Use a prefill batch size between 1 and 512 tokens.");
        Threads = threads ?? Math.Min(Environment.ProcessorCount, 4);
        Packed = packed;
        Quantize = quantize;
        if (!Enum.IsDefined(kvPrecision))
            throw new ArgumentException("Invalid KV cache precision.");
        KvPrecision = kvPrecision;
        TiledAttention = tiledAttention;
        BatchSize = batchSize;
    }

    public static CpuKernel Native => Avx2.IsSupported ? CpuKernel.Avx2 :
        AdvSimd.Arm64.IsSupported ? CpuKernel.Neon : CpuKernel.Scalar;

    public override string ToString()
    {
        var activations = !Quantize ? "FP32" :
            Kernel == CpuKernel.Neon && !Dp.IsSupported ? "Q8 (scalar dot)" : "Q8";
        var cache = KvPrecision switch { KvPrecision.Float16 => "FP16", KvPrecision.Q8 => "Q8", _ => "FP32" };
        return $"{Kernel} · {Threads} {(Threads == 1 ? "thread" : "threads")} · " +
            $"{(Packed ? "packed" : "FP32")} weights · {activations} activations · " +
            $"{cache} KV · batch {BatchSize}" + (TiledAttention ? " · tiled attention" : "");
    }
}
