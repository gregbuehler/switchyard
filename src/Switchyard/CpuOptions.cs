using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace Switchyard;

internal enum CpuKernel { Auto, Scalar, Neon, Avx2 }

internal sealed record CpuOptions
{
    public CpuKernel Kernel { get; }
    public int Threads { get; }
    public bool Packed { get; }
    public bool Quantize { get; }
    public bool HalfCache { get; }
    public bool InterleaveRows => Packed && BitConverter.IsLittleEndian && Kernel == CpuKernel.Neon &&
        (!Quantize || Dp.IsSupported);

    public CpuOptions(CpuKernel kernel = CpuKernel.Auto, int? threads = null, bool packed = true,
        bool quantize = false, bool halfCache = false)
    {
        Kernel = kernel == CpuKernel.Auto ? Native : kernel;
        if (Kernel != CpuKernel.Scalar && Kernel != Native)
            throw new NotSupportedException($"The {kernel} kernel is unavailable on this CPU/runtime.");
        if (threads is <= 0 || threads > Environment.ProcessorCount)
            throw new ArgumentException($"Use 1 to {Environment.ProcessorCount} CPU threads.");
        if (quantize && !packed)
            throw new ArgumentException("Q8 activations require packed Q8_0 weights.");
        Threads = threads ?? Math.Min(Environment.ProcessorCount, 4);
        Packed = packed;
        Quantize = quantize;
        HalfCache = halfCache;
    }

    public static CpuKernel Native => Avx2.IsSupported ? CpuKernel.Avx2 :
        AdvSimd.Arm64.IsSupported ? CpuKernel.Neon : CpuKernel.Scalar;

    public override string ToString()
    {
        var activations = !Quantize ? "FP32" :
            Kernel == CpuKernel.Neon && !Dp.IsSupported ? "Q8 (scalar dot)" : "Q8";
        return $"{Kernel} · {Threads} {(Threads == 1 ? "thread" : "threads")} · " +
            $"{(Packed ? "packed" : "FP32")} weights · {activations} activations · " +
            $"{(HalfCache ? "FP16" : "FP32")} KV";
    }
}
