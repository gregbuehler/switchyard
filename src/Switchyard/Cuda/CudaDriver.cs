using System.Runtime.InteropServices;

namespace Switchyard;

// The optional backend needs the NVIDIA driver only. The driver JITs our embedded PTX.
internal static unsafe class CudaDriver
{
    private const string Library = "switchyard-cuda-driver";

    static CudaDriver()
    {
        NativeLibrary.SetDllImportResolver(typeof(CudaDriver).Assembly, (name, _, _) =>
            name != Library ? 0 : NativeLibrary.Load(OperatingSystem.IsWindows()
                ? Path.Combine(Environment.SystemDirectory, "nvcuda.dll") : "libcuda.so.1"));
    }

    internal static void Check(int status, [System.Runtime.CompilerServices.CallerArgumentExpression(nameof(status))] string? call = null)
    {
        if (status == 0)
            return;
        var detail = cuGetErrorString(status, out var message) == 0 ? Marshal.PtrToStringAnsi(message) : null;
        throw new NotSupportedException($"CUDA {call?.Split('(')[0]} failed ({status}) {detail}");
    }

    [DllImport(Library)] internal static extern int cuInit(uint flags);
    [DllImport(Library)] internal static extern int cuDeviceGet(out int device, int ordinal);
    [DllImport(Library)] internal static extern int cuDeviceGetName(byte* name, int length, int device);
    [DllImport(Library)] internal static extern int cuDevicePrimaryCtxRetain(out nint context, int device);
    [DllImport(Library)] internal static extern int cuDevicePrimaryCtxRelease_v2(int device);
    [DllImport(Library)] internal static extern int cuCtxSynchronize();
    [DllImport(Library)] internal static extern int cuCtxPushCurrent_v2(nint context);
    [DllImport(Library)] internal static extern int cuCtxPopCurrent_v2(out nint context);
    [DllImport(Library)] internal static extern int cuModuleLoadData(out nint module, byte* image);
    [DllImport(Library)] internal static extern int cuModuleUnload(nint module);
    [DllImport(Library)] internal static extern int cuModuleGetFunction(out nint function, nint module, string name);
    [DllImport(Library)] internal static extern int cuMemGetInfo_v2(out nuint free, out nuint total);
    [DllImport(Library)] internal static extern int cuMemAlloc_v2(out ulong ptr, nuint bytes);
    [DllImport(Library)] internal static extern int cuMemFree_v2(ulong ptr);
    [DllImport(Library)] internal static extern int cuMemAllocHost_v2(out nint ptr, nuint bytes);
    [DllImport(Library)] internal static extern int cuMemHostGetDevicePointer_v2(out ulong ptr, nint host, uint flags);
    [DllImport(Library)] internal static extern int cuMemFreeHost(nint ptr);
    [DllImport(Library)] internal static extern int cuMemcpyHtoD_v2(ulong dst, byte* src, nuint bytes);
    [DllImport(Library)] internal static extern int cuMemcpyHtoDAsync_v2(ulong dst, nint src, nuint bytes, nint stream);
    [DllImport(Library)] internal static extern int cuMemcpyDtoHAsync_v2(nint dst, ulong src, nuint bytes, nint stream);
    [DllImport(Library)] internal static extern int cuStreamCreate(out nint stream, uint flags);
    [DllImport(Library)] internal static extern int cuStreamDestroy_v2(nint stream);
    [DllImport(Library)] internal static extern int cuStreamQuery(nint stream);
    [DllImport(Library)] internal static extern int cuStreamWaitEvent(nint stream, nint handle, uint flags);
    [DllImport(Library)] internal static extern int cuStreamSynchronize(nint stream);
    [DllImport(Library)]
    internal static extern int cuLaunchKernel(nint function, uint gx, uint gy, uint gz,
        uint bx, uint by, uint bz, uint sharedBytes, nint stream, void** args, void** extra);
    [DllImport(Library)] internal static extern int cuEventCreate(out nint handle, uint flags);
    [DllImport(Library)] internal static extern int cuEventSynchronize(nint handle);
    [DllImport(Library)] internal static extern int cuEventRecord(nint handle, nint stream);
    [DllImport(Library)] internal static extern int cuEventElapsedTime(out float ms, nint start, nint stop);
    [DllImport(Library)] internal static extern int cuEventDestroy_v2(nint handle);
    [DllImport(Library)] internal static extern int cuStreamBeginCapture_v2(nint stream, int mode);
    [DllImport(Library)] internal static extern int cuStreamEndCapture(nint stream, out nint graph);
    [DllImport(Library)] internal static extern int cuGraphInstantiateWithFlags(out nint exec, nint graph, ulong flags);
    [DllImport(Library)] internal static extern int cuGraphLaunch(nint exec, nint stream);
    [DllImport(Library)] internal static extern int cuGraphDestroy(nint graph);
    [DllImport(Library)] internal static extern int cuGraphExecDestroy(nint exec);
    [DllImport(Library)] private static extern int cuGetErrorString(int status, out nint message);
}
