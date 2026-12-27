using Microsoft.Win32.SafeHandles;
using System.Runtime.InteropServices;
using System.Text;

namespace Switchyard;

// A benchmark-only GPU boundary. The model retains one copy of the projection
// in a Metal buffer. Each call transfers one input and reads the full logits.
internal sealed class MetalOutput : SafeHandleZeroOrMinusOneIsInvalid
{
    private const string Library = "switchyard_metal";
    private readonly byte[] message = new byte[1024];
    private readonly int columns, rows;
    private readonly bool quantized;
    public string Device { get; }
    public long WeightBytes { get; }

    public MetalOutput(int columns, int rows, int rowGroup, byte[] data, bool quantized) : base(true)
    {
        if (!OperatingSystem.IsMacOS() || RuntimeInformation.ProcessArchitecture != Architecture.Arm64)
            throw new NotSupportedException("--metal-output requires native Apple silicon macOS.");
        if (columns <= 0 || columns % WeightMatrix.Block != 0 || rows <= 0 ||
            rowGroup is not (1 or WeightMatrix.NeonRows) || rows % rowGroup != 0 ||
            data.Length != checked(columns / WeightMatrix.Block * WeightMatrix.BlockBytes * rows))
            throw new ArgumentException("Invalid packed output matrix.");

        this.columns = columns;
        this.rows = rows;
        this.quantized = quantized;
        WeightBytes = data.LongLength;
        using var stream = typeof(MetalOutput).Assembly.GetManifestResourceStream("Switchyard.Output.metal")
            ?? throw new NotSupportedException("Missing Metal projection shader.");
        using var reader = new StreamReader(stream);
        try
        {
            SetHandle(sy_create(reader.ReadToEnd(), data, columns, rows, rowGroup, quantized ? 1 : 0, message));
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException or BadImageFormatException)
        {
            throw new NotSupportedException("Build the Apple silicon bridge with dotnet build -c Release -p:EnableMetal=true.", e);
        }
        if (IsInvalid)
            throw new NotSupportedException(Message());
        Device = Message();
    }

    public void Multiply(float[] input, sbyte[] codes, float[] scales, float[] logits)
    {
        if (input.Length != columns || logits.Length != rows ||
            quantized && (codes.Length < columns || scales.Length < columns / WeightMatrix.Block))
            throw new ArgumentException("Invalid Metal projection dimensions.");

        // The input and readback buffers are shared by every call on this model.
        lock (message)
        {
            if (sy_project(this, input, codes, scales, logits, message) == 0)
                throw new IOException(Message());
        }
    }

    private string Message() => Encoding.UTF8.GetString(message.AsSpan(0, Array.IndexOf(message, (byte)0)));

    protected override bool ReleaseHandle()
    {
        sy_release(handle);
        return true;
    }

    [DllImport(Library)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.AssemblyDirectory)]
    private static extern IntPtr sy_create([MarshalAs(UnmanagedType.LPUTF8Str)] string source,
        byte[] data, int columns, int rows, int rowGroup, int quantized, [Out] byte[] message);

    [DllImport(Library)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.AssemblyDirectory)]
    private static extern int sy_project(MetalOutput handle, float[] input, sbyte[] codes,
        float[] scales, [Out] float[] logits, [Out] byte[] message);

    [DllImport(Library)]
    [DefaultDllImportSearchPaths(DllImportSearchPath.AssemblyDirectory)]
    private static extern void sy_release(IntPtr handle);
}
