using System.Buffers.Binary;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Xunit.Abstractions;

namespace Switchyard.Tests;

// Opt in explicitly. A full Q6_K sweep allocates 630 MiB of weights.
public class CpuBandwidthTests(ITestOutputHelper log)
{
    private const string Variable = "SWITCHYARD_BENCH_CPU_THREADS";
    private const int Rows = 768, Width = 2048, Matrices = 3;

    public sealed class BandwidthTheoryAttribute : TheoryAttribute
    {
        public BandwidthTheoryAttribute()
        {
            if (Environment.GetEnvironmentVariable(Variable) == null)
                Skip = $"Set {Variable} to the desired worker count for the bandwidth probe.";
        }
    }

    [BandwidthTheory]
    [InlineData(12u)]
    [InlineData(14u)]
    public void CompareRepeatedAndStreamingWeights(uint type)
    {
        var options = new CpuOptions(threads: int.Parse(Environment.GetEnvironmentVariable(Variable)!), quantize: true);
        using var team = new CpuWorkers(options.Threads);
        var random = new Random(11);
        var stride = Width / KQuant.Block * KQuant.BlockBytes(type);
        var weights = new byte[512][];
        for (var i = 0; i < weights.Length; i++)
        {
            var data = weights[i] = new byte[Rows * stride];
            random.NextBytes(data);
            for (var p = 0; p < data.Length; p += KQuant.BlockBytes(type))
            {
                var scale = (Half)(random.NextSingle() / 1024);
                BinaryPrimitives.WriteHalfLittleEndian(data.AsSpan(p + KQuant.ScaleOffset(type)), scale);
                if (type == 12)
                    BinaryPrimitives.WriteHalfLittleEndian(data.AsSpan(p + 2), (Half)(random.NextSingle() / 1024));
            }
        }

        var input = new float[Width];
        var codes = new sbyte[Width];
        random.NextBytes(MemoryMarshal.AsBytes(codes.AsSpan()));
        var scales = new float[Width / WeightMatrix.Block];
        Array.Fill(scales, 0.03f);
        var sums = new int[scales.Length];
        KQuant.SumCodes(codes, sums);
        var result = new float[Matrices * Rows];
        var checks = new ulong[team.Count * 16];
        var offset = 0;
        var live = Matrices;
        var multiply = true;

        void Project(int worker)
        {
            var first = Rows * worker / team.Count;
            var rows = Rows * (worker + 1) / team.Count - first;
            var accumulator = Vector256<byte>.Zero;
            for (var i = 0; i < Matrices; i++)
            {
                var data = weights[(offset + i) % live].AsSpan(first * stride, rows * stride);
                if (multiply)
                    KQuant.Multiply(type, options.Kernel, data, input, codes, scales,
                        result.AsSpan(i * Rows + first, rows), sums);
                else
                    accumulator ^= ReadLines(data);
            }
            checks[worker * 16] = Vector256.Sum(accumulator.AsUInt64());
        }

        Action<int> project = Project;
        team.Run(project);
        var reference = new float[Rows];
        KQuant.Multiply(type, CpuKernel.Scalar, weights[0], input, codes, scales, reference);
        Assert.Equal(reference, result[..Rows]);

        // Rotate the four cases to distribute frequency and load changes.
        const int repeats = 240, warmups = 4;
        var samples = Enumerable.Range(0, 4).Select(_ => new double[9]).ToArray();
        for (var round = 0; round < warmups + samples[0].Length; round++)
            for (var k = 0; k < samples.Length; k++)
            {
                var mode = (round + k) % samples.Length;
                live = mode < 2 ? Matrices : weights.Length;
                multiply = (mode & 1) != 0;
                var start = Stopwatch.GetTimestamp();
                for (var i = 0; i < repeats; i++)
                {
                    offset = (offset + Matrices) % live;
                    team.Run(project);
                }
                if (round >= warmups)
                    samples[mode][round - warmups] = Stopwatch.GetElapsedTime(start).TotalMicroseconds / repeats;
            }

        log.WriteLine($"{options.Kernel}, {team.Count} workers, {Matrices} × {Rows} × {Width}, GGML type {type}");
        for (var mode = 0; mode < samples.Length; mode++)
        {
            var micros = samples[mode].Order().ElementAt(samples[mode].Length / 2);
            var rate = Matrices * Rows * stride / (micros * 1000);
            log.WriteLine($"{(mode < 2 ? "Repeated" : "Streaming")} {((mode & 1) == 0 ? "read" : "multiply")}" +
                $" {micros:F2} µs, {rate:F2} effective GB/s");
        }
        GC.KeepAlive(checks);
    }

    // Touch each 64-byte interval. Account for worker slices ending partway
    // through an interval without reading beyond the last assigned row.
    private static Vector256<byte> ReadLines(ReadOnlySpan<byte> data)
    {
        var value = Vector256<byte>.Zero;
        ref var start = ref MemoryMarshal.GetReference(data);
        var i = 0;
        for (; i <= data.Length - 256; i += 256)
        {
            var a = Vector256.LoadUnsafe(ref start, (nuint)i);
            var b = Vector256.LoadUnsafe(ref start, (nuint)i + 64);
            var c = Vector256.LoadUnsafe(ref start, (nuint)i + 128);
            var d = Vector256.LoadUnsafe(ref start, (nuint)i + 192);
            value ^= a ^ b ^ c ^ d;
        }
        for (; i < data.Length; i += 64)
            value ^= Vector256.LoadUnsafe(ref start, (nuint)Math.Min(i, data.Length - Vector256<byte>.Count));
        return value;
    }
}
