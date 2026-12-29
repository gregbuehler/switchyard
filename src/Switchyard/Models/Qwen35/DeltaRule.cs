using System.Numerics;
using System.Runtime.InteropServices;

namespace Switchyard;

internal static class DeltaRule
{
    // GGUF stores the depthwise FIR taps from oldest to newest for each
    // channel. Save raw projection samples before the in-place SiLU.
    internal static void Convolve(Span<float> channels, ReadOnlySpan<float> weights,
        Span<float> history, int kernel)
    {
        for (int i = 0; i < channels.Length; i++)
        {
            var samples = history.Slice(i * (kernel - 1), kernel - 1);
            var taps = weights.Slice(i * kernel, kernel);
            var sample = channels[i];
            var sum = 0f;
            for (int j = 0; j < samples.Length; j++)
            {
                sum += samples[j] * taps[j];
                samples[j] = j + 1 < samples.Length ? samples[j + 1] : sample;
            }
            channels[i] = Silu(sum + sample * taps[^1]);
        }
    }

    // Normalization is L2 over each Q and K head, with epsilon under the root.
    internal static void NormalizeKeys(Span<float> qkv, int groups, int width, float epsilon)
    {
        for (var h = 0; h < groups * 2; h++)
        {
            var head = qkv.Slice(h * width, width);
            var scale = 1f / MathF.Sqrt(Energy(head) + epsilon);
            for (int i = 0; i < head.Length; i++)
                head[i] *= scale;
        }
    }

    // Each row of the transposed state is one value channel. Its key dot
    // predicts the value from the decayed memory. Correct that prediction
    // before reading back the updated row with this token's query.
    internal static void Update(ReadOnlySpan<float> query, ReadOnlySpan<float> key, Span<float> value,
        Span<float> gate, Span<float> memory, ReadOnlySpan<float> norm,
        float alpha, float a, float beta, float epsilon)
    {
        // The GGUF ssm_a tensor already stores -exp(A_log).
        float softplus = MathF.Max(alpha, 0) + float.LogP1(MathF.Exp(-MathF.Abs(alpha)));
        float decay = MathF.Exp(a * softplus);
        float rate = 1f / (1f + MathF.Exp(-beta));
        float scale = 1f / MathF.Sqrt(query.Length);
        var q = MemoryMarshal.Cast<float, Vector<float>>(query);
        var k = MemoryMarshal.Cast<float, Vector<float>>(key);
        int tail = q.Length * Vector<float>.Count;

        for (int j = 0; j < value.Length; j++)
        {
            var row = memory.Slice(j * query.Length, query.Length);
            var vectors = MemoryMarshal.Cast<float, Vector<float>>(row);
            var dot = Vector<float>.Zero;
            for (int i = 0; i < vectors.Length; i++)
            {
                var previous = vectors[i] * decay;
                vectors[i] = previous;
                dot += previous * k[i];
            }
            float prediction = Vector.Sum(dot);
            for (int i = tail; i < row.Length; i++)
            {
                row[i] *= decay;
                prediction += row[i] * key[i];
            }

            float delta = (value[j] - prediction) * rate;
            dot = Vector<float>.Zero;
            for (int i = 0; i < vectors.Length; i++)
            {
                var updated = vectors[i] + k[i] * delta;
                vectors[i] = updated;
                dot += updated * q[i];
            }
            float read = Vector.Sum(dot);
            for (int i = tail; i < row.Length; i++)
            {
                row[i] += key[i] * delta;
                read += row[i] * query[i];
            }
            value[j] = read * scale;
        }

        // Per-value-head RMS normalization followed by the separate Z gate.
        float inv = 1f / MathF.Sqrt(Energy(value) / value.Length + epsilon);
        for (int i = 0; i < value.Length; i++)
            gate[i] = value[i] * inv * norm[i] * Silu(gate[i]);
    }

    private static float Energy(ReadOnlySpan<float> head)
    {
        var vectors = MemoryMarshal.Cast<float, Vector<float>>(head);
        var sum = Vector<float>.Zero;
        foreach (var vector in vectors)
            sum += vector * vector;
        float energy = Vector.Sum(sum);
        for (var i = vectors.Length * Vector<float>.Count; i < head.Length; i++)
            energy += head[i] * head[i];
        return energy;
    }

    private static float Silu(float x) => x / (1 + MathF.Exp(-x));
}
