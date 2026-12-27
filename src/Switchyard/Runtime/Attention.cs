using System.Numerics;
using System.Runtime.InteropServices;

namespace Switchyard;

internal sealed partial class TransformerModel
{
    private const int HistoryTile = 4;

    // One or two adjacent queries against the same KV head. The current token
    // always comes from projection scratch, including on a replay or FP16 cache.
    internal static void AttendGroup(KvCache cache, int head, int position, ReadOnlySpan<float> query,
        ReadOnlySpan<float> currentKey, ReadOnlySpan<float> currentValue, Span<float> output,
        Span<float> scores, Span<float> history)
    {
        var width = currentKey.Length;
        var start = cache.HeadOffset(head);
        var scale = 1 / MathF.Sqrt(width);
        var paired = query.Length == 2 * width;
        var a = scores[..(position + 1)];
        var b = scores[(position + 1)..];
        var tiles = paired ? position / HistoryTile * HistoryTile : 0;
        var single = history[..width];

        for (var t = 0; t < tiles; t += HistoryTile)
        {
            var keys = cache.ReadKey(start + t * width, history);
            ScoreTile(query, keys, scale, a[t..], b[t..]);
        }
        for (var t = tiles; t <= position; t++)
        {
            var key = t == position ? currentKey : cache.ReadKey(start + t * width, single);
            a[t] = Dot(query[..width], key) * scale;
            if (paired)
                b[t] = Dot(query[width..], key) * scale;
        }

        Softmax(a);
        if (paired)
            Softmax(b);

        output.Clear();
        for (var t = 0; t < tiles; t += HistoryTile)
        {
            var values = cache.ReadValue(start + t * width, history);
            AccumulateTile(output, values, a[t..], b[t..]);
        }
        for (var t = tiles; t <= position; t++)
        {
            var value = t == position ? currentValue : cache.ReadValue(start + t * width, single);
            Accumulate(output[..width], value, a[t]);
            if (paired)
                Accumulate(output[width..], value, b[t]);
        }
    }

    private static void Softmax(Span<float> scores)
    {
        var blocks = MemoryMarshal.Cast<float, Vector<float>>(scores);
        var end = blocks.Length * Vector<float>.Count;
        var max = scores[^1];
        if (!blocks.IsEmpty)
        {
            var peaks = blocks[0];
            for (var i = 1; i < blocks.Length; i++)
                peaks = Vector.Max(peaks, blocks[i]);
            for (var i = 0; i < Vector<float>.Count; i++)
                max = MathF.Max(max, peaks[i]);
        }
        for (var i = end; i < scores.Length - 1; i++)
            max = MathF.Max(max, scores[i]);
        var total = 0f;
        for (var i = 0; i < scores.Length; i++)
        {
            scores[i] = MathF.Exp(scores[i] - max);
            total += scores[i];
        }
        // Keep the exponential sum in its original order and divide by
        // the total directly, preserving FP32 rounding for every score.
        for (var i = 0; i < blocks.Length; i++)
            blocks[i] /= total;
        for (var i = end; i < scores.Length; i++)
            scores[i] /= total;
    }

    // Eight independent dot products. Keep the same vector lanes and the
    // same order of additions as Dot. Pairing requires complete vectors.
    private static void ScoreTile(ReadOnlySpan<float> query, ReadOnlySpan<float> keys,
        float scale, Span<float> a, Span<float> b)
    {
        var q = MemoryMarshal.Cast<float, Vector<float>>(query);
        var k = MemoryMarshal.Cast<float, Vector<float>>(keys);
        var n = q.Length / 2;
        var a0 = Vector<float>.Zero;
        var a1 = a0;
        var a2 = a0;
        var a3 = a0;
        var b0 = a0;
        var b1 = a0;
        var b2 = a0;
        var b3 = a0;
        for (var i = 0; i < n; i++)
        {
            var x = q[i];
            var y = q[i + n];
            var k0 = k[i];
            var k1 = k[i + n];
            var k2 = k[i + 2 * n];
            var k3 = k[i + 3 * n];
            a0 += x * k0;
            a1 += x * k1;
            a2 += x * k2;
            a3 += x * k3;
            b0 += y * k0;
            b1 += y * k1;
            b2 += y * k2;
            b3 += y * k3;
        }
        a[0] = Vector.Sum(a0) * scale;
        a[1] = Vector.Sum(a1) * scale;
        a[2] = Vector.Sum(a2) * scale;
        a[3] = Vector.Sum(a3) * scale;
        b[0] = Vector.Sum(b0) * scale;
        b[1] = Vector.Sum(b1) * scale;
        b[2] = Vector.Sum(b2) * scale;
        b[3] = Vector.Sum(b3) * scale;
    }

    // Reuse each value vector across queries and update the output only
    // once per four positions. Visit the positions in chronological order.
    private static void AccumulateTile(Span<float> output, ReadOnlySpan<float> values,
        ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        var result = MemoryMarshal.Cast<float, Vector<float>>(output);
        var v = MemoryMarshal.Cast<float, Vector<float>>(values);
        var n = result.Length / 2;
        var a0 = a[0];
        var a1 = a[1];
        var a2 = a[2];
        var a3 = a[3];
        var b0 = b[0];
        var b1 = b[1];
        var b2 = b[2];
        var b3 = b[3];
        for (var i = 0; i < n; i++)
        {
            var v0 = v[i];
            var v1 = v[i + n];
            var v2 = v[i + 2 * n];
            var v3 = v[i + 3 * n];
            result[i] = result[i] + v0 * a0 + v1 * a1 + v2 * a2 + v3 * a3;
            result[i + n] = result[i + n] + v0 * b0 + v1 * b1 + v2 * b2 + v3 * b3;
        }
    }

    private static void Accumulate(Span<float> result, ReadOnlySpan<float> value, float probability)
    {
        var i = 0;
        for (; i <= result.Length - Vector<float>.Count; i += Vector<float>.Count)
        {
            var sum = new Vector<float>(result[i..]) + new Vector<float>(value[i..]) * probability;
            sum.CopyTo(result[i..]);
        }
        for (; i < result.Length; i++)
            result[i] += probability * value[i];
    }
}
