using System.Numerics;
using System.Runtime.InteropServices;

namespace Switchyard;

internal sealed partial class TransformerModel
{
    private const int HistoryTile = 4;

    internal const int AttentionBlock = 128;

    internal static int ScoreCapacity(int positions, bool tiled) =>
        tiled ? Math.Min(positions, AttentionBlock) : positions;

    // One or two adjacent queries against the same KV head. The current token
    // always comes from FP32 projection scratch, including on replay.
    internal static void AttendGroup(KvHistory cache, int head, int position, ReadOnlySpan<float> query,
        ReadOnlySpan<float> currentKey, ReadOnlySpan<float> currentValue, Span<float> output,
        Span<float> scores, Span<float> history, float? attentionScale = null, bool tiled = false)
    {
        var width = currentKey.Length;
        var scale = attentionScale ?? 1 / MathF.Sqrt(width);
        var paired = query.Length == 2 * width;
        var length = position + 1;
        var block = ScoreCapacity(length, tiled);
        var online = block < length;
        var first = new OnlineSoftmax();
        var second = new OnlineSoftmax();
        output.Clear();

        for (var offset = 0; offset < length; offset += block)
        {
            var count = Math.Min(block, length - offset);
            var past = Math.Min(count, position - offset);
            var a = scores[..count];
            var b = paired ? scores.Slice(count, count) : default;
            // Page boundaries split storage only. Keep softmax and its
            // reduction order over the whole logical attention block.
            var keys = cache.Read(offset, count);
            var values = keys;
            int at = 0;
            while (keys.Next(out var page, out var start, out var size))
            {
                ScoreKeys(page, page.HeadOffset(head) + start * width, Math.Min(size, past - at),
                    query, currentKey, scale, a.Slice(at, size), paired ? b.Slice(at, size) : default, history);
                at += size;
            }

            if (online)
            {
                first.Update(a, output[..width]);
                if (paired)
                    second.Update(b, output[width..]);
            }
            else
            {
                // Keep the original reduction order for the default path
                // and for short sequences fitting in one block.
                Softmax(a);
                if (paired)
                    Softmax(b);
            }
            at = 0;
            while (values.Next(out var page, out var start, out var size))
            {
                AddValues(page, page.HeadOffset(head) + start * width, Math.Min(size, past - at),
                    output, currentValue, a.Slice(at, size), paired ? b.Slice(at, size) : default, history);
                at += size;
            }
        }
        if (online)
        {
            Divide(output[..width], first.Mass);
            if (paired)
                Divide(output[width..], second.Mass);
        }
    }

    private static void ScoreKeys(KvCache cache, int start, int past, ReadOnlySpan<float> query,
        ReadOnlySpan<float> currentKey, float scale, Span<float> a, Span<float> b, Span<float> history)
    {
        var width = currentKey.Length;
        var tiles = !b.IsEmpty && width % Vector<float>.Count == 0 ? past / HistoryTile * HistoryTile : 0;
        for (var t = 0; t < tiles; t += HistoryTile)
        {
            var keys = cache.ReadKey(start + t * width, history);
            ScoreTile(query, keys, scale, a[t..], b[t..]);
        }
        for (var t = tiles; t < a.Length; t++)
        {
            var key = t == past ? currentKey : cache.ReadKey(start + t * width, history[..width]);
            a[t] = Dot(query[..width], key) * scale;
            if (!b.IsEmpty)
                b[t] = Dot(query[width..], key) * scale;
        }
    }

    private static void AddValues(KvCache cache, int start, int past, Span<float> output,
        ReadOnlySpan<float> currentValue, ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> history)
    {
        var width = currentValue.Length;
        var tiles = !b.IsEmpty && width % Vector<float>.Count == 0 ? past / HistoryTile * HistoryTile : 0;
        for (var t = 0; t < tiles; t += HistoryTile)
        {
            var values = cache.ReadValue(start + t * width, history);
            AccumulateTile(output, values, a[t..], b[t..]);
        }
        for (var t = tiles; t < a.Length; t++)
        {
            var value = t == past ? currentValue : cache.ReadValue(start + t * width, history[..width]);
            Accumulate(output[..width], value, a[t]);
            if (!b.IsEmpty)
                Accumulate(output[width..], value, b[t]);
        }
    }

    private struct OnlineSoftmax
    {
        private float peak;
        public float Mass { get; private set; }

        // The accumulator holds the unnormalized weighted sum relative to
        // peak. A larger peak changes units for both numerator and denominator.
        public void Update(Span<float> scores, Span<float> output)
        {
            var maximum = ScoreMaximum(scores);
            if (Mass == 0)
                peak = maximum;
            else if (maximum > peak)
            {
                var factor = MathF.Exp(peak - maximum);
                Scale(output, factor);
                Mass *= factor;
                peak = maximum;
            }
            Mass += Exponentiate(scores, peak);
        }
    }

    private static void Softmax(Span<float> scores)
    {
        var total = Exponentiate(scores, ScoreMaximum(scores));
        Divide(scores, total);
    }

    private static float ScoreMaximum(ReadOnlySpan<float> scores)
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
        return max;
    }

    private static float Exponentiate(Span<float> scores, float max)
    {
        var total = 0f;
        for (var i = 0; i < scores.Length; i++)
        {
            scores[i] = MathF.Exp(scores[i] - max);
            total += scores[i];
        }
        return total;
    }

    private static void Divide(Span<float> scores, float total)
    {
        var blocks = MemoryMarshal.Cast<float, Vector<float>>(scores);
        var end = blocks.Length * Vector<float>.Count;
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
