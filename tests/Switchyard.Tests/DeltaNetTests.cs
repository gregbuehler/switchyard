namespace Switchyard.Tests;

public class DeltaNetTests
{
    [Fact]
    public void ProjectedGgufLayerMatchesScalarSequenceAndSupportsRollback()
    {
        using var fixture = Qwen35Fixture.Create();
        using var file = new Gguf(fixture.Path);
        var config = file.Config;
        var cpu = new CpuOptions(threads: 1);
        using var workers = new CpuWorkers(cpu.Threads);
        var matVec = new CpuMatVec(cpu, config.Width, workers);
        var layer = new DeltaNet(file, config, 0, cpu, false);
        var state = layer.CreateState();
        var saved = layer.CreateState();
        var other = new DeltaNet(file, config, 0, cpu, false);
        Assert.Throws<ArgumentException>(() => state.CopyTo(other.CreateState()));

        const int width = 32, groups = 2, d = 8, heads = 4, taps = 4;
        const int inner = heads * d, channels = groups * d * 2 + inner;
        Assert.Equal((inner * d + taps * channels + inner + 2 * heads) * sizeof(float), DeltaNet.StateBytes(config));
        var history = new List<double[]>();
        var matrices = Enumerable.Range(0, heads).Select(_ => new double[d, d]).ToArray();
        var conv = file.ReadTensor("blk.0.ssm_conv1d.weight", taps, channels);
        var norm = file.ReadTensor("blk.0.ssm_norm.weight", d);
        var a = file.ReadTensor("blk.0.ssm_a", heads);
        var bias = file.ReadTensor("blk.0.ssm_dt.bias", heads);
        var random = new Random(734);
        var actual = new float[width];
        var replay = new float[width];
        for (var t = 0; t < 9; t++)
        {
            var input = RandomVector(random, width);
            var x = Doubles(input);
            history.Add(Project("attn_qkv", x, channels));
            var z = Project("attn_gate", x, inner);
            var alpha = Project("ssm_alpha", x, heads);
            var beta = Project("ssm_beta", x, heads);
            var combined = new double[channels];
            for (var c = 0; c < channels; c++)
            {
                double sum = 0;
                for (int lag = 0; lag <= t && lag < taps; lag++)
                    sum += history[t - lag][c] * conv[(c + 1) * taps - lag - 1];
                combined[c] = Silu(sum);
            }
            var result = new double[inner];
            for (var h = 0; h < heads; h++)
            {
                double[] Part(int index) => combined[(index * d)..((index + 1) * d)];
                var gated = Reference(matrices[h], Part(h % groups), Part(groups + h % groups),
                    Part(groups * 2 + h), z[(h * d)..((h + 1) * d)], norm, a[h],
                    alpha[h] + bias[h], beta[h], config.Epsilon);
                gated.CopyTo(result, h * d);
            }
            var expected = Project("ssm_out", result, width);
            state.CopyTo(saved);
            layer.Forward(state, input, actual, matVec);
            for (var i = 0; i < width; i++)
                Assert.InRange(Math.Abs(expected[i] - actual[i]), 0, 0.00001);
            saved.CopyTo(state);
            layer.Forward(state, input, replay, matVec);
            Assert.Equal(actual, replay);
        }

        double[] Project(string name, double[] vector, int rows)
        {
            var w = file.ReadTensor($"blk.0.{name}.weight", vector.Length, rows);
            return Enumerable.Range(0, rows).Select(r =>
                vector.Select((v, c) => w[r * vector.Length + c] * v).Sum()).ToArray();
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void CausalConvolutionRetainsRawSamplesInChronologicalOrder(int kernel)
    {
        const int width = 13;
        var random = new Random(43);
        var weights = RandomVector(random, width * kernel);
        var history = new float[width * (kernel - 1)];
        var inputs = new List<float[]>();
        for (var t = 0; t < 13; t++)
        {
            var input = RandomVector(random, width);
            inputs.Add(input);
            var output = input.ToArray();
            DeltaRule.Convolve(output, weights, history, kernel);
            for (var c = 0; c < width; c++)
            {
                double sum = 0;
                for (var lag = 0; lag <= t && lag < kernel; lag++)
                    sum += (double)inputs[t - lag][c] * weights[(c + 1) * kernel - 1 - lag];
                Assert.InRange(Math.Abs(Silu(sum) - output[c]), 0, 1e-6);
            }
        }
    }

    [Theory]
    [InlineData(7, 9)]
    [InlineData(8, 8)]
    [InlineData(128, 128)]
    public void RecurrentStepMatchesIndependentDoublePrecisionState(int keyWidth, int valueWidth)
    {
        var random = new Random(52);
        var memory = new float[valueWidth * keyWidth];
        var reference = new double[keyWidth, valueWidth];
        var norm = RandomVector(random, valueWidth);
        const float epsilon = 1e-6f, a = -0.6f;
        for (var t = 0; t < 24; t++)
        {
            var raw = RandomVector(random, keyWidth * 2);
            if (t == 0)
                Array.Clear(raw);
            var value = RandomVector(random, valueWidth);
            var gate = RandomVector(random, valueWidth);
            var alpha = t switch { 5 => 100f, 13 => -100f, _ => 0.3f - t * 0.1f };
            var beta = t switch { 7 => -100f, 17 => 100f, _ => -0.7f + t * 0.08f };
            var expected = Reference(reference, Doubles(raw[..keyWidth]), Doubles(raw[keyWidth..]),
                Doubles(value), Doubles(gate), norm, a, alpha, beta, epsilon);

            DeltaRule.NormalizeKeys(raw, 1, keyWidth, epsilon);
            DeltaRule.Update(raw.AsSpan(0, keyWidth), raw.AsSpan(keyWidth), value, gate, memory, norm,
                alpha, a, beta, epsilon);
            double max = 0;
            for (var j = 0; j < valueWidth; j++)
            {
                Assert.InRange(Math.Abs(expected[j] - gate[j]), 0, 0.00005);
                for (var i = 0; i < keyWidth; i++)
                    max = Math.Max(max, Math.Abs(reference[i, j] - memory[j * keyWidth + i]));
            }
            Assert.InRange(max, 0, 0.000005);
        }
    }

    // Independent scalar recurrence in [key, value] order, matching the
    // source model. The engine stores each row transposed for SIMD access.
    private static double[] Reference(double[,] memory, double[] q, double[] k, double[] v, double[] z,
        float[] norm, double a, double alpha, double beta, double epsilon)
    {
        double decay = Math.Exp(a * Math.Log(1 + Math.Exp(alpha)));
        double rate = 1 / (1 + Math.Exp(-beta));
        double qNorm = Math.Sqrt(q.Sum(x => x * x) + epsilon) * Math.Sqrt(q.Length);
        double kNorm = Math.Sqrt(k.Sum(x => x * x) + epsilon);
        var correction = new double[v.Length];
        var output = new double[v.Length];
        for (var j = 0; j < v.Length; j++)
        {
            double prediction = 0;
            for (var i = 0; i < k.Length; i++)
                prediction += memory[i, j] * decay * k[i] / kNorm;
            correction[j] = rate * (v[j] - prediction);
        }
        for (var i = 0; i < q.Length; i++)
            for (var j = 0; j < v.Length; j++)
            {
                memory[i, j] = memory[i, j] * decay + k[i] / kNorm * correction[j];
                output[j] += memory[i, j] * q[i] / qNorm;
            }
        double rms = Math.Sqrt(output.Average(x => x * x) + epsilon);
        return output.Select((x, i) => x / rms * norm[i] * Silu(z[i])).ToArray();
    }

    private static double Silu(double x) => x / (1 + Math.Exp(-x));
    private static double[] Doubles(float[] x) => Array.ConvertAll(x, value => (double)value);
    private static float[] RandomVector(Random random, int size) =>
        Enumerable.Range(0, size).Select(_ => random.NextSingle() * 2 - 1).ToArray();
}
