using System.Text;

namespace Switchyard.Tests;

// A byte-level text model with a recurrent block, a full GQA block and an
// optional NEXTN head. Every projection is active, including both FFN paths.
internal sealed class Qwen35Fixture : IDisposable
{
    public string Path { get; } = System.IO.Path.GetTempFileName();
    public long TrunkBytes { get; private set; }
    public long TotalBytes { get; private set; }

    public static Qwen35Fixture Create(bool mtp = false, int rotary = 8, int interval = 2)
    {
        var fixture = new Qwen35Fixture();
        try
        {
            fixture.Write(mtp, rotary, interval);
            return fixture;
        }
        catch
        {
            fixture.Dispose();
            throw;
        }
    }

    public void Dispose() => File.Delete(Path);

    private void Write(bool mtp, int rotary, int interval)
    {
        const int width = 32, hidden = 16, shared = 24, experts = 3, head = 16, vocab = 261;
        const int groups = 2, rank = 4, state = 8, inner = rank * state, conv = 4;
        const int channels = 2 * groups * state + inner;
        var tensors = new List<(string Name, int[] Shape, float[] Data)>();
        var random = new Random(763);
        float[] Add(string name, int[] shape, float? constant = null)
        {
            var data = new float[shape.Aggregate(1, (x, y) => x * y)];
            for (int i = 0; i < data.Length; i++)
                data[i] = constant ?? (random.NextSingle() - 0.5f) * 0.36f;
            tensors.Add((name, shape, data));
            return data;
        }

        Add("token_embd.weight", [width, vocab]);
        Add("output_norm.weight", [width], 1f);
        var output = Add("output.weight", [width, vocab]);
        // Keep greedy samples readable and avoid accidental EOS.
        output.AsSpan(0, 'A' * width).Clear();
        output.AsSpan(('Z' + 1) * width).Clear();
        for (int id = 0; id < (mtp ? 3 : 2); id++)
        {
            string prefix = $"blk.{id}.";
            void Matrix(string part, params int[] shape) => Add(prefix + part + ".weight", shape);
            void Norm(string part, int size = width) => Add(prefix + part + ".weight", [size], 1f);

            Norm("attn_norm");
            if (id == 0)
            {
                Matrix("attn_qkv", width, channels);
                Matrix("attn_gate", width, inner);
                Matrix("ssm_alpha", width, rank);
                Matrix("ssm_beta", width, rank);
                Add(prefix + "ssm_a", [rank], -0.75f);
                Add(prefix + "ssm_dt.bias", [rank], -0.25f);
                Matrix("ssm_conv1d", conv, channels);
                Norm("ssm_norm", state);
                Matrix("ssm_out", inner, width);
            }
            else
            {
                Matrix("attn_q", width, 4 * head);
                Matrix("attn_k", width, head);
                Matrix("attn_v", width, head);
                Norm("attn_q_norm", head);
                Norm("attn_k_norm", head);
                Matrix("attn_output", 2 * head, width);
            }
            Norm("post_attention_norm");
            Matrix("ffn_gate_inp", width, experts);
            Matrix("ffn_gate_exps", width, hidden, experts);
            Matrix("ffn_up_exps", width, hidden, experts);
            Matrix("ffn_down_exps", hidden, width, experts);
            Matrix("ffn_gate_inp_shexp", width);
            Matrix("ffn_gate_shexp", width, shared);
            Matrix("ffn_up_shexp", width, shared);
            Matrix("ffn_down_shexp", shared, width);
            if (id == 1)
                TrunkBytes = tensors.Sum(t => (long)t.Data.Length * sizeof(float));
            if (id == 2)
            {
                Matrix("nextn.eh_proj", 2 * width, width);
                Norm("nextn.enorm");
                Norm("nextn.hnorm");
                Norm("nextn.shared_head_norm");
            }
        }

        TotalBytes = tensors.Sum(t => (long)t.Data.Length * sizeof(float));
        var extra = 256;
        var tokens = Enumerable.Range(0, 256).Select(b =>
            ((char)(b is >= 33 and <= 126 or >= 161 and <= 172 or >= 174 ? b : extra++)).ToString())
            .Concat(["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]).ToArray();
        var metadata = new Dictionary<string, object>
        {
            ["general.architecture"] = "qwen35moe",
            ["qwen35moe.block_count"] = mtp ? 3 : 2,
            ["qwen35moe.context_length"] = 1024,
            ["qwen35moe.embedding_length"] = width,
            ["qwen35moe.attention.head_count"] = 2,
            ["qwen35moe.attention.head_count_kv"] = 1,
            ["qwen35moe.attention.key_length"] = head,
            ["qwen35moe.attention.value_length"] = head,
            ["qwen35moe.attention.layer_norm_rms_epsilon"] = 1e-6f,
            ["qwen35moe.full_attention_interval"] = interval,
            ["qwen35moe.rope.dimension_count"] = rotary,
            ["qwen35moe.rope.dimension_sections"] = new int[] { 1, 1, 2, 0 },
            ["qwen35moe.rope.freq_base"] = 10000000f,
            ["qwen35moe.expert_count"] = experts,
            ["qwen35moe.expert_used_count"] = 2,
            ["qwen35moe.expert_feed_forward_length"] = hidden,
            ["qwen35moe.expert_shared_feed_forward_length"] = shared,
            ["qwen35moe.ssm.conv_kernel"] = conv,
            ["qwen35moe.ssm.state_size"] = state,
            ["qwen35moe.ssm.group_count"] = groups,
            ["qwen35moe.ssm.time_step_rank"] = rank,
            ["qwen35moe.ssm.inner_size"] = inner,
            ["tokenizer.ggml.model"] = "gpt2",
            ["tokenizer.ggml.pre"] = "qwen35",
            ["tokenizer.ggml.bos_token_id"] = 256,
            ["tokenizer.ggml.eos_token_id"] = 258,
            ["tokenizer.ggml.add_bos_token"] = false,
            ["tokenizer.ggml.tokens"] = tokens,
            ["tokenizer.ggml.token_type"] = Enumerable.Range(0, vocab).Select(i => i < 256 ? 1 : 3).ToArray(),
            ["tokenizer.ggml.merges"] = Array.Empty<string>(),
            ["tokenizer.chat_template"] = "enable_thinking <|im_start|>assistant <think>\\n</think>"
        };
        if (mtp)
            metadata.Add("qwen35moe.nextn_predict_layers", 1);

        using var writer = new BinaryWriter(File.Create(Path));
        void Text(string value)
        {
            var bytes = Encoding.UTF8.GetBytes(value);
            writer.Write((long)bytes.Length);
            writer.Write(bytes);
        }
        writer.Write("GGUF"u8);
        writer.Write(3);
        writer.Write((long)tensors.Count);
        writer.Write((long)metadata.Count);
        foreach (var (name, value) in metadata)
        {
            Text(name);
            switch (value)
            {
                case int n: writer.Write(4); writer.Write(n); break;
                case float f: writer.Write(6); writer.Write(f); break;
                case bool b: writer.Write(7); writer.Write(b); break;
                case string s: writer.Write(8); Text(s); break;
                case string[] ss:
                    writer.Write(9); writer.Write(8); writer.Write((long)ss.Length);
                    foreach (var item in ss)
                        Text(item);
                    break;
                case int[] numbers:
                    writer.Write(9); writer.Write(5); writer.Write((long)numbers.Length);
                    foreach (var item in numbers)
                        writer.Write(item);
                    break;
                default: throw new InvalidOperationException();
            }
        }
        long offset = 0;
        foreach (var (name, shape, data) in tensors)
        {
            Text(name);
            writer.Write(shape.Length);
            foreach (var n in shape)
                writer.Write((long)n);
            writer.Write(0);
            writer.Write(offset);
            offset = (offset + data.Length * sizeof(float) + 31) & ~31L;
        }
        foreach (var (_, _, data) in tensors)
        {
            while (writer.BaseStream.Position % 32 != 0)
                writer.Write((byte)0);
            foreach (var x in data)
                writer.Write(x);
        }
    }
}
