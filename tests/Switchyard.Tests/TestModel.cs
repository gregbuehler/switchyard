using System.Text;

namespace Switchyard.Tests;

// One identity block. BOS predicts A, A predicts B, B predicts EOS and C repeats.
// Write GGUF so the tests cover loading, tokenization and the real CPU path offline.
internal static class TestModel
{
    public static TransformerModel Load(bool truncate = false, CpuOptions? cpu = null, int? mismatch = null)
    {
        var path = Path.GetTempFileName();
        try
        {
            using (var output = File.Create(path))
            {
                Write(output, mismatch);
                if (truncate)
                    output.SetLength(output.Length - 1);
            }
            using var file = new Gguf(path);
            return new TransformerModel(file, cpu: cpu);
        }
        finally
        {
            File.Delete(path);
        }
    }

    internal static void Write(Stream output, int? mismatch = null, string architecture = "llama", string query = "attn_q")
    {
        using var writer = new BinaryWriter(output, Encoding.UTF8, leaveOpen: true);
        void Text(string value)
        {
            var bytes = Encoding.UTF8.GetBytes(value);
            writer.Write((long)bytes.Length);
            writer.Write(bytes);
        }
        void Field(string key, int type) { Text(key); writer.Write(type); }
        void UInt(string key, int value) { Field(key, 4); writer.Write(value); }

        const int width = 4, vocab = 262;
        var embedding = new float[width * vocab];
        var head = new float[width * vocab];
        embedding[1 * width] = embedding[259 * width + 1] = embedding[260 * width + 2] = embedding[261 * width + 3] = 1;
        head[259 * width] = head[260 * width + 1] = head[2 * width + 2] = head[261 * width + 3] = 1;
        if (mismatch is int index)
            head[261 * width + index] = 2;
        var norm = new float[] { 1, 1, 1, 1 };
        var tensors = new Dictionary<string, float[]>
        {
            ["token_embd.weight"] = embedding,
            ["output.weight"] = head,
            ["output_norm.weight"] = norm,
            ["blk.0.attn_norm.weight"] = norm,
            ["blk.0.ffn_norm.weight"] = norm
        };
        foreach (var name in new[] { query, "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down" })
            tensors[$"blk.0.{name}.weight"] = new float[width * width];

        writer.Write("GGUF"u8);
        writer.Write(3);
        writer.Write((long)tensors.Count);
        writer.Write(15L);
        UInt("general.alignment", 16);
        Field("general.architecture", 8); Text(architecture);
        UInt($"{architecture}.context_length", 128);
        UInt($"{architecture}.block_count", 1);
        UInt($"{architecture}.embedding_length", width);
        UInt($"{architecture}.feed_forward_length", width);
        UInt($"{architecture}.attention.head_count", 1);
        Field($"{architecture}.attention.layer_norm_rms_epsilon", 6); writer.Write(1e-5f);
        Field("tokenizer.ggml.model", 8); Text("llama");
        UInt("tokenizer.ggml.bos_token_id", 1);
        UInt("tokenizer.ggml.eos_token_id", 2);
        Field("tokenizer.ggml.add_space_prefix", 7); writer.Write(false);
        Field("tokenizer.ggml.tokens", 9); writer.Write(8); writer.Write((long)vocab);
        Text("<unk>"); Text("<s>"); Text("</s>");
        for (var i = 0; i < 256; i++)
            Text($"<0x{i:X2}>");
        Text("A"); Text("B"); Text("C");
        Field("tokenizer.ggml.scores", 9); writer.Write(6); writer.Write((long)vocab);
        writer.Write(new byte[vocab * sizeof(float)]);
        Field("tokenizer.ggml.token_type", 9); writer.Write(5); writer.Write((long)vocab);
        for (var i = 0; i < vocab; i++)
            writer.Write(i < 3 ? 3 : i < 259 ? 6 : 1);

        long offset = 0;
        foreach (var (name, data) in tensors)
        {
            Text(name);
            writer.Write(data.Length == width ? 1 : 2);
            writer.Write((long)width);
            if (data.Length != width)
                writer.Write((long)data.Length / width);
            writer.Write(0);
            writer.Write(offset);
            offset += data.Length * sizeof(float);
        }
        while (output.Position % 16 != 0)
            writer.Write((byte)0);
        foreach (var data in tensors.Values)
            foreach (var value in data)
                writer.Write(value);
    }
}
