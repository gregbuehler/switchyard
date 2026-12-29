using System.Text;

namespace Switchyard.Tests;

// One routed block, a byte-level tokenizer and three independent experts.
// Attention contributes zero. A, B and C select experts 0, 1 and 2 respectively.
internal static class MoeFixture
{
    internal sealed record KLayers(uint[] Types, float Router = 0.25f, int Eos = 258, float Head = 1, int Padding = 256);

    public static void Write(string path, bool packed = true, int active = 2, int expertWidth = 32,
        string[]? generated = null, int width = 32, string? floatProjection = null, KLayers? layers = null, bool attention = false, bool direct = false,
        string? chatTemplate = null, TransformerScales? granite = null, int? context = null,
        int heads = 1, int experts = 3, int extraTokens = 0)
    {
        if (layers != null)
            width = expertWidth = 256;
        var vocab = (generated == null ? 259 : 261 + generated.Length) + extraTokens;
        var tensors = new List<(string Name, int[] Shape, float[] Data, bool Packed)>();
        void Add(string name, int[] shape, float[] data) =>
            tensors.Add((name + ".weight", shape, data, packed && shape.Length >= 2 &&
                name != "blk.0.ffn_gate_inp" && name != $"blk.0.ffn_{floatProjection}_exps"));

        var embeddings = new float[width * vocab];
        var output = new float[width * vocab];
        for (var i = 0; i < 6; i++)
        {
            embeddings[('A' + i) * width + i % 3] = 1;
            output[('A' + i) * width + i] = layers?.Head ?? 1;
            if (floatProjection != null)
            {
                // Keep FP32 and rounded input values distinct in mixed tests.
                embeddings[('A' + i) * width + width - 1] = 0.25f;
                output[('A' + i) * width + width - 1 - i] = 0.5f;
            }
        }
        if (generated != null)
        {
            // After the chat template's final newline, use disjoint residual
            // channels to emit fixed pieces and EOS for protocol tests.
            embeddings['\n' * width + 6] = 1;
            for (var i = 0; i < generated.Length; i++)
            {
                output[(261 + i) * width + 6 + i] = 1;
                embeddings[(261 + i) * width + 7 + i] = 1;
            }
            output[258 * width + 6 + generated.Length] = 1;
        }
        Add("token_embd", [width, vocab], embeddings);
        Add("output", [width, vocab], output);
        foreach (var name in new[] { "output_norm", "blk.0.attn_norm", "blk.0.ffn_norm", "blk.0.attn_q_norm", "blk.0.attn_k_norm" })
            if (granite == null || name is not ("blk.0.attn_q_norm" or "blk.0.attn_k_norm"))
            {
                int size = name is "blk.0.attn_q_norm" or "blk.0.attn_k_norm" ? width / heads : width;
                Add(name, [size], Enumerable.Repeat(1f, size).ToArray());
            }
        foreach (var name in new[] { "attn_q", "attn_k", "attn_v", "attn_output" })
        {
            var matrix = new float[width * width];
            if (attention)
                for (var i = 0; i < width; i++)
                    matrix[i * width + i] = 0.25f;
            Add("blk.0." + name, [width, width], matrix);
        }

        var router = new float[width * experts];
        var gate = new float[width * width * experts];
        var up = new float[gate.Length];
        var down = new float[gate.Length];
        for (var id = 0; id < experts; id++)
        {
            router[id * width + id] = layers?.Router ?? 0.25f;
            var start = id * width * width;
            for (var input = 0; input < experts; input++)
            {
                gate[start + input] = (id + 1) * 0.25f;
                up[start + input] = (input + 1) * 0.25f;
            }
            down[start + (id + 3) * width] = 1;
            if (floatProjection != null)
            {
                // Include nonzero products in the last row partition as well.
                var row = width - 1 - id;
                gate[start + row * width + width - 1] = 0.5f;
                up[start + row * width + width - 1] = (id + 1) * 0.25f;
                down[start + row * width + row] = 0.75f;
            }
        }
        Add("blk.0.ffn_gate_inp", [width, experts], router);
        Add("blk.0.ffn_gate_exps", [width, width, experts], gate);
        Add("blk.0.ffn_up_exps", [width, width, experts], up);
        Add("blk.0.ffn_down_exps", [width, width, experts], down);

        // Independently assemble single-file K-quant controls for expert maps.
        var encoded = new Dictionary<string, WeightMatrix>();
        if (layers != null)
        {
            var block = tensors.Where(t => t.Name.StartsWith("blk.0.", StringComparison.Ordinal)).ToArray();
            for (var i = 1; i < layers.Types.Length; i++)
                foreach (var t in block)
                    tensors.Add((t.Name.Replace("blk.0.", $"blk.{i}."), t.Shape, t.Data, t.Packed));
            for (var i = 0; i < layers.Types.Length; i++)
            {
                var seed = i * 3;
                foreach (var projection in new[] { "gate", "up", "down" })
                    encoded[$"blk.{i}.ffn_{projection}_exps.weight"] =
                        CudaProbe.Matrix(layers.Types[i], width, width * experts, ++seed);
            }
        }

        using var writer = new BinaryWriter(File.Create(path));
        void Text(string value)
        {
            var bytes = Encoding.UTF8.GetBytes(value);
            writer.Write((long)bytes.Length);
            writer.Write(bytes);
        }
        void Field(string name, int type) { Text(name); writer.Write(type); }
        void UInt(string name, int value) { Field(name, 4); writer.Write(value); }
        writer.Write("GGUF"u8);
        writer.Write(3);
        writer.Write((long)tensors.Count);
        var arch = granite == null ? "qwen3moe" : "granitemoe";
        writer.Write((layers == null ? 22L : 24L) + (granite == null ? 0 : 3));
        if (layers != null) UInt("general.file_type", 15);
        Field("general.architecture", 8); Text(arch);
        UInt($"{arch}.context_length", context ?? (generated == null ? 256 : 4096));
        UInt($"{arch}.block_count", layers?.Types.Length ?? 1);
        UInt($"{arch}.embedding_length", width);
        UInt($"{arch}.feed_forward_length", granite != null ? expertWidth : width * 2);
        if (granite == null)
            UInt($"{arch}.expert_feed_forward_length", expertWidth);
        else
        {
            Field("granitemoe.embedding_scale", 6); writer.Write(granite.Embedding);
            Field("granitemoe.residual_scale", 6); writer.Write(granite.Residual);
            Field("granitemoe.logit_scale", 6); writer.Write(1f / granite.Logits);
            Field("granitemoe.attention.scale", 6); writer.Write(granite.Attention!.Value);
        }
        UInt($"{arch}.expert_count", experts);
        UInt($"{arch}.expert_used_count", active);
        UInt($"{arch}.attention.head_count", heads);
        UInt($"{arch}.attention.key_length", width / heads);
        UInt($"{arch}.attention.value_length", width / heads);
        Field($"{arch}.attention.layer_norm_rms_epsilon", 6); writer.Write(1f / width);
        Field("tokenizer.ggml.model", 8); Text("gpt2");
        Field("tokenizer.ggml.pre", 8); Text(granite == null ? "qwen2" : "refact");
        UInt("tokenizer.ggml.bos_token_id", 256);
        UInt("tokenizer.ggml.eos_token_id", layers?.Eos ?? 258);
        if (layers != null) UInt("tokenizer.ggml.padding_token_id", layers.Padding);
        Field("tokenizer.ggml.add_bos_token", 7); writer.Write(false);
        Field("tokenizer.ggml.tokens", 9); writer.Write(8); writer.Write((long)vocab);
        var extra = 256;
        for (var b = 0; b < 256; b++)
            Text(((char)(b is >= 33 and <= 126 or >= 161 and <= 172 or >= 174 ? b : extra++)).ToString());
        if (granite == null)
        {
            Text("<|endoftext|>"); Text("<|im_start|>"); Text("<|im_end|>");
        }
        else
        {
            Text("<|start_of_role|>"); Text("<|end_of_role|>"); Text("<|end_of_text|>");
        }
        if (generated != null)
        {
            Text("<think>"); Text("</think>");
            foreach (var piece in generated)
                Text(piece);
        }
        for (int i = 0; i < extraTokens; ++i)
            Text($"<|extra_{i}|>");
        Field("tokenizer.ggml.token_type", 9); writer.Write(5); writer.Write((long)vocab);
        for (var i = 0; i < vocab; i++)
            writer.Write(i < 256 ? 1 : 3);
        Field("tokenizer.ggml.merges", 9); writer.Write(8); writer.Write(0L);
        Field("tokenizer.chat_template", 8);
        Text(chatTemplate ?? (generated == null || direct ? "<|im_start|>user\n{{ content }}<|im_end|>\n<|im_start|>assistant\n" :
            """
            {{- "# Tools\n<tools>" }}
            {{- tool | tojson }}
            {{- "\n</tools>\n<tool_call></tool_call><|im_end|>\n" }}
            <tool_response><|im_start|>assistant enable_thinking <think></think>
            """));
        UInt("general.alignment", 32);

        long offset = 0;
        foreach (var tensor in tensors)
        {
            Text(tensor.Name);
            writer.Write(tensor.Shape.Length);
            foreach (var dimension in tensor.Shape)
                writer.Write((long)dimension);
            encoded.TryGetValue(tensor.Name, out var matrix);
            writer.Write(matrix?.Type ?? (tensor.Packed ? 8u : 0u));
            writer.Write(offset);
            offset += matrix != null ? matrix.RawBytes.Length : tensor.Packed ? tensor.Data.Length / 32 * 34 : tensor.Data.Length * 4;
            offset = (offset + 31) & ~31L;
        }
        foreach (var tensor in tensors)
        {
            while (writer.BaseStream.Position % 32 != 0)
                writer.Write((byte)0);
            if (encoded.TryGetValue(tensor.Name, out var matrix))
            {
                writer.Write(matrix.RawBytes);
                continue;
            }
            if (!tensor.Packed)
            {
                foreach (var value in tensor.Data)
                    writer.Write(value);
                continue;
            }
            for (var p = 0; p < tensor.Data.Length; p += 32)
            {
                writer.Write((Half)0.25f);
                for (var j = 0; j < 32; j++)
                    writer.Write((sbyte)(4 * tensor.Data[p + j]));
            }
        }
    }
}
