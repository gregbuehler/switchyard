using System.Diagnostics;

namespace Switchyard;

internal sealed partial class TransformerModel
{
    // The optional NextN block is outside the trunk's layer plan. Keep the
    // same embedding and output matrices unless the GGUF provides overrides.
    internal sealed class MtpHead
    {
        internal readonly TransformerModel Model;
        private readonly Layer layer;
        private readonly WeightMatrix fusion, head;
        private readonly WeightMatrix? tokenEmbedding;
        private readonly float[] embeddingNorm, hiddenNorm, headNorm;

        private sealed class Parameters
        {
            internal readonly VectorSpec EmbeddingNorm, HiddenNorm;
            internal readonly MatrixSpec Projection;
            internal readonly VectorSpec? HeadNorm;
            internal readonly MatrixSpec? Embedding, Output;

            internal Parameters(Gguf file)
            {
                var config = file.Config;
                if (file.ArchitectureId != "qwen35moe" || config.MtpDepth != 1 || file.Map != null || file.HasTensor("d2t"))
                    throw new NotSupportedException("MTP requires a complete qwen35moe GGUF with one full-vocabulary prediction layer.");
                var width = config.Width;
                string Name(string field) => $"blk.{config.Depth}.nextn.{field}.weight";
                EmbeddingNorm = new(Name("enorm"), width);
                HiddenNorm = new(Name("hnorm"), width);
                Projection = new(Name("eh_proj"), checked(2 * width), width);
                if (file.HasTensor(Name("embed_tokens")))
                    Embedding = new(Name("embed_tokens"), width, config.Embedding.Rows);
                if (file.HasTensor(Name("shared_head_norm")))
                    HeadNorm = new(Name("shared_head_norm"), width);
                if (file.HasTensor(Name("shared_head_head")))
                    Output = new(Name("shared_head_head"), width, config.Output.Rows);
            }
        }

        internal static long ProjectionBytes(Gguf file, CpuOptions cpu)
        {
            var p = new Parameters(file);
            return checked(p.EmbeddingNorm.Bytes(file) + p.HiddenNorm.Bytes(file) + p.Projection.Bytes(file, cpu.Packed) +
                (p.HeadNorm?.Bytes(file) ?? 0) + (p.Embedding?.Bytes(file, cpu.Packed) ?? 0) +
                (p.Output?.Bytes(file, cpu.Packed) ?? 0));
        }

        internal MtpHead(TransformerModel model, Gguf file)
        {
            var p = new Parameters(file);
            if (!model.hybrid || file.Config.Depth != model.layers.Length)
                throw new NotSupportedException("MTP requires the complete hybrid decoder.");
            Model = model;
            var interleave = model.Cpu.InterleaveRows;
            embeddingNorm = p.EmbeddingNorm.Load(file);
            hiddenNorm = p.HiddenNorm.Load(file);
            fusion = p.Projection.Load(file, model.Cpu.Packed, interleave);
            tokenEmbedding = p.Embedding?.Load(file, model.Cpu.Packed, interleave);
            headNorm = p.HeadNorm?.Load(file) ?? model.outputNorm;
            head = p.Output?.Load(file, model.Cpu.Packed, interleave) ?? model.output;
            layer = model.LoadLayer(file, file.Config.Depth, interleave, startFromBase: true);
        }

        internal sealed class Cursor
        {
            private readonly MtpHead weights;
            private readonly State state;
            private readonly KvHistory cache;
            private readonly CpuMatVec projection;
            private readonly float[] pair;
            private readonly Sampler greedy;
            private int end;
            internal Stopwatch Time { get; } = new();
            internal ReadOnlySpan<float> LastLogits => state.Logits;

            internal Cursor(MtpHead weights, int positions)
            {
                this.weights = weights;
                var model = weights.Model;
                state = new State(model, positions, prediction: true);
                cache = new KvHistory(new KvCache(positions, model.kvWidth, model.Cpu.KvPrecision, model.kvHeads));
                pair = new float[2 * model.width];
                projection = new CpuMatVec(model.Cpu, pair.Length, model.workers);
                greedy = new Sampler(Sampling.Greedy, model.Tokenizer.Count, []);
            }

            // Position p receives the known ID x[p] and the post-normalization
            // trunk hidden h[p-1]. The first prompt ID uses a zero hidden row.
            internal void Push(int token, float[] previous, int position, CancellationToken cancellation)
            {
                if (position != end)
                    throw new InvalidOperationException("MTP and target token positions disagree.");
                Time.Start();
                var model = weights.Model;
                model.Embed(state, token, position);
                weights.tokenEmbedding?.ReadRow(token, state.X);
                model.Normalize(state.X, weights.embeddingNorm, pair.AsSpan(0, model.width));
                model.Normalize(previous, weights.hiddenNorm, pair.AsSpan(model.width));
                projection.Multiply(pair, weights.fusion, state.X);
                model.RunLayers(state, position, 0, 1, cancellation, prediction: weights.layer, predictionCache: cache);
                end++;
                Time.Stop();
            }

            internal int Predict()
            {
                Time.Start();
                weights.Model.Normalize(state.X, weights.headNorm, state.X);
                state.MatVec.Multiply(state.X, weights.head, state.Logits);
                var id = greedy.Next(state.Logits);
                Time.Stop();
                return id;
            }
        }
    }

    public sealed partial class Session
    {
        internal MtpHead.Cursor PrefillMtp(MtpHead head, CancellationToken cancellation)
        {
            if (position != 0 || model != head.Model || !greedy || Turn != null)
                throw new InvalidOperationException("MTP requires a fresh raw greedy session on the same target.");
            cancellation.ThrowIfCancellationRequested();
            var positions = checked(PromptTokens + limit - 1);
            var cursor = new MtpHead.Cursor(head, positions);
            state = new State(model, positions, cancellation: cancellation);
            // Interleave prompt passes so even long prompts need only one
            // hidden row. The draft never sees a future generated ID.
            for (; position < PromptTokens; position++)
            {
                cursor.Push(prompt[position], state.X, position, cancellation);
                model.Forward(state, prompt[position], position, cancellation);
            }
            return cursor;
        }

        internal int ProposeMtp(MtpHead.Cursor cursor, CancellationToken cancellation)
        {
            cursor.Push(nextInput, state!.X, position, cancellation);
            return cursor.Predict();
        }

        internal void AdvanceMtp(MtpHead.Cursor cursor, int accepted, CancellationToken cancellation)
        {
            // The accepted proposal was an input to the second trunk row.
            // Prime its own draft KV before drafting from the bonus token.
            cursor.Push(accepted, pair!.Hidden, position - 1, cancellation);
        }

        // Reuse one checkpoint across all rounds. DeltaNet convolution history
        // and recurrent matrices must be restored. Dense KV is cursor-based.
        private sealed class Pair(State target, TransformerModel model)
        {
            public readonly DeltaNet.State?[] Backup = target.Recurrent.Select(r => r?.Owner.CreateState()).ToArray();
            public readonly float[] Hidden = new float[model.width];
            public readonly float[] Bonus = new float[model.Tokenizer.Count];
            public readonly CpuMatVec[] Products = [target.MatVec,
                new CpuMatVec(model.Cpu, model.width, model.workers)];
        }

        private Pair? pair;

        private int VerifyHybrid(ReadOnlySpan<int> proposals, List<int> tokens, CancellationToken cancellation)
        {
            if (proposals.IsEmpty)
            {
                tokens.Add(Decode(cancellation).Id);
                return 0;
            }
            if (proposals.Length != 1 || CompletionTokens == 0 || Remaining < 2 || FinishReason != null)
                throw new InvalidOperationException("Hybrid verification needs one proposal after the first token and room for a bonus.");
            var target = state!;
            pair ??= new Pair(target, model);
            model.Forward(target, nextInput, position, cancellation);
            target.X.CopyTo(pair.Hidden, 0);
            for (var i = 0; i < target.Recurrent.Length; i++)
                target.Recurrent[i]?.CopyTo(pair.Backup[i]!);

            // The recurrent trunk runs in causal order. Only the two large
            // target vocabulary projections can share one matrix pass here.
            model.Forward(target, proposals[0], position + 1, cancellation);
            pair.Products[0].Prepare(pair.Hidden, new CpuMatVec.Projection(model.output, target.Logits));
            pair.Products[1].Prepare(target.X, new CpuMatVec.Projection(model.output, pair.Bonus));
            CpuMatVec.ProjectBatch(pair.Products, 2);
            cancellation.ThrowIfCancellationRequested();
            var token = sampler.Next(target.Logits);
            var accepted = token == proposals[0];
            position++;
            Commit(token);
            tokens.Add(token);
            if (!accepted || FinishReason != null)
            {
                pair.Hidden.CopyTo(target.X, 0);
                for (var i = 0; i < target.Recurrent.Length; i++)
                    (target.Recurrent[i], pair.Backup[i]) = (pair.Backup[i], target.Recurrent[i]);
            }
            else
            {
                pair.Bonus.CopyTo(target.Logits, 0);
                token = sampler.Next(target.Logits);
                position++;
                Commit(token);
                tokens.Add(token);
            }
            return accepted ? 1 : 0;
        }
    }
}
