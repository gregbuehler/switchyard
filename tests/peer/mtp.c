// Offline reference for MtpTests.NativePredictionIdsAndLogitsMatchIndependentCpuPeer.
// Run from the repository root with a CPU build of llama.cpp a7309679.
// Set LLAMA to the source tree and LIB to the directory of its shared libraries.
//
// tmp="$(mktemp -d)"
// dotnet new console -o "$tmp/export" --framework net10.0
// cp tests/Switchyard.Tests/Qwen35Fixture.cs "$tmp/export/"
// echo 'using var f = Switchyard.Tests.Qwen35Fixture.Create(mtp: true); File.Copy(f.Path, args[0]);' > "$tmp/export/Program.cs"
// dotnet run --project "$tmp/export" -- "$tmp/tiny.gguf"
// cc -O2 -I"$LLAMA/include" -I"$LLAMA/ggml/include" tests/peer/mtp.c -L"$LIB" -Wl,-rpath,"$LIB" -lllama -lggml -lggml-base -o "$tmp/mtp"
// "$tmp/mtp" "$tmp/tiny.gguf"
//
// The target sequence starts at position 2. The first MTP proposal fed by
// a generated token is at position 3. Inputs use the previous target hidden
// row even when the prediction misses. This makes every position checkable.
#include "llama.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { width = 32, vocab = 261 };

static int step(struct llama_context * ctx, int id, int pos, const float * prev) {
    struct llama_batch_ext * batch = llama_batch_ext_init(ctx);
    int row = llama_batch_ext_add_token(batch, 0, id);
    if (row < 0 || !llama_batch_ext_set_pos(batch, row, &pos) ||
        !llama_batch_ext_set_output_logits(batch, row, true))
        exit(4);
    if (prev && !llama_batch_ext_set_embd_state(batch, row, (struct llama_embd){prev, 1, width}))
        exit(5);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
        exit(6);
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits)
        exit(7);
    int top = 0;
    for (int i = 0; i < vocab; i++) {
        if (!isfinite(logits[i]))
            exit(8);
        if (logits[i] > logits[top])
            top = i;
    }
    printf(",%d,%.9g", top, logits[top]);
    llama_batch_ext_free(batch);
    return top;
}

int main(int argc, char ** argv) {
    if (argc != 2)
        return 1;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mtp = true;
    struct llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model || llama_model_n_layer_nextn(model) != 1 || llama_model_n_embd_nextn(model) != width ||
        llama_vocab_n_tokens(llama_model_get_vocab(model)) != vocab)
        return 2;

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context * target = llama_init_from_model(model, cp);
    cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    struct llama_context * mtp = llama_init_from_model(model, cp);
    if (!target || !mtp)
        return 3;
    llama_set_embeddings_nextn(target, true, false);

    puts("position,input,draft,draft_logit,target,target_logit");
    float prev[width] = {0};
    int id = 0;
    for (int pos = 0; pos < 50; pos++) {
        if (pos < 3)
            id = "ABC"[pos];
        printf("%d,%d", pos, id);
        step(mtp, id, pos, prev);
        id = step(target, id, pos, NULL);
        puts("");
        const float * hidden = llama_get_embeddings_nextn(target);
        if (!hidden)
            return 9;
        memcpy(prev, hidden, sizeof(prev));
    }
    llama_free(mtp);
    llama_free(target);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
