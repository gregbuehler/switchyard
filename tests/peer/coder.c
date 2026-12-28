// Offline reference generator for Qwen3-Coder and Granite MoE, linked only by hand
// against llama.cpp b13729 (CPU). See docs/benchmarks/correctness.md for reproduction.
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef GRANITE
enum { layers = 24, ranks = 8, steps = 16, top = 8 };
static const char * prompt =
    "<|start_of_role|>system<|end_of_role|>Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant.<|end_of_text|> "
    "<|start_of_role|>user<|end_of_role|>Write a function in C# to add 2 numbers.<|end_of_text|> "
    "<|start_of_role|>assistant<|end_of_role|>";
#else
enum { layers = 48, ranks = 8, steps = 8, top = 8 };
static const char * prompt = "<|im_start|>user\nWhat is 47 times 13 minus 18? Reply with one integer.<|im_end|>\n<|im_start|>assistant\n";
#endif
static int routes[layers][ranks];
static bool observed[layers];

static bool capture(struct ggml_tensor * t, bool ask, void * data) {
    (void)data;
    int layer;
    if (sscanf(t->name, "ffn_moe_topk-%d", &layer) != 1 || layer < 0 || layer >= layers)
        return !ask;
    if (ask) return true;
    if (t->type != GGML_TYPE_I32 || t->ne[0] != ranks || !t->data) return false;
    // The last position in this batch is the one producing the next logits.
    for (int i = 0; i < ranks; i++)
        memcpy(&routes[layer][i], (char *)t->data + (t->ne[1] - 1) * t->nb[1] + i * t->nb[0], 4);
    observed[layer] = true;
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 2) return 1;
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model || llama_model_n_layer(model) != layers) return 2;
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const int size = llama_vocab_n_tokens(vocab);
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval = capture;
    struct llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    llama_token tokens[512];
    int n = llama_tokenize(vocab, prompt, (int)strlen(prompt), tokens, 512, true, true);
    if (n <= 0) return 4;
    printf("{\"prompt\":[");
    for (int i = 0; i < n; i++) printf("%s%d", i ? "," : "", tokens[i]);
    printf("],\"steps\":[\n");
    for (int step = 0; step < steps; step++) {
        memset(observed, 0, sizeof(observed));
        struct llama_batch batch = { .n_tokens = n, .token = tokens };
        if (llama_decode(ctx, batch) != 0) return 5;
        const float * scores = llama_get_logits_ith(ctx, -1);
        if (!scores) return 6;
        printf("%s{\"experts\":[", step ? ",\n" : "");
        for (int l = 0; l < layers; l++) {
            if (!observed[l]) { fprintf(stderr, "Missing routes for layer %d\n", l); return 7; }
            printf("%s[", l ? "," : "");
            for (int k = 0; k < ranks; k++) printf("%s%d", k ? "," : "", routes[l][k]);
            printf("]");
        }
        int ids[top];
        printf("],\"ids\":[");
        for (int k = 0; k < top; k++) {
            int best = -1;
            for (int i = 0; i < size; i++) {
                if (!isfinite(scores[i])) return 8;
                if (best >= 0 && scores[i] <= scores[best]) continue;
                int j = 0;
                while (j < k && ids[j] != i) j++;
                if (j == k) best = i;
            }
            ids[k] = best;
            printf("%s%d", k ? "," : "", best);
        }
        printf("],\"logits\":[");
        for (int k = 0; k < top; k++) printf("%s%.9g", k ? "," : "", scores[ids[k]]);
        printf("]}");
        if (llama_vocab_is_eog(vocab, ids[0])) break;
        tokens[0] = ids[0];
        n = 1;
    }
    printf("\n]}\n");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
