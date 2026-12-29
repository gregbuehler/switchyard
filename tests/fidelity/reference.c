// Standalone CPU oracle for llama.cpp b13729. No dependency in Switchyard.
// Layout is little-endian. Each row predicts the next token of the supplied text.
#include "llama.h"
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>

enum { batch_size = 128 };
static int layers, ranks, scoring;
static int32_t *routes;
static FILE *out;

static void require(int ok, const char *message) {
    if (!ok) { fprintf(stderr, "reference: %s\n", message); exit(1); }
}

static void write_all(const void *data, size_t bytes) {
    require(fwrite(data, 1, bytes, out) == bytes, "write failed");
}

static bool observe(struct ggml_tensor *t, bool ask, void *opaque) {
    (void)opaque;
    int layer;
    if (!scoring || !ranks || sscanf(t->name, "ffn_moe_topk-%d", &layer) != 1)
        return !ask;
    if (ask) return true;
    require(layer >= 0 && layer < layers && t->type == GGML_TYPE_I32 &&
            t->ne[0] == ranks && t->ne[1] == scoring && t->data, "unexpected route tensor");
    for (int i = 0; i < scoring; ++i)
        for (int j = 0; j < ranks; ++j)
            memcpy(routes + (i * layers + layer) * ranks + j,
                   (char *)t->data + i * t->nb[1] + j * t->nb[0], sizeof(int32_t));
    return true;
}

static int number(const char *s) {
    char *end;
    long v = strtol(s, &end, 10);
    require(*s && !*end && v >= 0 && v <= INT_MAX, "invalid integer");
    return (int)v;
}

int main(int argc, char **argv) {
    require(argc >= 8, "MODEL SHA256 TEXT OUT EXPERTS_USED ROWS START [START ...]");
    require(strlen(argv[2]) == 64, "expected GGUF SHA-256");
    ranks = number(argv[5]);
    int count = number(argv[6]), windows = argc - 7, end = 0;
    require(count > 0 && ranks <= 256, "invalid row or rank count");
    for (int w = 0; w < windows; ++w) {
        int start = number(argv[7 + w]);
        require(start >= end && start < INT_MAX - count, "overlapping or oversized windows");
        end = start + count;
    }

    FILE *input = fopen(argv[3], "rb");
    require(input && !fseek(input, 0, SEEK_END), "cannot open corpus");
    long bytes = ftell(input);
    require(bytes > 0 && bytes <= 16 * 1024 * 1024, "expected 1 byte to 16 MiB of UTF-8 text");
    rewind(input);
    char *text = malloc(bytes);
    require(text && fread(text, 1, bytes, input) == (size_t)bytes, "cannot read corpus");
    fclose(input);

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    require(model != NULL, "cannot load model");
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int size = llama_vocab_n_tokens(vocab);
    layers = llama_model_n_layer(model);
    require(layers > 0 && layers <= 1024, "invalid layer count");
    int n = -llama_tokenize(vocab, text, bytes, NULL, 0, true, true);
    require(n > end, "not enough corpus tokens for final target");
    llama_token *ids = malloc((size_t)n * sizeof(*ids));
    require(ids && llama_tokenize(vocab, text, bytes, ids, n, true, true) == n, "tokenization failed");
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = end;
    cp.n_batch = cp.n_ubatch = batch_size;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (ranks) {
        routes = malloc(batch_size * layers * ranks * sizeof(int32_t));
        require(routes != NULL, "cannot allocate routes");
        cp.cb_eval = observe;
    }
    struct llama_context *ctx = llama_init_from_model(model, cp);
    require(ctx != NULL, "cannot initialize CPU context");
    out = fopen(argv[4], "wbx");
    require(out != NULL, "output must be a new file");
    write_all("SYF1", 4);
    write_all(argv[2], 64);
    int32_t header[] = {size, layers, ranks, (int32_t)bytes, n, windows, count};
    write_all(header, sizeof(header));
    write_all(text, bytes);
    write_all(ids, (size_t)n * sizeof(*ids));
    int pos = 0;
    for (int w = 0; w < windows; ++w) {
        int32_t start = number(argv[7 + w]);
        write_all(&start, sizeof(start));
        while (pos < start + count) {
            int chunk = (pos < start ? start : start + count) - pos;
            if (chunk > batch_size) chunk = batch_size;
            scoring = pos >= start ? chunk : 0;
            int8_t mask[batch_size];
            memset(mask, scoring ? 1 : 0, chunk);
            if (scoring && ranks) memset(routes, 0xff, chunk * layers * ranks * sizeof(int32_t));
            struct llama_batch batch = {.n_tokens = chunk, .token = ids + pos, .logits = mask};
            require(llama_decode(ctx, batch) == 0, "decode failed");
            for (int i = 0; i < scoring; ++i) {
                const float *logits = llama_get_logits_ith(ctx, i);
                require(logits != NULL, "missing logits");
                if (ranks) {
                    int32_t *row = routes + i * layers * ranks;
                    for (int j = 0; j < layers * ranks; ++j) require(row[j] >= 0, "missing route");
                    write_all(row, layers * ranks * sizeof(int32_t));
                }
                for (int j = 0; j < size; ++j) require(isfinite(logits[j]), "non-finite logit");
                write_all(logits, (size_t)size * sizeof(float));
            }
            pos += chunk;
            if (scoring || pos % 1024 == 0) fprintf(stderr, "Processed %d / %d\n", pos, end);
        }
    }
    require(!fclose(out), "could not finalize output");
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    free(ids);
    free(routes);
    free(text);
}
