#pragma once

// IEEE binary16, round to nearest with ties to even. Keep subnormals and
// match the (Half) conversion in KvCache.Commit. All arithmetic stays FP32.
struct HalfKv {
    unsigned short bits;

    __device__ __forceinline__ void operator=(float value) {
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    }

    __device__ __forceinline__ operator float() const {
        float value;
        asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
        return value;
    }
};
static_assert(sizeof(HalfKv) == 2, "Expected two bytes per KV element");

extern "C" __global__ void prepare_heads_f16(float *q, const float *params, HalfKv *history,
                                            int first, int n, int heads, int kvHeads, int d, float epsilon) {
    prepare(q, params, history, first, n, heads, kvHeads, d, epsilon);
}

extern "C" __global__ void attend_heads_f16(const float *q, const HalfKv *history, float *out,
                                           int first, int heads, int kvHeads, int d) {
    if (d == 128) attend<128>(q, history, out, first, heads, kvHeads, d);
    else attend<0>(q, history, out, first, heads, kvHeads, d);
}

extern "C" __global__ void score_heads_f16(const float *q, const HalfKv *history, float *out,
                                          int first, int heads, int kvHeads, int d) {
    score_tiles(q, history, out, first, heads, kvHeads, d);
}

extern "C" __global__ void weight_heads_f16(const float *q, const HalfKv *history, float *out,
                                           int first, int heads, int kvHeads, int d) {
    weight_tiles(q, history, out, first, heads, kvHeads, d);
}
