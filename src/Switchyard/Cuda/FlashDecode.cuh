// Single-token, d=128 decode with FP32 arithmetic. Include after HalfKv.cuh.
// Launch split and merge on the same stream,
// 128 threads per block, grids (heads, first/64 + 1) and (heads, 1).
// After out[heads][128], reserve [heads][tiles][128] unnormalized values
// followed by [heads][tiles] maxima and [heads][tiles] softmax masses.
// The pair (maximum, mass) retains the log normalizer without a log/exp round trip.

namespace flash_decode {
constexpr int width = 128;
constexpr int span = 64;
constexpr float lowest = -3.402823466e+38F;

template<class Kv>
__device__ __forceinline__ void split(const float *q, const Kv *history, float *out,
                                      int first, int heads, int kvHeads) {
    first = attention_position(q, first);
    int h = blockIdx.x, tile = blockIdx.y, i = threadIdx.x;
    if (tile * span > first) return; // Extra blocks in a replay grid have no output.
    int lane = i & 31, warp = i / 32;
    int start = tile * span, count = min(span, first - start + 1);
    int stride = 2 * kvHeads * width, kv = h / (heads / kvHeads);
    const Kv *keys = history + (long long)start * stride + kv * width;
    const Kv *values = keys + kvHeads * width;
    // Only earlier tokens see rounded K/V. The last tile can be full, too.
    const float *current = q + (heads + kv) * width;
    int prior = count - (int)(sizeof(Kv) == 2 && start + count - 1 == first);
    q += h * width;
    __shared__ float scores[span], peaks[4], sums[2];

    // Four warps visit disjoint positions. Retain score_heads' dot order.
    float query[4];
    #pragma unroll
    for (int c = 0; c < 4; c++) query[c] = q[lane + 32 * c];
    float peak = lowest;
    #pragma unroll 4
    for (int j = warp; j < count; j += 4) {
        const Kv *key = keys + (long long)j * stride;
        float dot = 0;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int channel = lane + 32 * c;
            float k = sizeof(Kv) == 2 && j == prior ? current[channel] : (float)key[channel];
            dot = __fmaf_rn(query[c], k, dot);
        }
        float score = sum_warp(dot) / sqrtf(128.f);
        if (!lane) {
            scores[j] = score;
            peak = fmaxf(peak, score);
        }
    }
    if (!lane) peaks[warp] = peak;
    __syncthreads();
    peak = fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3]));
    if (i < span) {
        float p = i < count ? expf(scores[i] - peak) : 0;
        scores[i] = p;
        float mass = sum_warp(p);
        if (!lane) sums[warp] = mass;
    }
    __syncthreads();

    // Each thread owns a channel, so each value row is read coalesced.
    float acc = 0;
    #pragma unroll 16
    for (int j = 0; j < prior; j++)
        acc = __fmaf_rn(scores[j], (float)values[(long long)j * stride + i], acc);
    if (sizeof(Kv) == 2 && prior < count)
        acc = __fmaf_rn(scores[prior], current[kvHeads * width + i], acc);
    int tiles = first / span + 1;
    int slot = h * tiles + tile, slots = heads * tiles;
    float *partials = out + heads * width;
    partials[slot * width + i] = acc;
    if (!i) {
        float *maxima = partials + slots * width;
        maxima[slot] = peak;
        maxima[slots + slot] = sums[0] + sums[1];
    }
}
}

extern "C" __global__ void flash_split_heads(const float *q, const float *history, float *out,
                                             int first, int heads, int kvHeads, int d) {
    flash_decode::split(q, history, out, first, heads, kvHeads);
}

extern "C" __global__ void flash_split_heads_f16(const float *q, const HalfKv *history, float *out,
                                                 int first, int heads, int kvHeads, int d) {
    flash_decode::split(q, history, out, first, heads, kvHeads);
}

extern "C" __global__ void flash_merge_heads(const float *q, const float *history, float *out,
                                             int first, int heads, int kvHeads, int d) {
    using namespace flash_decode;
    first = attention_position(q, first);
    int h = blockIdx.x, i = threadIdx.x, lane = i & 31, warp = i / 32;
    int tiles = first / span + 1, slots = heads * tiles;
    const float *partials = out + heads * width;
    const float *maxima = partials + slots * width;
    __shared__ float weights[128], peaks[4], sums[4];

    // Merge up to 128 splits at a time. All reductions have a fixed order,
    // independent of CTA scheduling. Missing slots contribute zero mass.
    float peak = lowest, denom = 0, acc = 0;
    for (int start = 0; start < tiles; start += 128) {
        int base = h * tiles + start, count = min(128, tiles - start);
        float local = i < count ? maxima[base + i] : lowest;
        float mass = i < count ? maxima[slots + base + i] : 0;
        float top = local;
        #pragma unroll
        for (int step = 16; step; step >>= 1)
            top = fmaxf(top, __shfl_down_sync(0xffffffff, top, step));
        if (!lane) peaks[warp] = top;
        __syncthreads();
        float next = fmaxf(peak, fmaxf(fmaxf(peaks[0], peaks[1]), fmaxf(peaks[2], peaks[3])));
        float factor = start ? expf(peak - next) : 0;
        peak = next;
        float p = i < count ? expf(local - peak) : 0;
        weights[i] = p;
        float total = sum_warp(mass * p);
        if (!lane) sums[warp] = total;
        __syncthreads();

        denom = __fmaf_rn(denom, factor, (sums[0] + sums[1]) + (sums[2] + sums[3]));
        acc = __fmul_rn(acc, factor);
        #pragma unroll 16
        for (int j = 0; j < count; j++)
            acc = __fmaf_rn(weights[j], partials[(base + j) * width + i], acc);
        __syncthreads();
    }
    out[h * width + i] = acc / denom;
}
