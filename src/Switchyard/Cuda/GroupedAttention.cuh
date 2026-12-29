// Include after HalfKv.cuh. Width 128, 128 threads, grid = (heads / G, n).
// G must divide heads / kvHeads. No extra global scratch.
namespace grouped_attention {

// Each vector contains one component per query. A warp broadcasts one
// aligned vector from shared memory for each row of the value reduction.
template<int G> struct alignas(4 * G) Pack { float x[G]; };

template<int G, class Kv>
__device__ __forceinline__ void attend(const float *__restrict__ q, const Kv *__restrict__ history,
                                       float *__restrict__ out, int first, int heads, int kvHeads) {
    const int h = blockIdx.x * G, t = blockIdx.y, n = gridDim.y;
    const int kvHead = h / (heads / kvHeads);
    const int base = (t * heads + h) * 128;
    const int stride = 2 * kvHeads * 128;
    const int i = threadIdx.x, lane = i & 31, warp = i >> 5;
    const int length = first + t + 1;
    const float low = -3.402823466e+38F;
    // The current position uses unrounded K/V from projection scratch,
    // even when previous positions in this batch use binary16 history.
    const float *current = q + (n * heads + t * kvHeads + kvHead) * 128;
    history += kvHead * 128;

    // Separate storage lets the next score tile start while other warps
    // are still consuming the current weights. Two barriers per tile.
    __shared__ Pack<G> scores[128], weights[128], maxima[4], sums[4];
    // Each half warp scores one key. Lane i computes the original lanes
    // i and i+16 independently, then performs their first shuffle-add
    // locally. The remaining four shuffles keep the same FP32 sum tree.
    const int col = lane & 15;
    Pack<G> query[2][4], peak, denom = {}, acc = {};
    #pragma unroll
    for (int r = 0; r < G; r++) {
        peak.x[r] = low;
        #pragma unroll
        for (int c = 0; c < 4; c++)
            #pragma unroll
            for (int z = 0; z < 2; z++)
                query[z][c].x[r] = q[base + r * 128 + col + z * 16 + c * 32];
    }

    for (int start = 0; start < length; start += 128) {
        const Kv *block = history + (long long)start * stride;
        const int count = min(128, length - start);
        Pack<G> local;
        #pragma unroll
        for (int r = 0; r < G; r++) local.x[r] = low;

        #pragma unroll 1
        for (int pair = warp * 2; pair < count; pair += 8) {
            // Keep the entire warp active for shuffles on an odd tail.
            const int j = pair + lane / 16;
            const Kv *key = block + (long long)min(j, count - 1) * stride + col;
            bool self = sizeof(Kv) == 2 && start + j == length - 1;
            Pack<G> dot[2] = {};
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                #pragma unroll
                for (int z = 0; z < 2; z++) {
                    const int off = z * 16 + c * 32;
                    float k = self ? current[col + off] : (float)key[off];
                    #pragma unroll
                    for (int r = 0; r < G; r++)
                        dot[z].x[r] = __fmaf_rn(query[z][c].x[r], k, dot[z].x[r]);
                }
            }
            Pack<G> row;
            #pragma unroll
            for (int r = 0; r < G; r++) {
                float v = dot[0].x[r] + dot[1].x[r];
                #pragma unroll
                for (int step = 8; step; step >>= 1)
                    v += __shfl_down_sync(0xffffffff, v, step, 16);
                row.x[r] = v / sqrtf(128.f);
            }
            if (!col && j < count) {
                scores[j] = row;
                #pragma unroll
                for (int r = 0; r < G; r++)
                    local.x[r] = fmaxf(local.x[r], row.x[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < G; r++)
            local.x[r] = fmaxf(local.x[r], __shfl_down_sync(0xffffffff, local.x[r], 16));
        if (!lane) maxima[warp] = local;
        __syncthreads();

        Pack<G> row = {};
        if (i < count) row = scores[i];
        Pack<G> factor, p, sum;
        #pragma unroll
        for (int r = 0; r < G; r++) {
            float next = peak.x[r];
            #pragma unroll
            for (int w = 0; w < 4; w++) next = fmaxf(next, maxima[w].x[r]);
            factor.x[r] = expf(peak.x[r] - next);
            peak.x[r] = next;
            p.x[r] = i < count ? expf(row.x[r] - next) : 0;
            sum.x[r] = sum_warp(p.x[r]);
        }
        weights[i] = p;
        if (!lane) sums[warp] = sum;
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < G; r++) {
            // The reference PTX contracts the first denominator addition,
            // but rounds the value rescale before its first multiply-add.
            denom.x[r] = __fmaf_rn(denom.x[r], factor.x[r], sums[0].x[r]);
            #pragma unroll
            for (int w = 1; w < 4; w++) denom.x[r] += sums[w].x[r];
            acc.x[r] = __fmul_rn(acc.x[r], factor.x[r]);
        }

        const Kv *value = block + kvHeads * 128 + i;
        // All four warps accumulate output channels. Keep several loads in
        // flight and reuse each value across independent ordered FMA chains.
        const bool last = sizeof(Kv) == 2 && start + count == length;
        const int prior = count - (int)last;
        #pragma unroll 8
        for (int j = 0; j < prior; j++) {
            float v = value[(long long)j * stride];
            Pack<G> w = weights[j];
            #pragma unroll
            for (int r = 0; r < G; r++)
                acc.x[r] = __fmaf_rn(w.x[r], v, acc.x[r]);
        }
        if (last) {
            float v = current[n * kvHeads * 128 + i];
            Pack<G> w = weights[prior];
            #pragma unroll
            for (int r = 0; r < G; r++)
                acc.x[r] = __fmaf_rn(w.x[r], v, acc.x[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < G; r++)
        out[base + r * 128 + i] = acc.x[r] / denom.x[r];
}
}

extern "C" __global__ void attend_g2(const float *q, const float *history, float *out,
                                      int first, int heads, int kvHeads, int d) {
    grouped_attention::attend<2>(q, history, out, first, heads, kvHeads);
}

extern "C" __global__ void attend_g4(const float *q, const float *history, float *out,
                                      int first, int heads, int kvHeads, int d) {
    grouped_attention::attend<4>(q, history, out, first, heads, kvHeads);
}

extern "C" __global__ void attend_g2_f16(const float *q, const HalfKv *history, float *out,
                                          int first, int heads, int kvHeads, int d) {
    grouped_attention::attend<2>(q, history, out, first, heads, kvHeads);
}

extern "C" __global__ void attend_g4_f16(const float *q, const HalfKv *history, float *out,
                                          int first, int heads, int kvHeads, int d) {
    grouped_attention::attend<4>(q, history, out, first, heads, kvHeads);
}
