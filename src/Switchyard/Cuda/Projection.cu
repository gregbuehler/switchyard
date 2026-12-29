// Regenerate Projection.ptx with nvcc -ptx -arch=compute_75 -o Projection.ptx Projection.cu.
// One warp per row. Packed weights keep their original little-endian GGUF layout.
using byte = unsigned char;
using i8 = signed char;
__device__ __forceinline__ float half_at(const byte *p) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(*(const unsigned short *)p));
    return f;
}

// GGML IQ4_XS and IQ4_NL use a non-linear signed codebook. NVFP4 stores a separate
// E4M3 scale for each 16-value group. This path requires no FP4 hardware.
__device__ __constant__ i8 iq4_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};
__device__ __constant__ i8 fp4_twice[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

__device__ __forceinline__ float read_weight(const byte *p, int i, int type) {
    if (type == 0) return ((const float *)p)[i];
    if (type == 1) return half_at(p + 2*i);
    if (type == 30) return __uint_as_float((unsigned)((const unsigned short *)p)[i] << 16);
    if (type == 2 || type == 3 || type == 20) {
        // Each byte represents channels j and j + 16 in a 32-value block.
        int header = type == 3 ? 4 : 2;
        p += (i >> 5) * (16 + header);
        int q = (p[header + (i & 15)] >> ((i & 16) >> 2)) & 15;
        float d = half_at(p);
        if (type == 20) return d * iq4_values[q];
        if (type == 3) return d * q + half_at(p + 2);
        return d * (q - 8);
    }
    if (type == 40) {
        p += (i >> 6) * 36;
        int g = (i >> 4) & 3, b = p[g];
        int e = b >> 3, m = b & 7;
        float scale = e == 0 ? m * 0x1p-10f : __int_as_float(((e + 119) << 23) | (m << 20));
        int q = p[4 + g * 8 + (i & 7)] >> ((i & 8) >> 1);
        return scale * fp4_twice[q & 15];
    }
    if (type == 8) {
        p += (i >> 5) * 34;
        return half_at(p) * ((const i8 *)(p + 2))[i & 31];
    }
    int j = i & 255;
    if (type == 10) {
        p += (i >> 8) * 84;
        int scale = p[j >> 4];
        int q = p[16 + (j >> 7) * 32 + (j & 31)] >> ((j >> 4) & 6);
        return half_at(p + 80) * ((scale & 15) * (q & 3)) - half_at(p + 82) * (scale >> 4);
    }
    if (type == 23) {
        p += (i >> 8) * 136;
        int g = j >> 5;
        int low = (p[4 + g / 2] >> ((g & 1) * 4)) & 15;
        int high = (p[2 + g / 4] >> ((g & 3) * 2)) & 3;
        int q = p[8 + g * 16 + (j & 15)] >> ((j & 16) >> 2);
        return half_at(p) * (low + high * 16 - 32) * iq4_values[q & 15];
    }
    if (type == 11) {
        p += (i >> 8) * 110;
        int lane = j & 31, group = j >> 5, part = j >> 4;
        int q = p[32 + (j >> 7) * 32 + lane] >> (2 * (group & 3));
        int code = (q & 3) - ((p[lane] & (1 << group)) ? 0 : 4);
        int low = p[96 + (part & 7)] >> (4 * (part >> 3));
        int high = p[104 + (part & 3)] >> (2 * (part >> 2));
        int scale = (low & 15) + ((high & 3) << 4) - 32;
        return half_at(p + 108) * scale * code;
    }
    if (type == 14) {
        p += (i >> 8) * 210;
        int lane = j & 31, part = (j >> 5) & 3;
        int low = p[(j >> 7) * 64 + (part & 1) * 32 + lane] >> (4 * (part >> 1));
        int high = p[128 + (j >> 7) * 32 + lane] >> (2 * part);
        int code = (low & 15) + ((high & 3) << 4) - 32;
        return half_at(p + 208) * ((const i8 *)(p + 192))[j >> 4] * code;
    }
    bool five = type == 13;
    p += (i >> 8) * (five ? 176 : 144);
    const byte *s = p + 4;
    int g = j >> 5, h = g & 3;
    int scale = g < 4 ? s[h] & 63 : (s[h+8] & 15) | ((s[h] >> 6) << 4);
    int minval = g < 4 ? s[h+4] & 63 : (s[h+8] >> 4) | ((s[h+4] >> 6) << 4);
    int q = p[(five ? 48 : 16) + (g >> 1) * 32 + (j & 31)] >> ((g & 1) * 4);
    int code = (q & 15) | (five ? (((p[16 + (j & 31)] >> g) & 1) << 4) : 0);
    return half_at(p) * (scale * code) - half_at(p+2) * minval;
}

// Single-token fast paths keep the original accumulation and shuffle order.
// K-quant superblocks have eight groups of 32 weights. Unroll them so
// the compiler can share scales and split each packed byte just once.
template<int Type>
__device__ __forceinline__ float decode_dot(const byte *row, const float *x, int width) {
    int lane = threadIdx.x & 31;
    float s = 0;
    if (Type != 8) {
        for (int b = 0; b < width; b += 256) {
            const byte *p = row + (b >> 8) * (Type == 11 ? 110 : Type == 14 ? 210 : 144);
            #pragma unroll
            for (int g = 0; g < 8; g++) {
                int i = g * 32 + lane;
                s += read_weight(p, i, Type) * x[b + i];
            }
        }
    } else {
        #pragma unroll 4
        for (int i = lane; i < width; i += 32)
            s += read_weight(row, i, 8) * x[i];
    }
    #pragma unroll
    for (int step = 16; step; step >>= 1)
        s += __shfl_down_sync(0xffffffff, s, step);
    return s;
}

__device__ __forceinline__ bool fast_dot_type(int type) {
    return type == 8 || type == 11 || type == 12 || type == 14;
}

__device__ __forceinline__ float fast_dot(int type, const byte *row, const float *x, int width) {
    if (type == 8) return decode_dot<8>(row, x, width);
    if (type == 11) return decode_dot<11>(row, x, width);
    if (type == 14) return decode_dot<14>(row, x, width);
    return decode_dot<12>(row, x, width);
}

__device__ __forceinline__ float sum_warp(float v) {
    #pragma unroll
    for (int step = 16; step; step >>= 1)
        v += __shfl_down_sync(0xffffffff, v, step);
    return v;
}

// Each warp reuses one unpacked K superblock across four positions.
// The same loop handles consecutive rows, scattered routed tokens and
// compact down-projection slots. Keep decode's lane and FMA order.
template<int Type>
__device__ __forceinline__ void k_batch(const byte *weights, const float *x, int width,
                                        const int *positions, float *sums) {
    int lane = threadIdx.x & 31;
    for (int b = 0; b < width; b += 256) {
        const byte *p = weights + (b >> 8) * (Type == 14 ? 210 : 144);
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            int i = lane + g * 32;
            float w = read_weight(p, i, Type);
            #pragma unroll
            for (int n = 0; n < 4; n++)
                sums[n] += w * x[positions[n] * width + b + i];
        }
    }
}

// Never read a missing position. In a short tile, reuse the first input
// for unused lanes and suppress the corresponding stores in the caller.
__device__ __forceinline__ void batch_dot(int type, const byte *weights, const float *x,
                                           int width, const int *positions, float *sums) {
    if (type == 12 || type == 14) {
        int valid[4];
        #pragma unroll
        for (int n = 0; n < 4; n++)
            valid[n] = positions[n] < 0 ? positions[0] : positions[n];
        if (type == 12) k_batch<12>(weights, x, width, valid, sums);
        else k_batch<14>(weights, x, width, valid, sums);
        return;
    }
    for (int i = threadIdx.x & 31; i < width; i += 32) {
        float w = read_weight(weights, i, type);
        #pragma unroll
        for (int n = 0; n < 4; n++)
            if (positions[n] >= 0) sums[n] += w * x[positions[n] * width + i];
    }
}

// Projection and QKV use the same warp per row and four positions per tile.
__device__ __forceinline__ void project_row(const byte *weights, const float *x, float *out,
                                             int row, int width, int rows, int type, int count) {
    int lane = threadIdx.x & 31;
    if (count == 1 && fast_dot_type(type)) {
        float s = fast_dot(type, weights, x, width);
        if (!lane) out[row] = s;
        return;
    }
    int t = blockIdx.y * 4;
    float sums[4] = {};
    // Expose consecutive addresses to the compiler on complete tiles.
    int positions[4] = { t, t + 1, t + 2, t + 3 };
    if (t + 4 <= count && type == 14)
        k_batch<14>(weights, x, width, positions, sums);
    else if (t + 4 <= count && type == 12)
        k_batch<12>(weights, x, width, positions, sums);
    else {
        #pragma unroll
        for (int n = 1; n < 4; n++)
            if (positions[n] >= count) positions[n] = -1;
        batch_dot(type, weights, x, width, positions, sums);
    }
    #pragma unroll
    for (int n = 0; n < 4; n++) {
        if (t + n >= count) break;
        float v = sum_warp(sums[n]);
        if (!lane) out[(t + n) * rows + row] = v;
    }
}

extern "C" __global__ void project(const byte *weights, const float *x, float *out,
                                    int width, int rows, int stride, int type, int count) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const byte *ptr = weights + (unsigned long long)row * stride;
    project_row(ptr, x, out, row, width, rows, type, count);
}

extern "C" __global__ void activate(float *gate, const float *up, int elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements) gate[i] = gate[i] / (1 + expf(-gate[i])) * up[i];
}

// Match the CPU's simulated Q8 input. All lanes in a warp participate.
__device__ __forceinline__ float rounded_q8(float x) {
    float peak = fabsf(x);
    for (int step = 16; step; step >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, step));
    float d = peak / 127.f;
    return d == 0.f ? 0.f : rintf(x / d) * d;
}

extern "C" __global__ void round_q8(float *input, int elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < elements) input[i] = rounded_q8(input[i]);
}

// Keep these layouts in sync with DeviceMatrix and ExpertTile in CudaGrouped.cs.
struct Matrix {
    const byte *weights;
    int stride, type;
    __device__ __forceinline__ const byte *row(int r) const {
        return weights + (unsigned long long)r * stride;
    }
};

struct Tile {
    Matrix gate, up, down;
    int token[4], slot[4];
};

#include "DeviceRouter.cuh"

// A single launch covers all Q, K and V rows, including unequal widths.
extern "C" __global__ void qkv(Matrix q, Matrix k, Matrix v, const float *x, float *out,
                                int width, int qr, int kr, int count) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= qr + 2 * kr) return;
    Matrix m = q;
    int rows = qr;
    if (row >= qr) {
        row -= qr;
        out += qr * count;
        rows = kr;
        m = k;
        if (row >= kr) { row -= kr; out += kr * count; m = v; }
    }
    project_row(m.row(row), x, out, row, width, rows, m.type, count);
}

// One tile addresses up to four positions routed to one expert. Project
// gate and up from a shared input, writing only their activated product.
extern "C" __global__ void grouped_gate(const Tile *tiles, const float *x, const float *y,
                                        float *hidden, int width, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const Tile &tile = tiles[blockIdx.y];
    int lane = threadIdx.x & 31;
    int type = tile.gate.type;
    if (tile.token[1] < 0 && type == tile.up.type && fast_dot_type(type)) {
        int offset = tile.token[0] * width;
        float a = fast_dot(type, tile.gate.row(row), x + offset, width);
        float b = fast_dot(type, tile.up.row(row), y + offset, width);
        if (!lane) hidden[tile.slot[0] * rows + row] = a / (1 + expf(-a)) * b;
        return;
    }
    float g[4] = {}, u[4] = {};
    batch_dot(type, tile.gate.row(row), x, width, tile.token, g);
    batch_dot(tile.up.type, tile.up.row(row), y, width, tile.token, u);
    #pragma unroll
    for (int n = 0; n < 4; n++) {
        if (tile.token[n] < 0) break;
        float a = sum_warp(g[n]), b = sum_warp(u[n]);
        if (!lane) hidden[tile.slot[n] * rows + row] = a / (1 + expf(-a)) * b;
    }
}

extern "C" __global__ void grouped_down(const Tile *tiles, const float *hidden,
                                        float *output, int width, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const Tile &tile = tiles[blockIdx.y];
    int lane = threadIdx.x & 31;
    if (tile.token[1] < 0 && fast_dot_type(tile.down.type)) {
        int offset = tile.slot[0];
        float s = fast_dot(tile.down.type, tile.down.row(row), hidden + offset * width, width);
        if (!lane) output[offset * rows + row] = s;
        return;
    }
    float sums[4] = {};
    batch_dot(tile.down.type, tile.down.row(row), hidden, width, tile.slot, sums);
    #pragma unroll
    for (int n = 0; n < 4; n++) {
        if (tile.token[n] < 0) break;
        float s = sum_warp(sums[n]);
        if (!lane) output[tile.slot[n] * rows + row] = s;
    }
}

// Reduce all ranks or a contiguous prefix starting at rank zero. Preserve
// rank order and the two rounding steps of the CPU reduction.
extern "C" __global__ void reduce_ranks(const float *src, const float *weights,
                                        float *output, int width, int ranks) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    float s = 0;
    for (int r = 0; r < ranks; r++) {
        int j = blockIdx.y * ranks + r;
        s = __fadd_rn(s, __fmul_rn(weights[j], src[j * width + i]));
    }
    output[blockIdx.y * width + i] = s;
}

// Read a small pinned input directly. Assign full warps to the Q8 suffix
// even if an expert tile header shifts it off a 32-element boundary.
// Copy the remaining prefix bitwise because it can contain device pointers.
extern "C" __global__ void stage(const unsigned *src, unsigned *dst, int count, int rounded) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (i < rounded) {
        int j = count - rounded + i;
        dst[j] = __float_as_uint(rounded_q8(__uint_as_float(src[j])));
    } else {
        dst[i - rounded] = src[i - rounded];
    }
}

// Ordinary launches pass the position directly. In a decode graph the
// fixed negative offset points from Q back to the freshly uploaded position.
__device__ __forceinline__ int attention_position(const float *q, int first) {
    return first < 0 ? __float_as_int(q[first]) : first;
}

// Qwen split-half rotary embedding after per-head RMS normalization.
// One warp owns a head. All reads precede in-place writes to that head.
template<class Kv>
__device__ __forceinline__ void prepare(float *q, const float *params, Kv *history,
                                        int first, int n, int heads, int kvHeads, int d, float epsilon) {
    first = attention_position(q, first);
    int t = blockIdx.y, h = blockIdx.x, lane = threadIdx.x;
    bool key = h >= heads;
    int k = h - heads;
    float *x = key ? q + (n * heads + t * kvHeads + k) * d : q + (t * heads + h) * d;
    const float *w = params + (key ? d : 0);
    const float *rotation = params + (2 + t) * d;
    float energy = 0;
    for (int j = lane; j < d; j += 32) energy += x[j] * x[j];
    float norm = 1.f / sqrtf(__shfl_sync(0xffffffff, sum_warp(energy), 0) / d + epsilon);
    for (int j = lane; j < d / 2; j += 32) {
        int b = j + d / 2;
        float a0 = x[j] * norm * w[j], b0 = x[b] * norm * w[b];
        float sn = rotation[j], cs = rotation[b];
        x[j] = a0 * cs - b0 * sn;
        x[b] = a0 * sn + b0 * cs;
    }
    __syncwarp();
    if (key) {
        Kv *dest = history + ((long long)(first + t) * 2 * kvHeads + k) * d;
        for (int j = lane; j < d; j += 32) {
            dest[j] = x[j];
            dest[kvHeads * d + j] = x[n * kvHeads * d + j];
        }
    }
}

extern "C" __global__ void prepare_heads(float *q, const float *params, float *history,
                                        int first, int n, int heads, int kvHeads, int d, float epsilon) {
    prepare(q, params, history, first, n, heads, kvHeads, d, epsilon);
}

// As on the CPU, only previous positions use rounded KV. The current
// token reads the original K and V from the projection scratch buffer.
// With float storage the compiler removes all current-token exceptions.
// One block per query head and token. Tile the causal prefix so shared
// memory stays constant as context grows. Accumulate a running softmax
// denominator and value sum in the same scale, rescaling at tile boundaries.
// A fixed head width lets the compiler hoist query loads out of the key loop.
// Keep the same tile boundaries and reduction order for every width.
template<int Width, class Kv>
__device__ __forceinline__ void attend(const float *q, const Kv *history, float *out,
                                       int first, int heads, int kvHeads, int width) {
    first = attention_position(q, first);
    int d = Width ? Width : width;
    int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    int warp = i / 32, lane = i & 31, length = first + t + 1;
    int stride = 2 * kvHeads * d;
    int offset = (t * heads + h) * d;
    int kvHead = h / (heads / kvHeads);
    int n = gridDim.y;
    const float *current = q + (n * heads + t * kvHeads + kvHead) * d;
    q += offset;
    history += kvHead * d;
    __shared__ float scores[128], peaks[8], sums[8];
    float peak = -3.402823466e+38F, denom = 0, acc = 0;
    for (int start = 0; start < length; start += 128) {
        int count = min(128, length - start);
        const Kv *block = history + (long long)start * stride;
        float local = -3.402823466e+38F;
        #pragma unroll 1
        for (int j = warp; j < count; j += 8) {
            const Kv *key = block + (long long)j * stride;
            float dot = 0;
            bool self = sizeof(Kv) == 2 && start + j == length - 1;
            for (int c = lane; c < d; c += 32)
                dot += q[c] * (self ? current[c] : (float)key[c]);
            float score = sum_warp(dot) / sqrtf((float)d);
            if (!lane) {
                scores[j] = score;
                local = fmaxf(local, score);
            }
        }
        if (!lane) peaks[warp] = local;
        __syncthreads();
        float next = peak;
        #pragma unroll
        for (int j = 0; j < 8; j++) next = fmaxf(next, peaks[j]);
        float factor = expf(peak - next);
        peak = next;
        float p = i < count ? expf(scores[i] - peak) : 0;
        if (i < count) scores[i] = p;
        float total = sum_warp(p);
        if (!lane) sums[warp] = total;
        __syncthreads();
        if (i < d) {
            acc *= factor;
            denom *= factor;
            #pragma unroll
            for (int j = 0; j < 8; j++) denom += sums[j];
            // Issue independent value loads ahead of the ordered accumulation.
            bool last = sizeof(Kv) == 2 && start + count == length;
            int prior = count - (int)last;
            #pragma unroll 16
            for (int j = 0; j < prior; j++)
                acc += scores[j] * (float)block[(long long)j * stride + kvHeads * d + i];
            if (last) acc = __fmaf_rn(scores[prior], current[n * kvHeads * d + i], acc);
        }
        __syncthreads();
    }
    if (i < d) out[offset + i] = acc / denom;
}

extern "C" __global__ void attend_heads(const float *q, const float *history, float *out,
                                       int first, int heads, int kvHeads, int d) {
    if (d == 128) attend<128>(q, history, out, first, heads, kvHeads, d);
    else attend<0>(q, history, out, first, heads, kvHeads, d);
}

// Split the decode step into independent tiles for scoring, then visit
// those tiles in the original order for the softmax and value reduction.
// One 128-wide query per head. The padded score rows follow the output.
// Both kernels take the attend_heads argument list.
template<class Kv>
__device__ __forceinline__ void score_tiles(const float *q, const Kv *history, float *out,
                                       int first, int heads, int kvHeads, int d) {
    first = attention_position(q, first);
    int h = blockIdx.x, tile = blockIdx.y, start = tile * 128;
    if (start > first) return; // A replay grid can cover more tiles than this step needs.
    int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    int stride = 2 * kvHeads * 128;
    int kvHead = h / (heads / kvHeads);
    const float *current = q + (heads + kvHead) * 128;
    const Kv *block = history + (long long)start * stride + kvHead * 128;
    float *scores = out + heads * 128 + (h * (first / 128 + 1) + tile) * 128;
    q += h * 128;
    int count = min(128, first - start + 1);
    #pragma unroll 4
    for (int j = warp; j < count; j += 8) {
        const Kv *key = block + (long long)j * stride;
        float dot = 0;
        bool self = sizeof(Kv) == 2 && start + j == first;
        #pragma unroll
        for (int c = lane; c < 128; c += 32)
            dot += q[c] * (self ? current[c] : (float)key[c]);
        float score = sum_warp(dot) / sqrtf(128.f);
        if (!lane) scores[j] = score;
    }
}

extern "C" __global__ void score_heads(const float *q, const float *history, float *out,
                                       int first, int heads, int kvHeads, int d) {
    score_tiles(q, history, out, first, heads, kvHeads, d);
}

template<class Kv>
__device__ __forceinline__ void weight_tiles(const float *q, const Kv *history, float *out,
                                        int first, int heads, int kvHeads, int d) {
    first = attention_position(q, first);
    int h = blockIdx.x, i = threadIdx.x, warp = i / 32, lane = i & 31;
    int tiles = first / 128 + 1, stride = 2 * kvHeads * 128;
    const float *scores = out + heads * 128 + h * tiles * 128;
    int kvHead = h / (heads / kvHeads);
    const float *current = q + (heads + kvHeads + kvHead) * 128;
    history += (kvHead + kvHeads) * 128;
    __shared__ float weights[128], peaks[4], sums[4];
    float peak = -3.402823466e+38F, denom = 0, acc = 0;
    for (int tile = 0; tile < tiles; tile++) {
        int start = 128 * tile, count = min(128, first + 1 - start);
        const Kv *block = history + (long long)start * stride;
        // Start the full tile's independent value loads before computing
        // its softmax. Only the final tile can be short. Load it on demand.
        float values[128];
        #pragma unroll
        for (int j = 0; j < 128; j++)
            values[j] = count == 128 ? (float)block[(long long)j * stride + i] : 0;
        if (sizeof(Kv) == 2 && start + 127 == first) values[127] = current[i];
        float score = i < count ? scores[start + i] : -3.402823466e+38F;
        float local = score;
        #pragma unroll
        for (int step = 16; step; step >>= 1)
            local = fmaxf(local, __shfl_down_sync(0xffffffff, local, step));
        if (!lane) peaks[warp] = local;
        __syncthreads();
        float next = peak;
        #pragma unroll
        for (int j = 0; j < 4; j++) next = fmaxf(next, peaks[j]);
        float factor = expf(peak - next);
        peak = next;
        float p = i < count ? expf(score - peak) : 0;
        weights[i] = p;
        float total = sum_warp(p);
        if (!lane) sums[warp] = total;
        __syncthreads();
        // Round the rescale before the first multiply-add, as in the
        // fused kernel. Unrolling must not contract the other product.
        acc = __fmul_rn(acc, factor);
        denom *= factor;
        #pragma unroll
        for (int j = 0; j < 4; j++) denom += sums[j];
        if (count == 128) {
            #pragma unroll
            for (int j = 0; j < 128; j++)
                acc = __fmaf_rn(weights[j], values[j], acc);
        } else {
            // The only short tile is the last one.
            int prior = count - (int)(sizeof(Kv) == 2);
            #pragma unroll 16
            for (int j = 0; j < prior; j++)
                acc = __fmaf_rn(weights[j], (float)block[(long long)j * stride + i], acc);
            if (sizeof(Kv) == 2) acc = __fmaf_rn(weights[prior], current[i], acc);
        }
        __syncthreads();
    }
    out[h * 128 + i] = acc / denom;
}

extern "C" __global__ void weight_heads(const float *q, const float *history, float *out,
                                        int first, int heads, int kvHeads, int d) {
    weight_tiles(q, history, out, first, heads, kvHeads, d);
}

#include "HalfKv.cuh"
#include "GroupedAttention.cuh"
#include "FlashDecode.cuh"
#include "TensorPrefill.cuh"
#include "MoePrefill.cuh"
