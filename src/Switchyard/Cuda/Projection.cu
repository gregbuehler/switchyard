// Regenerate Projection.ptx with nvcc -ptx -arch=compute_75 -o Projection.ptx Projection.cu.
// One warp per row. Packed weights keep their original little-endian GGUF layout.
using byte = unsigned char;
using i8 = signed char;
__device__ __forceinline__ float half_at(const byte *p) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(*(const unsigned short *)p));
    return f;
}

__device__ __forceinline__ float read_weight(const byte *p, int i, int type) {
    if (type == 0) return ((const float *)p)[i];
    if (type == 8) {
        p += (i >> 5) * 34;
        return half_at(p) * ((const i8 *)(p + 2))[i & 31];
    }
    int j = i & 255;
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

extern "C" __global__ void project(const byte *weights, const float *x, float *out,
                                    int width, int rows, int stride, int type, int count) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    if (count == 1 && (type == 8 || type == 11)) {
        const byte *p = weights + (unsigned long long)row * stride;
        float s = type == 8 ? decode_dot<8>(p, x, width) : decode_dot<11>(p, x, width);
        if (!lane) out[row] = s;
        return;
    }
    float sums[4] = {};
    int t = blockIdx.y * 4;
    for (int i = lane; i < width; i += 32) {
        float w = read_weight(weights + (unsigned long long)row * stride, i, type);
        #pragma unroll
        for (int n = 0; n < 4; n++)
            if (t + n < count) sums[n] += w * x[(t + n) * width + i];
    }
    #pragma unroll
    for (int n = 0; n < 4; n++) {
        if (t + n >= count) break;
        float v = sums[n];
        for (int step = 16; step; step >>= 1)
            v += __shfl_down_sync(0xffffffff, v, step);
        if (!lane) out[(t + n) * rows + row] = v;
    }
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

__device__ __forceinline__ float sum_warp(float v) {
    #pragma unroll
    for (int step = 16; step; step >>= 1)
        v += __shfl_down_sync(0xffffffff, v, step);
    return v;
}

// A single launch covers all Q, K and V rows, including unequal widths.
extern "C" __global__ void qkv(Matrix q, Matrix k, Matrix v, const float *x, float *out,
                                int width, int qr, int kr, int count) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= qr + 2 * kr) return;
    int lane = threadIdx.x & 31;
    Matrix m = q;
    int rows = qr;
    if (row >= qr) {
        row -= qr;
        out += qr * count;
        rows = kr;
        m = k;
        if (row >= kr) { row -= kr; out += kr * count; m = v; }
    }
    if (count == 1 && (m.type == 8 || m.type == 11)) {
        const byte *p = m.row(row);
        float s = m.type == 8 ? decode_dot<8>(p, x, width) : decode_dot<11>(p, x, width);
        if (!lane) out[row] = s;
        return;
    }
    float sums[4] = {};
    int t = blockIdx.y * 4;
    for (int i = lane; i < width; i += 32) {
        float w = read_weight(m.row(row), i, m.type);
        #pragma unroll
        for (int n = 0; n < 4; n++)
            if (t + n < count) sums[n] += w * x[(t + n) * width + i];
    }
    #pragma unroll
    for (int n = 0; n < 4; n++) {
        if (t + n >= count) break;
        float s = sum_warp(sums[n]);
        if (!lane) out[(t + n) * rows + row] = s;
    }
}

__device__ __forceinline__ bool single_expert_type(int type) {
    return type == 11 || type == 12 || type == 14;
}

__device__ __forceinline__ float expert_dot(int type, const byte *row, const float *x, int width) {
    if (type == 11) return decode_dot<11>(row, x, width);
    if (type == 14) return decode_dot<14>(row, x, width);
    return decode_dot<12>(row, x, width);
}

// One tile addresses up to four positions routed to one expert. Project
// gate and up from a shared input, writing only their activated product.
template<int N>
__device__ __forceinline__ void gate_rows(const Tile &tile, const float *x, const float *y,
                                         float *hidden, int width, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    int type = tile.gate.type;
    if (N == 1 && type == tile.up.type && single_expert_type(type)) {
        int offset = tile.token[0] * width;
        float a = expert_dot(type, tile.gate.row(row), x + offset, width);
        float b = expert_dot(type, tile.up.row(row), y + offset, width);
        if (!lane) hidden[tile.slot[0] * rows + row] = a / (1 + expf(-a)) * b;
        return;
    }
    float g[N] = {}, u[N] = {};
    for (int i = lane; i < width; i += 32) {
        float a = read_weight(tile.gate.row(row), i, tile.gate.type);
        float b = read_weight(tile.up.row(row), i, tile.up.type);
        #pragma unroll
        for (int n = 0; n < N; n++) {
            int t = tile.token[n];
            if (t < 0) break;
            g[n] += a * x[t * width + i];
            u[n] += b * y[t * width + i];
        }
    }
    #pragma unroll
    for (int n = 0; n < N; n++) {
        if (tile.token[n] < 0) break;
        float a = sum_warp(g[n]), b = sum_warp(u[n]);
        if (!lane) hidden[tile.slot[n] * rows + row] = a / (1 + expf(-a)) * b;
    }
}

template<int N>
__device__ __forceinline__ void down_rows(const Tile &tile, const float *hidden,
                                         float *output, int width, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
    if (N == 1 && single_expert_type(tile.down.type)) {
        int offset = tile.slot[0];
        float s = expert_dot(tile.down.type, tile.down.row(row), hidden + offset * width, width);
        if (!lane) output[offset * rows + row] = s;
        return;
    }
    float sums[N] = {};
    for (int i = lane; i < width; i += 32) {
        float w = read_weight(tile.down.row(row), i, tile.down.type);
        #pragma unroll
        for (int n = 0; n < N; n++) {
            if (tile.token[n] < 0) break;
            sums[n] += w * hidden[tile.slot[n] * width + i];
        }
    }
    #pragma unroll
    for (int n = 0; n < N; n++) {
        if (tile.token[n] < 0) break;
        float s = sum_warp(sums[n]);
        if (!lane) output[tile.slot[n] * rows + row] = s;
    }
}

extern "C" __global__ void grouped_gate(const Tile *tiles, const float *x, const float *y,
                                        float *hidden, int width, int rows) {
    const Tile &t = tiles[blockIdx.y];
    if (t.token[1] < 0) gate_rows<1>(t, x, y, hidden, width, rows);
    else gate_rows<4>(t, x, y, hidden, width, rows);
}

extern "C" __global__ void grouped_down(const Tile *tiles, const float *hidden,
                                        float *output, int width, int rows) {
    const Tile &t = tiles[blockIdx.y];
    if (t.token[1] < 0) down_rows<1>(t, hidden, output, width, rows);
    else down_rows<4>(t, hidden, output, width, rows);
}

// Only reduce here when every selected expert is resident. Preserve rank
// and the two rounding steps of the CPU reduction.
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

// Qwen split-half rotary embedding after per-head RMS normalization.
// One warp owns a head. All reads precede in-place writes to that head.
extern "C" __global__ void prepare_heads(float *q, const float *params, float *history,
                                        int first, int n, int heads, int kvHeads, int d, float epsilon) {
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
        float *dest = history + ((long long)(first + t) * 2 * kvHeads + k) * d;
        for (int j = lane; j < d; j += 32) {
            dest[j] = x[j];
            dest[kvHeads * d + j] = x[n * kvHeads * d + j];
        }
    }
}

// One block per query head and token. Tile the causal prefix so shared
// memory stays constant as context grows. Accumulate a running softmax
// denominator and value sum in the same scale, rescaling at tile boundaries.
extern "C" __global__ void attend_heads(const float *q, const float *history, float *out,
                                       int first, int heads, int kvHeads, int d) {
    int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    int warp = i / 32, lane = i & 31, length = first + t + 1;
    int stride = 2 * kvHeads * d;
    int offset = (t * heads + h) * d;
    q += offset;
    history += (h / (heads / kvHeads)) * d;
    __shared__ float scores[128], peaks[8], sums[8];
    float peak = -3.402823466e+38F, denom = 0, acc = 0;
    for (int start = 0; start < length; start += 128) {
        int count = min(128, length - start);
        const float *block = history + (long long)start * stride;
        float local = -3.402823466e+38F;
        for (int j = warp; j < count; j += 8) {
            const float *key = block + (long long)j * stride;
            float dot = 0;
            for (int c = lane; c < d; c += 32) dot += q[c] * key[c];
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
            for (int j = 0; j < count; j++)
                acc += scores[j] * block[(long long)j * stride + kvHeads * d + i];
        }
        __syncthreads();
    }
    if (i < d) out[offset + i] = acc / denom;
}
