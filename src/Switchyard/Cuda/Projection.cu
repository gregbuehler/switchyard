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

extern "C" __global__ void project(const byte *weights, const float *x, float *out,
                                    int width, int rows, int stride, int type, int count) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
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

// For device-side expert down projections, match the CPU's simulated Q8 input.
extern "C" __global__ void round_q8(float *input, int elements) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    float x = input[i], peak = fabsf(x);
    for (int step = 16; step; step >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, step));
    float d = peak / 127.f;
    input[i] = d == 0.f ? 0.f : rintf(x / d) * d;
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

// One tile addresses up to four positions routed to one expert. Project
// gate and up from a shared input, writing only their activated product.
template<int N>
__device__ __forceinline__ void gate_rows(const Tile &tile, const float *x, const float *y,
                                         float *hidden, int width, int rows) {
    int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    int lane = threadIdx.x & 31;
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
