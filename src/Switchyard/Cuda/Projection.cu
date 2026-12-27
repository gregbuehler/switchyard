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
