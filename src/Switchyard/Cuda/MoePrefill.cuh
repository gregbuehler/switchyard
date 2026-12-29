// Prompt-only quantized GEMM. A warp owns 32 tokens x 32 output channels.
// Each 8-row packet has two k=16 signed integer fragments and the scale
// and correction for k=32. Token and weight operands have the same layout.
namespace moe {
struct Packet {
    unsigned q[2][32];
    float d[8], b[8];
};
static_assert(sizeof(Packet) == 320, "packet pitch");
struct Tile { int expert; };
struct Weights { const byte *gate, *up, *down; };

__device__ __forceinline__ void dot(int &x, int &y, unsigned a, unsigned b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
        : "+r"(x), "+r"(y) : "r"(a), "r"(b));
}

// Unpack a stripe of eight output channels. K blocks describe distinct
// affine scales for every 32 values, including a nonzero minimum.
__device__ __forceinline__ void unpack(const byte *matrix, Packet *out, int row, int k, int width, bool q4) {
    const int lane = threadIdx.x % 32, i = lane / 4, pair = lane % 4;
    Packet *dst = out + row * (width / 32) + k;
    const int stride = q4 ? (width / 256) * 144 : (width / 32) * 34;
    const byte *src = matrix + (row * 8 + i) * stride;
    if (q4) {
        src += (k / 8) * 144;
        int g = k % 8, h = k % 4;
        const unsigned *p = (const unsigned *)(src + 16 + (g / 2) * 32);
        dst->q[0][lane] = (p[pair] >> (4 * (g % 2))) & 0x0f0f0f0f;
        dst->q[1][lane] = (p[pair + 4] >> (4 * (g % 2))) & 0x0f0f0f0f;
        if (!pair) {
            const byte *s = src + 4;
            int scale = g < 4 ? s[h] & 63 : (s[h+8] & 15) | ((s[h] >> 6) << 4);
            int low = g < 4 ? s[h+4] & 63 : (s[h+8] >> 4) | ((s[h+4] >> 6) << 4);
            dst->d[i] = half_at(src) * scale;
            dst->b[i] = -half_at(src+2) * low;
        }
    } else {
        src += k * 34;
        const unsigned short *p = (const unsigned short *)(src + 2) + pair * 2;
        dst->q[0][lane] = p[0] | (unsigned(p[1]) << 16);
        dst->q[1][lane] = p[8] | (unsigned(p[9]) << 16);
        if (!pair) {
            dst->d[i] = half_at(src);
            dst->b[i] = 0;
        }
    }
}
}

// Each warp multiplies 32 prompt rows by 32 output channels. The two
// operands use the same transposed packet layout. A lane holds a pair
// of adjacent half values from each of four successive k=8 fragments.
namespace moe {
struct HalfPacket { unsigned f[4][32]; };
static_assert(sizeof(HalfPacket) == 512, "packet pitch");

__device__ __forceinline__ void unpack(const byte *matrix, HalfPacket *out, int row, int k, int width, bool q4) {
    const int lane = threadIdx.x % 32, i = lane / 4, pair = lane % 4;
    HalfPacket *dst = out + row * (width / 32) + k;
    const int stride = q4 ? (width / 256) * 144 : (width / 32) * 34;
    const byte *src = matrix + (row * 8 + i) * stride;
    if (q4) {
        src += (k / 8) * 144;
        const int g = k % 8, h = k % 4;
        const byte *s = src + 4;
        int scale = g < 4 ? s[h] & 63 : (s[h+8] & 15) | ((s[h] >> 6) << 4);
        int low = g < 4 ? s[h+4] & 63 : (s[h+8] >> 4) | ((s[h+4] >> 6) << 4);
        float d = half_at(src) * scale;
        float b = -half_at(src+2) * low;
        const byte *u = src + 16 + (g / 2) * 32 + pair * 2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int a = (u[j * 8] >> (4 * (g % 2))) & 15;
            int c = (u[j * 8 + 1] >> (4 * (g % 2))) & 15;
            dst->f[j][lane] = tensor_prefill::pack(d * a + b, d * c + b);
        }
    } else {
        src += k * 34;
        const i8 *u = (const i8 *)(src + 2 + pair * 2);
        float d = half_at(src);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            dst->f[j][lane] = tensor_prefill::pack(d * u[j * 8], d * u[j * 8 + 1]);
    }
}
}

template<class Packet>
__device__ __forceinline__ void unpack_rows(Packet *out, const byte *dense, const moe::Weights *weights,
                                       int width, int rows, int mode) {
    // 0: Q8 attention, 1: concatenated Q4 gate and up, 2: Q4 down.
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, k = blockIdx.y;
    if (row >= rows / 8) return;
    const byte *src = dense;
    if (mode) {
        const auto &m = weights[blockIdx.z];
        out += blockIdx.z * (rows / 8) * (width / 32);
        if (mode == 1) {
            int split = rows / 16;
            src = row < split ? m.gate : m.up;
            if (row >= split) {
                row -= split;
                out += split * (width / 32);
            }
        } else src = m.down;
    }
    moe::unpack(src, out, row, k, width, mode != 0);
}

extern "C" __global__ void moe_unpack(moe::Packet *out, const byte *dense, const moe::Weights *weights,
                                      int width, int rows, int mode) {
    unpack_rows(out, dense, weights, width, rows, mode);
}

extern "C" __global__ void moe_unpack_f16(moe::HalfPacket *out, const byte *dense, const moe::Weights *weights,
                                          int width, int rows, int mode) {
    unpack_rows(out, dense, weights, width, rows, mode);
}

// mode 0: dense, 1: gather normalized rows by assignment, 2: SiLU(gate)*up.
extern "C" __global__ void moe_quant(moe::Packet *out, const float *input, const int *slots,
                                     int width, int count, int ranks, int mode) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    // GEMM reads a complete 32-row tile. Expert rows already have
    // padding slots. For a dense tail, duplicate the last valid input.
    int lane = threadIdx.x % 32, k = blockIdx.y;
    int src = mode == 1 ? max(slots[row], 0) / ranks : min(row, count - 1);
    int col = k * 32 + lane;
    const float *base = input + src * (mode == 2 ? width * 2 : width);
    float x = base[col];
    if (mode == 2) x = x / (1 + expf(-x)) * base[width + col];
    float peak = fabsf(x);
    #pragma unroll
    for (int step = 16; step; step >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, step));
    float d = peak / 127.f;
    int v = d == 0.f ? 0 : __float2int_rn(x / d);
    moe::Packet *p = out + (row / 8) * (width / 32) + k;
    // Each subgroup of four lanes assembles a contiguous operand word.
    unsigned q = unsigned(v) & 255;
    q |= __shfl_down_sync(0xffffffff, q, 1) << 8;
    q |= __shfl_down_sync(0xffffffff, q, 2) << 16;
    if (lane % 4 == 0) p->q[lane / 16][row % 8 * 4 + lane % 16 / 4] = q;
    float sum = sum_warp(float(v));
    if (!lane) {
        p->d[row % 8] = d;
        p->b[row % 8] = d * sum;
    }
}

extern "C" __global__ void moe_gemm(const moe::Packet *__restrict__ x, const moe::Packet *__restrict__ w,
                                    float *__restrict__ dst, const moe::Tile *tiles, const int *slots,
                                    int width, int rows, int count) {
    int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4 * 2;
    int tx = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (tx >= rows / 32) return;
    int block = blockIdx.y, steps = width / 32;
    if (tiles) w += tiles[block].expert * (rows / 8) * steps;
    x += block * 4 * steps;
    w += tx * 4 * steps;
    float acc[4][4][2] = {};
    for (int k = 0; k < steps; ++k) {
        unsigned a[4][2], b[4][2];
        float dx[4], sx[4], dw[4][2], mw[4][2];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto &u = x[i * steps + k];
            const auto &v = w[i * steps + k];
            a[i][0] = u.q[0][lane]; a[i][1] = u.q[1][lane];
            b[i][0] = v.q[0][lane]; b[i][1] = v.q[1][lane];
            dx[i] = u.d[r]; sx[i] = u.b[r];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                dw[i][j] = v.d[c+j]; mw[i][j] = v.b[c+j];
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int lo = 0, hi = 0;
                moe::dot(lo, hi, a[i][0], b[j][0]);
                moe::dot(lo, hi, a[i][1], b[j][1]);
                acc[i][j][0] += float(lo) * (dx[i] * dw[j][0]) + sx[i] * mw[j][0];
                acc[i][j][1] += float(hi) * (dx[i] * dw[j][1]) + sx[i] * mw[j][1];
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int index = block * 32 + 8 * i + r;
        if (index >= count) continue;
        int target = slots ? slots[index] : index;
        if (target < 0) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float *p = dst + target * rows + tx * 32 + j * 8 + c;
            p[0] = acc[i][j][0];
            p[1] = acc[i][j][1];
        }
    }
}

// mode 0: dense, 1: gather normalized rows by assignment, 2: SiLU(gate)*up.
extern "C" __global__ void moe_pack_f16(moe::HalfPacket *out, const float *input, const int *slots,
                                     int width, int count, int ranks, int mode) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 4;
    int lane = threadIdx.x % 32, k = blockIdx.y;
    int src = mode == 1 ? max(slots[row], 0) / ranks : min(row, count - 1);
    const float *base = input + src * (mode == 2 ? width * 2 : width);
    moe::HalfPacket &p = out[(row / 8) * (width / 32) + k];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = k * 32 + 8 * j + (lane % 4) * 2;
        float a = base[c], b = base[c + 1];
        if (mode == 2) {
            a = a / (1 + expf(-a)) * base[width + c];
            b = b / (1 + expf(-b)) * base[width + c + 1];
        }
        p.f[j][lane] = tensor_prefill::pack(a, b);
    }
}

extern "C" __global__ void moe_gemm_f16(const moe::HalfPacket *__restrict__ x, const moe::HalfPacket *__restrict__ w,
                                    float *__restrict__ dst, const moe::Tile *tiles, const int *slots,
                                    int width, int rows, int count) {
    int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4 * 2;
    int tx = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (tx >= rows / 32) return;
    int block = blockIdx.y, steps = width / 32;
    if (tiles) w += tiles[block].expert * (rows / 8) * steps;
    x += block * 4 * steps;
    w += tx * 4 * steps;
    tensor_prefill::Four acc[2][4] = {};
    for (int k = 0; k < steps; ++k) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = x[i * steps + k].f[j][lane];
                b[i] = w[i * steps + k].f[j][lane];
            }
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int l = 0; l < 4; ++l)
                    tensor_prefill::mma(acc[i][l], a[i*2], a[i*2+1], b[l]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int index = block * 32 + 8 * i + r;
        if (index >= count) continue;
        int target = slots ? slots[index] : index;
        if (target < 0) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float *p = dst + target * rows + tx * 32 + j * 8 + c;
            p[0] = acc[i / 2][j].x[(i % 2) * 2];
            p[1] = acc[i / 2][j].x[(i % 2) * 2 + 1];
        }
    }
}

// Add in routing-rank order before the next RMS normalization.
extern "C" __global__ void moe_norm(float *residual, const float *values, const float *weights,
                                    float *output, const float *norm, int width, int ranks,
                                    float epsilon, float scale) {
    int t = blockIdx.x, j = threadIdx.x;
    float *x = residual + t * width;
    float sum = 0;
    for (int c = j; c < width; c += blockDim.x) {
        float v = x[c];
        if (values) {
            float add = 0;
            if (weights) {
                for (int i = 0; i < ranks; ++i)
                    add += values[(t * ranks + i) * width + c] * weights[t * ranks + i];
            } else add = values[t * width + c];
            v += scale * add;
            x[c] = v;
        }
        sum += v * v;
    }
    if (!output) return;
    __shared__ float partial[8];
    sum = sum_warp(sum);
    if (!(j % 32)) partial[j / 32] = sum;
    __syncthreads();
    float total = sum_warp(j % 32 < 8 ? partial[j % 32] : 0);
    float factor = 1.f / sqrtf(__shfl_sync(0xffffffff, total, 0) / width + epsilon);
    for (int c = j; c < width; c += blockDim.x)
        output[t * width + c] = x[c] * factor * norm[c];
}

// The router weights are FP32. Share one row across eight tokens.
extern "C" __global__ void moe_scores(const float *x, const float *router, float *out,
                                      int width, int count, int experts) {
    int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= experts) return;
    int t = blockIdx.y * 8;
    float sums[8] = {};
    for (int i = lane; i < width; i += 32) {
        float a = router[row * width + i];
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            sums[j] += a * x[min(t+j, count-1) * width + i];
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v = sum_warp(sums[j]);
        if (!lane && t+j < count) out[(t+j) * experts + row] = v;
    }
}
