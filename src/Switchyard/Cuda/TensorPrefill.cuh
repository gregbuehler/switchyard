// Experimental FP16 Tensor Core prefill, width 128. Each warp covers 16
// query rows sharing one KV head. A row is one (position, query head).
// The two GEMMs accumulate in FP32. Only the operands are binary16.
namespace tensor_prefill {
using word = unsigned;
__device__ __forceinline__ void read4(const word *p, word (&a)[4]) {
    asm("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "l"(p));
}
struct Four { float x[4]; };

__device__ __forceinline__ word pack(float a, float b) {
    HalfKv lo, hi;
    lo = a;
    hi = b;
    return lo.bits | (word(hi.bits) << 16);
}

// m16n8k8 maps each group of four lanes to rows i and i+8. Each lane
// owns a pair of adjacent columns in both rows.
__device__ __forceinline__ void mma(Four &v, word a, word b, word c) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(v.x[0]), "+f"(v.x[1]), "+f"(v.x[2]), "+f"(v.x[3])
        : "r"(a), "r"(b), "r"(c));
}

__device__ __forceinline__ word transpose(word bits) {
    word result;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(result) : "r"(bits));
    return result;
}
}

extern "C" __global__ void tensor_prefill_split(const float *__restrict__ q, const HalfKv *__restrict__ history,
                                                 float *__restrict__ out, int first, int heads, int kvHeads, int n) {
    using namespace tensor_prefill;
    const int lane = threadIdx.x, row = lane / 4, pair = lane % 4;
    const int group = heads / kvHeads, base = blockIdx.x * 16, kv = blockIdx.y;
    const int end = first + min(n, (base + 15) / group + 1);
    const int stride = kvHeads * 128; // 32-bit words per K/V position
    const word *cache = (const word *)history + kv * 64;
    const float low = -3.402823466e+38F;
    int id[2], last[2];
    word query[2][16];
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int logical = base + row + 8 * r;
        id[r] = (logical / group) * heads + kv * group + logical % group;
        last[r] = first + logical / group;
        const float *input = q + min(id[r], n * heads - 1) * 128;
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            int i = k * 8 + 2 * pair;
            query[r][k] = pack(input[i], input[i + 1]);
        }
    }

    Four acc[16] = {};
    float peak[2] = {low, low}, mass[2] = {};
    for (int start = blockIdx.z * 16; start < end; start += gridDim.z * 16) {
        Four score[2] = {};
        const word *key[2];
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            // Keep the warp converged at both tails. Mask extra keys below.
            key[j] = cache + (long long)min(end - 1, start + row + 8 * j) * stride + pair;
            #pragma unroll
            for (int k = 0; k < 16; k++)
                mma(score[j], query[0][k], query[1][k], key[j][4 * k]);
        }

        word p[2][2];
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            float next = peak[r];
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float &s = score[k / 2].x[2 * r + k % 2];
                int t = start + 8 * (k / 2) + 2 * pair + k % 2;
                s = t <= last[r] && t < end ? s * 0.08838834764831845f : low;
                next = fmaxf(next, s);
            }
            next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, 1));
            next = fmaxf(next, __shfl_xor_sync(0xffffffff, next, 2));
            float factor = __expf(peak[r] - next);
            peak[r] = next;
            float sum = 0;
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                float x = __expf(score[j].x[2 * r] - next);
                float y = __expf(score[j].x[2 * r + 1] - next);
                p[r][j] = pack(x, y);
                sum += x + y;
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            mass[r] = mass[r] * factor + sum;
            #pragma unroll
            for (int k = 0; k < 16; k++) {
                acc[k].x[2 * r] *= factor;
                acc[k].x[2 * r + 1] *= factor;
            }
        }

        #pragma unroll
        for (int k = 0; k < 16; k += 4) {
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                // Each 128-wide KV row is 16-byte aligned. key already
                // includes pair, so add three more to load four adjacent
                // words per lane. Keep the original order of the sums.
                word v[4];
                read4(key[j] + stride / 2 + k * 4 + pair * 3, v);
                #pragma unroll
                for (int l = 0; l < 4; l++)
                    mma(acc[k + l], p[0][j], p[1][j], transpose(v[l]));
            }
        }
    }
    // Each split stores unnormalized output, maximum and mass. The first
    // n*heads*128 floats are reserved for the merged projection input.
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        if (id[r] >= n * heads) continue;
        float *dst = out + n * heads * 128 + (blockIdx.z * n * heads + id[r]) * 130;
        #pragma unroll
        for (int k = 0; k < 16; k++) {
            int col = k / 4 * 32 + 8 * pair + k % 4 * 2;
            dst[col] = acc[k].x[2 * r];
            dst[col + 1] = acc[k].x[2 * r + 1];
        }
        if (!pair) { dst[128] = peak[r]; dst[129] = mass[r]; }
    }
}

extern "C" __global__ void tensor_prefill_merge(float *out, int parts) {
    const int row = blockIdx.x, count = gridDim.x, col = threadIdx.x;
    const float *partial = out + count * 128 + row * 130;
    float peak = partial[128];
    for (int i = 1; i < parts; i++)
        peak = fmaxf(peak, partial[i * count * 130 + 128]);
    float value = 0, mass = 0;
    for (int i = 0; i < parts; i++) {
        const float *chunk = partial + i * count * 130;
        float factor = __expf(chunk[128] - peak);
        value += chunk[col] * factor;
        mass += chunk[129] * factor;
    }
    out[row * 128 + col] = value / mass;
}
