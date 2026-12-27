#include <metal_stdlib>
using namespace metal;

struct Shape {
    uint blocks;
    uint rows;
    uint quantized;
};

// One SIMD group owns a vocabulary row. Lane i reads every 32nd Q8_0 block.
// The bridge has grouped the codes by char4 within each row.
kernel void project(device const char4 *weights [[buffer(0)]],
                    device const char *input [[buffer(1)]],
                    device const float *scales [[buffer(2)]],
                    device float *logits [[buffer(3)]],
                    constant Shape &shape [[buffer(4)]],
                    uint index [[thread_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint row = index / 32;
    if (row >= shape.rows) return;
    device const half *d = reinterpret_cast<device const half *>(weights + shape.rows * shape.blocks * 8);
    device const char4 *w = weights + row * shape.blocks * 8;
    float sum = 0;
    for (uint block = lane; block < shape.blocks; block += 32) {
        float scale = float(d[row * shape.blocks + block]);
        float product = 0;
        if (shape.quantized) {
            device const auto *x = reinterpret_cast<device const char4 *>(input) + 8 * block;
            for (uint i = 0; i < 8; i++)
                product += dot(float4(w[i * shape.blocks + block]), float4(x[i]));
            scale *= scales[block];
        } else {
            device const auto *x = reinterpret_cast<device const float4 *>(input) + 8 * block;
            for (uint i = 0; i < 8; i++)
                product += dot(float4(w[i * shape.blocks + block]), x[i]);
        }
        sum += scale * product;
    }
    float score = simd_sum(sum);
    if (lane == 0) logits[row] = score;
}
