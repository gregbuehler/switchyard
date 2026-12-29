// One warp ranks the scores for one token. Only wholly resident, immutable
// layers use this kernel. Build the same descriptors the CPU would upload.
struct ExpertMatrices { Matrix gate, up, down; };
struct RoutedChoice { int id; float weight; };

extern "C" __global__ void route_experts(float *scores, int count, int k,
                                         const ExpertMatrices *experts, Tile *tiles,
                                         float *weights, RoutedChoice *choices) {
    int lane = threadIdx.x;
    bool invalid = false;
    for (int i = lane; i < count; i += 32)
        invalid |= !isfinite(scores[i]);
    bool bad = __any_sync(0xffffffff, invalid);
    int chosen = 0;
    float value = 0, peak = 0;
    for (int rank = 0; rank < k; rank++) {
        int id = count;
        float top = -1.0f / 0.0f;
        for (int i = lane; i < count; i += 32) {
            float score = scores[i];
            if (score > top) {
                id = i;
                top = score;
            }
        }
        #pragma unroll
        for (int delta = 16; delta; delta >>= 1) {
            int peer = __shfl_xor_sync(0xffffffff, id, delta);
            float other = __shfl_xor_sync(0xffffffff, top, delta);
            if (other > top || (other == top && peer < id)) {
                top = other;
                id = peer;
            }
        }
        if (!rank) peak = top;
        if (bad) id = rank;
        if (lane == rank) {
            chosen = id;
            value = bad ? 0 : expf(top - peak);
            scores[id] = -1.0f / 0.0f;
        }
        __syncwarp();
    }
    // Preserve the host's normalization order.
    float sum = 0;
    for (int i = 0; i < k; i++)
        sum += __shfl_sync(0xffffffff, value, i);
    if (lane < k) {
        ExpertMatrices m = experts[chosen];
        Tile tile = {m.gate, m.up, m.down, {0, -1, -1, -1}, {lane, -1, -1, -1}};
        tiles[lane] = tile;
        weights[lane] = bad ? 0 : value / sum;
        choices[lane] = {bad ? -1 : chosen, weights[lane]};
    }
}
