// dflash2: tree_verify - the tree-aware GDN Conv1D + SiLU + L2-norm (banner 2): gdn_conv_l2_tree_kernel.

#pragma once

// ============================================================================
// 2. Tree-Aware GDN Conv1D (d_conv=4) + SiLU + L2-Norm (read-only hist)
// ============================================================================
__global__ void __launch_bounds__(S) gdn_conv_l2_tree_kernel(
    const float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
    float* __restrict__ h, int C, int qk_heads, float eps, const int32_t* __restrict__ d_parent) {
    __shared__ float part[S / 32];
    const int bx = (int) blockIdx.x;
    const int u = (int) blockIdx.y;
    const int c = bx * S + threadIdx.x;

    const int p1 = d_parent[u];
    const int p2 = p1 >= 0 ? d_parent[p1] : -1;
    const int p3 = p2 >= 0 ? d_parent[p2] : -1;

    const float x = qkv[(size_t) u * C + c];
    const float v2 = p1 >= 0 ? qkv[(size_t) p1 * C + c] : hist[c * 3 + 2];
    const float v1 = p2 >= 0 ? qkv[(size_t) p2 * C + c] : (p1 >= 0 ? hist[c * 3 + 2] : hist[c * 3 + 1]);
    const float v0 = p3 >= 0 ? qkv[(size_t) p3 * C + c]
                             : (p2 >= 0 ? hist[c * 3 + 2] : (p1 >= 0 ? hist[c * 3 + 1] : hist[c * 3 + 0]));

    const float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + __expf(-sum));
    if (bx < qk_heads) {
        float sq = y * y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) u * C + c] = y;
}

