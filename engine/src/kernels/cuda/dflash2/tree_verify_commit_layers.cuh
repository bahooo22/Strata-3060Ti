// dflash2: tree_verify - the batched GDN tree commit (banner 5): gdn_tree_conv_commit_layers_kernel, the kCommit constants and gdn_tree_state_commit_layers_kernel.

#pragma once

// ============================================================================
// 5. Batched GDN Tree Commit (Conv + State along arbitrary path[0..n_keep-1])
// ============================================================================
__global__ void __launch_bounds__(256) gdn_tree_conv_commit_layers_kernel(
    float* __restrict__ state_base, int64_t state_layer_stride, int64_t conv_offset,
    const float* __restrict__ qkv_base, int64_t qkv_layer_stride, int C,
    const int32_t* __restrict__ d_tc) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int layer = (int) blockIdx.y;
    if (c >= C) return;
    const int n = d_tc[0];
    if (n <= 0) return;

    float* hist = state_base + (size_t) layer * state_layer_stride + conv_offset;
    const float* qkv = qkv_base + (size_t) layer * qkv_layer_stride;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;
        if (src < 3) {
            seq[j] = hist[c * 3 + src];
        } else {
            const int node = d_tc[2 + (src - 3)];
            seq[j] = qkv[(size_t) node * C + c];
        }
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

constexpr int kCommitCols = 32;
constexpr int kCommitRG = 4;
constexpr int kCommitRPG = S / kCommitRG;

__global__ void __launch_bounds__(kCommitCols * kCommitRG) gdn_tree_state_commit_layers_kernel(
    float* __restrict__ state_base, int64_t state_layer_stride,
    const float* __restrict__ h_base, int64_t h_layer_stride,
    const float* __restrict__ gate_base, const float* __restrict__ beta_base, int64_t gb_layer_stride,
    int C, int h_k, int h_v, const int32_t* __restrict__ d_tc) {
    const int n = d_tc[0];
    if (n <= 0) return;
    const int head = (int) blockIdx.x;
    const int col_blk = (int) blockIdx.y;
    const int layer = (int) blockIdx.z;
    const int col_local = threadIdx.x;
    const int rg = threadIdx.y;
    const int tid = rg * kCommitCols + col_local;
    const int col = col_blk * kCommitCols + col_local;

    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;

    float* state = state_base + (size_t) layer * state_layer_stride;
    const float* hbuf = h_base + (size_t) layer * h_layer_stride;
    const float* gate = gate_base + (size_t) layer * gb_layer_stride;
    const float* beta = beta_base + (size_t) layer * gb_layer_stride;

    __shared__ float sk[S];
    __shared__ float red[kCommitRG][kCommitCols];

    float s[kCommitRPG];
    float* base = state + ((size_t) (rg * kCommitRPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < kCommitRPG; ++r) s[r] = base[r * row_stride];

    for (int k = 0; k < n; ++k) {
        const int node = d_tc[2 + k];
        const float* ht = hbuf + (size_t) node * C;
        __syncthreads();
        sk[tid] = ht[qk + qh * S + tid];
        __syncthreads();
        const float g = __expf(gate[(size_t) node * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < kCommitRPG; ++r) kv = fmaf(s[r], sk[rg * kCommitRPG + r], kv);
        red[rg][col_local] = kv;
        __syncthreads();
        const float kv_col = red[0][col_local] + red[1][col_local] + red[2][col_local] + red[3][col_local];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) node * h_v + head];
#pragma unroll
        for (int r = 0; r < kCommitRPG; ++r) s[r] = fmaf(g, s[r], sk[rg * kCommitRPG + r] * delta);
    }
#pragma unroll
    for (int r = 0; r < kCommitRPG; ++r) base[r * row_stride] = s[r];
}

