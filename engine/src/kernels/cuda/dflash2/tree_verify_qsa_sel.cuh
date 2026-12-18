// dflash2: tree_verify - the QSA tree ancestor cell append (banner 4): qsa_tree_fill_sel_steps/remap_sel_ids/append_ancestors kernels.

#pragma once

// ============================================================================
// 4. QSA Tree Ancestor Cell Append (zero change to qsa_decode_attn.cu!)
// ============================================================================
__global__ void __launch_bounds__(32) qsa_tree_fill_sel_steps_kernel(
    const int32_t* __restrict__ step_in, int32_t* __restrict__ step_attn,
    const uint32_t* __restrict__ d_anc_mask, int T, int32_t idx_block, int32_t w_max) {
    const int u = (int) threadIdx.x;
    if (u >= T) return;
    const int32_t pos0 = step_in[kStepPos];
    const int32_t depth = __popc(d_anc_mask[u]);
    const int32_t pos_u = pos0 + depth;
    const int32_t n_kv = pos_u + 1;
    const int32_t n_bid = n_kv / idx_block;
    const int32_t width = (n_kv < w_max) ? n_kv : w_max;
    int32_t* st_out = step_attn + u * kStepCount;
    st_out[kStepPos]   = pos_u;
    st_out[kStepNKv]   = n_kv;
    st_out[kStepNBid]  = n_bid;
    st_out[kStepWidth] = width;
}

__global__ void __launch_bounds__(256) qsa_tree_remap_sel_ids_kernel(
    int32_t* __restrict__ sel, const int32_t* __restrict__ step_in,
    const int32_t* __restrict__ step_attn, const uint32_t* __restrict__ d_anc_mask,
    int64_t cap) {
    const int u = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int32_t pos0 = step_in[kStepPos];
    const int32_t width = step_attn[u * kStepCount + kStepWidth];
    __shared__ int32_t s_anc[32];
    const uint32_t inc = d_anc_mask[u] | (1u << u);
    if (tid < 32) {
        if ((inc >> tid) & 1u) {
            const int ord = __popc(inc & ((1u << tid) - 1u));
            s_anc[ord] = tid;
        }
    }
    __syncthreads();
    int32_t* row = sel + (size_t) u * cap;
    for (int j = tid; j < width; j += 256) {
        const int32_t c = row[j];
        if (c >= pos0) {
            const int d = c - pos0;
            if (d < 32) row[j] = pos0 + s_anc[d];
        }
    }
}

__global__ void __launch_bounds__(32) qsa_tree_append_ancestors_kernel(
    int32_t* __restrict__ sel, const int32_t* __restrict__ step_in, int32_t* __restrict__ step_attn,
    const uint32_t* __restrict__ d_anc_mask, int64_t cap) {
    const int u = (int) blockIdx.x;
    const int lane = threadIdx.x;
    const int32_t pos0 = step_in[kStepPos];   // node 0's staging cell == pos0
    const int32_t* st_in = step_in + u * kStepCount;
    int32_t* st_out = step_attn + u * kStepCount;
    const int32_t w_hist = st_in[kStepWidth];
    const uint32_t inc = d_anc_mask[u] | (1u << u);

    if (lane < (int) gridDim.x && ((inc >> lane) & 1u)) {
        const int ord = __popc(inc & ((1u << lane) - 1u));
        const int dst = w_hist + ord;
        if (dst < (int) cap) sel[(size_t) u * cap + dst] = pos0 + lane;
    }
    if (lane == 0) {
        const int n_inc = __popc(inc);
        const int w_tot = (w_hist + n_inc <= (int) cap) ? (w_hist + n_inc) : (int) cap;
        st_out[kStepPos] = st_in[kStepPos];
        st_out[kStepNKv] = st_in[kStepNKv];
        st_out[kStepNBid] = st_in[kStepNBid];
        st_out[kStepWidth] = w_tot;
    }
}

