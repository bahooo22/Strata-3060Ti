// dflash2: tree_verify - the in-place QSA KV / indexer / tap compaction (banner 6): qsa_tree_compact_kv_layers_kernel, qsa_tree_compact_idx_raw_layers_kernel and tap_tree_compact_kernel.

#pragma once

// ============================================================================
// 6. In-Place QSA KV / Indexer / Tap Compaction (safe since path[k] >= k)
// ============================================================================
__global__ void __launch_bounds__(256) qsa_tree_compact_kv_layers_kernel(
    QsaTreeKvLayers layers, int kv_heads, int head_dim, int page_size,
    const int32_t* __restrict__ d_tc) {
    const int n_keep = d_tc[0];
    if (n_keep <= 1) return;
    const int qi = (int) blockIdx.y;
    const int h = (int) blockIdx.x;
    const int d = (int) threadIdx.x;
    const int32_t pos0 = d_tc[1];
    const int mode = layers.mode[qi];
    const int32_t* table = layers.page_table[qi];

    // Branch on CTA-uniform `mode` outside the loop so each mode only holds its own pointers live (0 spills on sm_75..120).
    if (mode == 0) {
        uint16_t* kp = layers.k_pool[qi];
        uint16_t* vp = layers.v_pool[qi];
        uint16_t* hkp = layers.host[qi].k_pool;
        uint16_t* hvp = layers.host[qi].v_pool;
        for (int k = 1; k < n_keep; ++k) {
            const int src_node = d_tc[2 + k];
            if (src_node != k) {
                const int32_t p_src = pos0 + src_node, p_dst = pos0 + k;
                const int32_t sb = p_src / page_size, so = p_src % page_size;
                const int32_t db = p_dst / page_size, doff = p_dst % page_size;
                const long long pg_s = (long long) table[sb], pg_d = (long long) table[db];
                if (pg_s >= 0 && pg_d >= 0) {
                    const long long rs = (pg_s * kv_heads + h) * page_size + so;
                    const long long rd = (pg_d * kv_heads + h) * page_size + doff;
                    for (int i = d; i < head_dim; i += 256) {
                        kp[rd * head_dim + i] = kp[rs * head_dim + i];
                        vp[rd * head_dim + i] = vp[rs * head_dim + i];
                    }
                }
                if (hkp != nullptr) {
                    const long long hrs = ((long long) sb * kv_heads + h) * page_size + so;
                    const long long hrd = ((long long) db * kv_heads + h) * page_size + doff;
                    for (int i = d; i < head_dim; i += 256) {
                        hkp[hrd * head_dim + i] = hkp[hrs * head_dim + i];
                        hvp[hrd * head_dim + i] = hvp[hrs * head_dim + i];
                    }
                }
            }
            __syncthreads();
        }
    } else if (mode == 1) {
        const int groups = head_dim / kKvQ8Group;
        int8_t* kq = layers.k_q[qi];
        int8_t* vq = layers.v_q[qi];
        uint16_t* ks = layers.k_scale[qi];
        uint16_t* vs = layers.v_scale[qi];
        int8_t* hkq = layers.host[qi].k_q;
        int8_t* hvq = layers.host[qi].v_q;
        uint16_t* hks = layers.host[qi].k_scale;
        uint16_t* hvs = layers.host[qi].v_scale;
        for (int k = 1; k < n_keep; ++k) {
            const int src_node = d_tc[2 + k];
            if (src_node != k) {
                const int32_t p_src = pos0 + src_node, p_dst = pos0 + k;
                const int32_t sb = p_src / page_size, so = p_src % page_size;
                const int32_t db = p_dst / page_size, doff = p_dst % page_size;
                const long long pg_s = (long long) table[sb], pg_d = (long long) table[db];
                if (pg_s >= 0 && pg_d >= 0) {
                    const long long rs = (pg_s * kv_heads + h) * page_size + so;
                    const long long rd = (pg_d * kv_heads + h) * page_size + doff;
                    for (int i = d; i < head_dim; i += 256) {
                        kq[rd * head_dim + i] = kq[rs * head_dim + i];
                        vq[rd * head_dim + i] = vq[rs * head_dim + i];
                    }
                    if (d < groups) {
                        ks[rd * groups + d] = ks[rs * groups + d];
                        vs[rd * groups + d] = vs[rs * groups + d];
                    }
                }
                if (hkq != nullptr) {
                    const long long hrs = ((long long) sb * kv_heads + h) * page_size + so;
                    const long long hrd = ((long long) db * kv_heads + h) * page_size + doff;
                    for (int i = d; i < head_dim; i += 256) {
                        hkq[hrd * head_dim + i] = hkq[hrs * head_dim + i];
                        hvq[hrd * head_dim + i] = hvq[hrs * head_dim + i];
                    }
                    if (d < groups) {
                        hks[hrd * groups + d] = hks[hrs * groups + d];
                        hvs[hrd * groups + d] = hvs[hrs * groups + d];
                    }
                }
            }
            __syncthreads();
        }
    } else if (mode == 2) {
        const int q4_bytes = (head_dim / 32) * 18;
        uint8_t* kq4 = layers.k_q4[qi];
        uint8_t* vq4 = layers.v_q4[qi];
        uint8_t* hkq4 = layers.host[qi].k_q4;
        uint8_t* hvq4 = layers.host[qi].v_q4;
        for (int k = 1; k < n_keep; ++k) {
            const int src_node = d_tc[2 + k];
            if (src_node != k) {
                const int32_t p_src = pos0 + src_node, p_dst = pos0 + k;
                const int32_t sb = p_src / page_size, so = p_src % page_size;
                const int32_t db = p_dst / page_size, doff = p_dst % page_size;
                const long long pg_s = (long long) table[sb], pg_d = (long long) table[db];
                if (pg_s >= 0 && pg_d >= 0) {
                    const long long rs = (pg_s * kv_heads + h) * page_size + so;
                    const long long rd = (pg_d * kv_heads + h) * page_size + doff;
                    for (int i = d; i < q4_bytes; i += 256) {
                        kq4[rd * q4_bytes + i] = kq4[rs * q4_bytes + i];
                        vq4[rd * q4_bytes + i] = vq4[rs * q4_bytes + i];
                    }
                }
                if (hkq4 != nullptr) {
                    const long long hrs = ((long long) sb * kv_heads + h) * page_size + so;
                    const long long hrd = ((long long) db * kv_heads + h) * page_size + doff;
                    for (int i = d; i < q4_bytes; i += 256) {
                        hkq4[hrd * q4_bytes + i] = hkq4[hrs * q4_bytes + i];
                        hvq4[hrd * q4_bytes + i] = hvq4[hrs * q4_bytes + i];
                    }
                }
            }
            __syncthreads();
        }
    } else if (mode == 3) {
        const int groups = head_dim / kKvQ8Group;
        const int q4_bytes = (head_dim / 32) * 18;
        int8_t* kq = layers.k_q[qi];
        uint16_t* ks = layers.k_scale[qi];
        uint8_t* vq4 = layers.v_q4[qi];
        int8_t* hkq = layers.host[qi].k_q;
        uint16_t* hks = layers.host[qi].k_scale;
        uint8_t* hvq4 = layers.host[qi].v_q4;
        for (int k = 1; k < n_keep; ++k) {
            const int src_node = d_tc[2 + k];
            if (src_node != k) {
                const int32_t p_src = pos0 + src_node, p_dst = pos0 + k;
                const int32_t sb = p_src / page_size, so = p_src % page_size;
                const int32_t db = p_dst / page_size, doff = p_dst % page_size;
                const long long pg_s = (long long) table[sb], pg_d = (long long) table[db];
                if (pg_s >= 0 && pg_d >= 0) {
                    const long long rs = (pg_s * kv_heads + h) * page_size + so;
                    const long long rd = (pg_d * kv_heads + h) * page_size + doff;
                    for (int i = d; i < head_dim; i += 256) kq[rd * head_dim + i] = kq[rs * head_dim + i];
                    if (d < groups) ks[rd * groups + d] = ks[rs * groups + d];
                    for (int i = d; i < q4_bytes; i += 256) vq4[rd * q4_bytes + i] = vq4[rs * q4_bytes + i];
                }
                const long long hrs = ((long long) sb * kv_heads + h) * page_size + so;
                const long long hrd = ((long long) db * kv_heads + h) * page_size + doff;
                if (hkq != nullptr) {
                    for (int i = d; i < head_dim; i += 256) hkq[hrd * head_dim + i] = hkq[hrs * head_dim + i];
                    if (d < groups) hks[hrd * groups + d] = hks[hrs * groups + d];
                }
                if (hvq4 != nullptr) {
                    for (int i = d; i < q4_bytes; i += 256) hvq4[hrd * q4_bytes + i] = hvq4[hrs * q4_bytes + i];
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(128) qsa_tree_compact_idx_raw_layers_kernel(
    float* __restrict__ idx_raw_base, int64_t layer_stride, int id_dim,
    const int32_t* __restrict__ d_tc) {
    const int n_keep = d_tc[0];
    if (n_keep <= 1) return;
    const int qi = (int) blockIdx.x;
    const int d = threadIdx.x;
    float* layer = idx_raw_base + (size_t) qi * layer_stride;
    for (int k = 1; k < n_keep; ++k) {
        const int src_node = d_tc[2 + k];
        if (src_node != k && d < id_dim) layer[(size_t) k * id_dim + d] = layer[(size_t) src_node * id_dim + d];
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) tap_tree_compact_kernel(
    float* __restrict__ tap_dev, int64_t row_floats, const int32_t* __restrict__ d_tc) {
    const int n_keep = d_tc[0];
    if (n_keep <= 1) return;
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (int k = 1; k < n_keep; ++k) {
        const int src_node = d_tc[2 + k];
        if (src_node != k && idx < row_floats)
            tap_dev[(size_t) k * row_floats + idx] = tap_dev[(size_t) src_node * row_floats + idx];
        __syncthreads();
    }
}



