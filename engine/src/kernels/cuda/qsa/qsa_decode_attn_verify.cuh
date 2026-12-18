// qsa: qsa_decode_attn - the shared-verify anonymous namespace: kVerifyShareMax/kVerifyMGrp, load_v1_shared, verify_reduce_g, attn_verify_shared_chunk_kernel and attn_verify_shared_merge_kernel.

#pragma once

namespace {

constexpr int kVerifyShareMax = 9;
constexpr int kVerifyMGrp = 2;   // 2 verify rows/CTA: 20-30 KiB SMEM, 0 reg spills, 2x less KV reads, full SM occupancy

__device__ __forceinline__ float verify_reduce_g(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}

__device__ __forceinline__ int verify_head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

template <int KV_MODE>
__device__ __forceinline__ float load_v1_shared(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(__ldg(p.v_pool + row * HD + d)));
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(__ldg(p.v_scale + row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP)));
        return Q8_CODE(p, __ldg(p.v_q + row * HD + d)) * sc;
    } else {
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float sc = __half2float(__ushort_as_half(__ldg(&blk->d)));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = __ldg(blk->qs + j);
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * sc;
    }
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS)
attn_verify_shared_chunk_kernel(const float* q_, QsaAttnPools p,
                                const int32_t* shared_ids_,
                                const int32_t* d_shared_n_,
                                const int32_t* steps_,
                                int n_kv_heads, int page_size, float scale,
                                float* part_acc_,
                                float* part_m_,
                                float* part_l_,
                                int n_chunks, int n_q, long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 q = q_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 shared_ids = shared_ids_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 d_shared_n = d_shared_n_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 steps = steps_;
    float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int m0 = (int) blockIdx.z * kVerifyMGrp;
    const int nm = min(kVerifyMGrp, n_q - m0);
    if (nm <= 0) return;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_head = n_kv_heads * G;
    const int slot = kvh * n_chunks + chunk;

    const int raw_ids = __ldg(d_shared_n);
    const int max_ids = n_chunks * CHUNK;
    const int n_ids = raw_ids < max_ids ? raw_ids : max_ids;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    if (n_here <= 0) {
        if (t < G) {
            for (int mi = 0; mi < nm; ++mi) {
                const int m = m0 + mi;
                part_m[(size_t) m * scratch_stride + slot * G + t] = -FLT_MAX;
                part_l[(size_t) m * scratch_stride + slot * G + t] = 0.0f;
            }
        }
        return;
    }

    __shared__ __align__(16) float sq[kVerifyMGrp][G][HD];   // 16 KiB (G=8) / 24 KiB (G=12)
    __shared__ float sp[kVerifyMGrp][G][CHUNK];              //  4 KiB (G=8) /  6 KiB (G=12)
    __shared__ long long srow[CHUNK];
    __shared__ int32_t scell[CHUNK];
    __shared__ int32_t s_max_pos[kVerifyMGrp];

    // Stage nm verify queries for this KV head into SMEM (0 global Q reads inside score loop!)
    for (int mi = 0; mi < nm; ++mi) {
        const float* qm = q + (size_t) (m0 + mi) * (size_t) n_head * HD + (size_t) (kvh * G) * HD;
        for (int i = t; i < G * HD; i += THREADS) sq[mi][i / HD][i % HD] = qm[i];
    }
    if (t < CHUNK) {
        long long r = -1;
        int32_t cell = 0x7fffffff;
        if (t < n_here) {
            cell = __ldg(shared_ids + c0 + t);
            const long long page = (long long) __ldg(p.page_table + cell / page_size);
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
        scell[t] = cell;
    }
    if (t < nm) s_max_pos[t] = __ldg(steps + (size_t) (m0 + t) * kStepCount + kStepPos);
    __syncthreads();

    // Score pass: load each K cell ONCE into registers and evaluate nm verify rows from SMEM using 16-shuffle reduce
    const int hd = verify_head_of_lane(lane);
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) {
                for (int mi = 0; mi < nm; ++mi) sp[mi][lane][c] = -FLT_MAX;
            }
            continue;
        }
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
        const int32_t cell_pos = scell[c];
        for (int mi = 0; mi < nm; ++mi) {
            if (cell_pos > s_max_pos[mi]) {
                if (lane < G) sp[mi][lane][c] = -FLT_MAX;
                continue;
            }
            float part[16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[mi][h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[mi][h][lane * 8 + 4]);
                part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            }
#pragma unroll
            for (int h = G; h < 16; ++h) part[h] = 0.0f;
            const float s = verify_reduce_g(part, lane);
            if ((lane & 1) == 0 && hd < G) sp[mi][hd][c] = s * scale;
        }
    }
    __syncthreads();

    // Per-(verify row, head) chunk softmax; reuse sq storage for cell-major probabilities spt[mi][c][h]
    float (*const spt)[CHUNK][G] = reinterpret_cast<float (*)[CHUNK][G]>(&sq[0][0][0]);
    const int total_mh = nm * G;
    for (int mh = warp; mh < total_mh; mh += WARPS) {
        const int mi = mh / G;
        const int h = mh % G;
        const int m = m0 + mi;
        const float a = sp[mi][h][lane];
        const float b = sp[mi][h][lane + 32];
        const float mx = warp_max(fmaxf(a, b));
        const bool va = (lane < n_here && srow[lane] >= 0 && scell[lane] <= s_max_pos[mi] && a > -FLT_MAX * 0.5f);
        const bool vb = (lane + 32 < n_here && srow[lane + 32] >= 0 && scell[lane + 32] <= s_max_pos[mi] && b > -FLT_MAX * 0.5f);
        const float ea = va ? __expf(a - mx) : 0.0f;
        const float eb = vb ? __expf(b - mx) : 0.0f;
        spt[mi][lane][h] = ea;
        spt[mi][lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) {
            part_m[(size_t) m * scratch_stride + slot * G + h] = (l > 0.0f) ? mx : -FLT_MAX;
            part_l[(size_t) m * scratch_stride + slot * G + h] = l;
        }
    }
    __syncthreads();

    // Value accumulation: load each V element ONCE across nm verify rows (0 register spills, 4-cell ILP)
    float acc[kVerifyMGrp][G];
#pragma unroll
    for (int mi = 0; mi < kVerifyMGrp; ++mi)
#pragma unroll
        for (int h = 0; h < G; ++h) acc[mi][h] = 0.0f;
    int c = 0;
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1_shared<KV_MODE>(p, r0, t);
        const float v1 = load_v1_shared<KV_MODE>(p, r1, t);
        const float v2 = load_v1_shared<KV_MODE>(p, r2, t);
        const float v3 = load_v1_shared<KV_MODE>(p, r3, t);
        for (int mi = 0; mi < nm; ++mi) {
            fold_cell<G>(acc[mi], spt[mi][c + 0], v0);
            fold_cell<G>(acc[mi], spt[mi][c + 1], v1);
            fold_cell<G>(acc[mi], spt[mi][c + 2], v2);
            fold_cell<G>(acc[mi], spt[mi][c + 3], v3);
        }
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        const float v = load_v1_shared<KV_MODE>(p, srow[c], t);
        for (int mi = 0; mi < nm; ++mi) fold_cell<G>(acc[mi], spt[mi][c], v);
    }
    for (int mi = 0; mi < nm; ++mi) {
        float* dst = part_acc + (size_t) (m0 + mi) * scratch_stride;
#pragma unroll
        for (int h = 0; h < G; ++h) dst[((size_t) slot * G + h) * HD + t] = acc[mi][h];
    }
}

__global__ void __launch_bounds__(HD)
attn_verify_shared_merge_kernel(const float* part_acc_,
                                const float* part_m_,
                                const float* part_l_,
                                const int32_t* d_shared_n_,
                                int n_chunks, float* attn_,
                                long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    const float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    const float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 d_shared_n = d_shared_n_;
    float* STRATA_PDL_RESTRICT_SM90 attn = attn_;
    const int head = blockIdx.x;
    const int m = blockIdx.y;
    const int n_head = gridDim.x;
    const int kvh = head / G;
    const int h = head % G;
    const int d = threadIdx.x;
    const int n_ids = __ldg(d_shared_n);
    const int n_act = n_ids > 0 ? min(n_chunks, (n_ids + CHUNK - 1) / CHUNK) : 0;

    part_acc += (size_t) m * scratch_stride;
    part_m += (size_t) m * scratch_stride;
    part_l += (size_t) m * scratch_stride;
    attn += (size_t) m * (size_t) n_head * HD;

    float M = -FLT_MAX;
    for (int c = 0; c < n_act; ++c) {
        const int slot = kvh * n_chunks + c;
        M = fmaxf(M, part_m[slot * G + h]);
    }
    float L = 0.0f;
    float out = 0.0f;
    if (M > -FLT_MAX * 0.5f) {
        for (int c = 0; c < n_act; ++c) {
            const int slot = kvh * n_chunks + c;
            const float mc = part_m[slot * G + h];
            const float lc = part_l[slot * G + h];
            if (lc > 0.0f && mc > -FLT_MAX * 0.5f) {
                const float w = __expf(mc - M);
                L = fmaf(lc, w, L);
                out = fmaf(part_acc[((size_t) slot * G + h) * HD + d], w, out);
            }
        }
    }
    attn[(size_t) head * HD + d] = L > 0.0f ? (out / L) : 0.0f;
}

}  // namespace
