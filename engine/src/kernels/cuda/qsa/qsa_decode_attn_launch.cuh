// qsa: qsa_decode_attn - attn_kv_mode, attn_merge_v2, launch_merge, launch_chunks_batch and launch_merge_batch.

#pragma once

#if defined(STRATA_ATTN_PRE75_BUILT)
    // Phase 2: Scores. When PIPE_KV && KV_MODE==1 && !KV_FP8 && kSteps>1 and all 8 warp cells are valid,
    // overlap iteration (st+1)'s raw K/scale loads with iteration (st)'s FMAs and reduce12 shuffles.
    if constexpr (PIPE_KV && KV_MODE == 1 && !KV_FP8 && kSteps > 1) {
        bool all_warp_ok = (warp + WARPS * (kCellsPerWarp - 1) < n_here);
        if (all_warp_ok) {
#pragma unroll
            for (int k = 0; k < kCellsPerWarp; ++k) {
                if (srow[warp + WARPS * k] < 0) all_warp_ok = false;
            }
        }
        if (all_warp_ok) {
            const int sc_off = (lane * 8) / KV_Q8_GROUP;
            uint2 cur_kq[NC];
            uint16_t cur_ks[NC];
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const long long r = srow[warp + WARPS * j];
                cur_kq[j] = *reinterpret_cast<const uint2*>(p.k_q + r * HD + lane * 8);
                cur_ks[j] = p.k_scale[r * (HD / KV_Q8_GROUP) + sc_off];
            }
#pragma unroll
            for (int st = 0; st < kSteps; ++st) {
                uint2 nxt_kq[NC];
                uint16_t nxt_ks[NC];
                if (st + 1 < kSteps) {
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const long long nr = srow[warp + WARPS * ((st + 1) * NC + j)];
                        nxt_kq[j] = *reinterpret_cast<const uint2*>(p.k_q + nr * HD + lane * 8);
                        nxt_ks[j] = p.k_scale[nr * (HD / KV_Q8_GROUP) + sc_off];
                    }
                }
                float kk[NC][8];
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const float sc = __half2float(__ushort_as_half(cur_ks[j]));
                    const int8_t* bytes = reinterpret_cast<const int8_t*>(&cur_kq[j]);
#pragma unroll
                    for (int b = 0; b < 8; ++b) kk[j][b] = (float) bytes[b] * sc;
                }
                float pp[NC][16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
#pragma unroll
                    for (int j = 0; j < NC; ++j)
                        pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                   kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
#pragma unroll
                    for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                    const float sj = reduce12<DPP_>(pp[j], lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][warp + WARPS * (st * NC + j)] = sj * scale;
                }
                if (st + 1 < kSteps) {
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        cur_kq[j] = nxt_kq[j];
                        cur_ks[j] = nxt_ks[j];
                    }
                }
            }
            goto pipe_scores_done;
        }
    }

    for (int i = 0; i < kCellsPerWarp; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8_k_pipe<KV_MODE, KV_FP8>(p, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                const float sj = reduce12<DPP_>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8_k_pipe<KV_MODE, KV_FP8>(p, srow[c], lane * 8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float s = reduce12<DPP_>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    }

pipe_scores_done:
    __syncthreads();
    // Phase 3: per-head chunk max and exp-sum into padded cell-major spt[CHUNK][kSptStride].
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x<DPP_>(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum_x<DPP_>(ea + eb);
        if (lane == 0) {
            part_m[slot * G + h] = m;
            part_l[slot * G + h] = l;
        }
    }
    __syncthreads();

    // Phase 4: Value accumulation in exact ascending cell order (0-ULP).
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const auto fold = [&](int c, float v) {
        fold_cell<G>(acc, spt[c], v);
    };
    int c = 0;
    if constexpr (PIPE_KV && KV_MODE == 1 && !KV_FP8) {
        const int v_sc_off = t / KV_Q8_GROUP;
        if (c + 4 <= n_here) {
            const long long r0 = srow[0], r1 = srow[1], r2 = srow[2], r3 = srow[3];
            if ((r0 | r1 | r2 | r3) >= 0) {
                int8_t cq0 = p.v_q[r0 * HD + t], cq1 = p.v_q[r1 * HD + t];
                int8_t cq2 = p.v_q[r2 * HD + t], cq3 = p.v_q[r3 * HD + t];
                uint16_t cs0 = p.v_scale[r0 * (HD / KV_Q8_GROUP) + v_sc_off];
                uint16_t cs1 = p.v_scale[r1 * (HD / KV_Q8_GROUP) + v_sc_off];
                uint16_t cs2 = p.v_scale[r2 * (HD / KV_Q8_GROUP) + v_sc_off];
                uint16_t cs3 = p.v_scale[r3 * (HD / KV_Q8_GROUP) + v_sc_off];
                while (true) {
                    const int cn = c + 4;
                    bool has_next = (cn + 4 <= n_here);
                    int8_t nq0 = 0, nq1 = 0, nq2 = 0, nq3 = 0;
                    uint16_t ns0 = 0, ns1 = 0, ns2 = 0, ns3 = 0;
                    if (has_next) {
                        const long long nr0 = srow[cn], nr1 = srow[cn + 1], nr2 = srow[cn + 2], nr3 = srow[cn + 3];
                        if ((nr0 | nr1 | nr2 | nr3) >= 0) {
                            nq0 = p.v_q[nr0 * HD + t];
                            nq1 = p.v_q[nr1 * HD + t];
                            nq2 = p.v_q[nr2 * HD + t];
                            nq3 = p.v_q[nr3 * HD + t];
                            ns0 = p.v_scale[nr0 * (HD / KV_Q8_GROUP) + v_sc_off];
                            ns1 = p.v_scale[nr1 * (HD / KV_Q8_GROUP) + v_sc_off];
                            ns2 = p.v_scale[nr2 * (HD / KV_Q8_GROUP) + v_sc_off];
                            ns3 = p.v_scale[nr3 * (HD / KV_Q8_GROUP) + v_sc_off];
                        } else {
                            has_next = false;
                        }
                    }
                    const float v0 = (float) cq0 * __half2float(__ushort_as_half(cs0));
                    const float v1 = (float) cq1 * __half2float(__ushort_as_half(cs1));
                    const float v2 = (float) cq2 * __half2float(__ushort_as_half(cs2));
                    const float v3 = (float) cq3 * __half2float(__ushort_as_half(cs3));
                    fold(c, v0);
                    fold(c + 1, v1);
                    fold(c + 2, v2);
                    fold(c + 3, v3);
                    c = cn;
                    if (!has_next) break;
                    cq0 = nq0; cq1 = nq1; cq2 = nq2; cq3 = nq3;
                    cs0 = ns0; cs1 = ns1; cs2 = ns2; cs3 = ns3;
                }
            }
        }
    } else {
        for (; c + 4 <= n_here; c += 4) {
            const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const float v0 = load_v1_pipe<KV_MODE, KV_FP8>(p, r0, t);
            const float v1 = load_v1_pipe<KV_MODE, KV_FP8>(p, r1, t);
            const float v2 = load_v1_pipe<KV_MODE, KV_FP8>(p, r2, t);
            const float v3 = load_v1_pipe<KV_MODE, KV_FP8>(p, r3, t);
            fold(c, v0);
            fold(c + 1, v1);
            fold(c + 2, v2);
            fold(c + 3, v3);
        }
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        fold(c, load_v1_pipe<KV_MODE, KV_FP8>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE, int NC_, bool DPP_, bool KV_FP8, bool PIPE_KV>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel_pre75_pipe(
    const float* q, QsaAttnPools p, const int32_t* ids, const int32_t* step, int n_kv_heads, int page_size,
    float scale, float* part_acc, float* part_m, float* part_l, int n_chunks, int cap, long long scratch_stride,
    int skip_dead) {
    attn_chunk_pre75_pipe_body<KV_MODE, NC_, DPP_, KV_FP8, PIPE_KV>(
        q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap, scratch_stride,
        skip_dead);
}

template <int KV_MODE, int NC_, bool DPP_, bool KV_FP8, bool PIPE_KV>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_pre75_pipe_kernel(
    const float* q, QsaAttnLegacySlots ps, const int32_t* ids, const int32_t* step, int n_kv_heads, int page_size,
    float scale, float* part_acc, float* part_m, float* part_l, int n_chunks, int cap, long long scratch_stride,
    int skip_dead) {
    attn_chunk_pre75_pipe_body<KV_MODE, NC_, DPP_, KV_FP8, PIPE_KV>(
        q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap,
        scratch_stride, skip_dead);
}

template <int KV_MODE, int NC_, bool DPP_, bool PIPE_KV>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots64_pre75_pipe_kernel(
    const float* q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps, const int32_t* ids, const int32_t* step,
    int n_kv_heads, int page_size, float scale, float* part_acc, float* part_m, float* part_l, int n_chunks, int cap,
    long long stride, int skip_dead) {
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[blockIdx.z], ps.storage);
    attn_chunk_pre75_pipe_body<KV_MODE, NC_, DPP_, false, PIPE_KV>(
        q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap, stride, skip_dead);
}

template <int KV_MODE, int NC_, bool DPP_, bool KV_FP8, bool PIPE_KV>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_pre75_pipe_kernel(
    const float* q, QsaAttnPoolsRows rows, const int32_t* ids, const int32_t* step, int n_kv_heads, int page_size,
    float scale, float* part_acc, float* part_m, float* part_l, int n_chunks, int cap, long long scratch_stride,
    int skip_dead) {
    attn_chunk_pre75_pipe_body<KV_MODE, NC_, DPP_, KV_FP8, PIPE_KV>(
        q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap,
        scratch_stride, skip_dead);
}

#if defined(__HIPCC__)
constexpr int kPre75PipeNc = 8;
constexpr bool kPre75PipeDpp = true;
#else
constexpr int kPre75PipeNc = 2;
constexpr bool kPre75PipeDpp = false;
#endif

inline void launch_pre75_pipe_batch(int kv_mode, bool fp8, bool pipe_kv, int skip_dead, dim3 grid, cudaStream_t st,
                                    const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                    const int32_t* steps, int n_kv_heads, int page_size, float scale,
                                    float* part_acc, float* part_m, float* part_l, int n_chunks, int cap,
                                    long long stride) {
    if (kv_mode == kKvModeFp8) { kv_mode = 1; fp8 = true; }
    strata::dispatch::note("attn_chunk_pre75_pipe");
    if (kv_mode == 1) {
#if defined(STRATA_KV_FP8)
        if (fp8) {
            launch_pdl(attn_chunk_kernel_pre75_pipe<1, kPre75PipeNc, kPre75PipeDpp, true, false>, grid, dim3(THREADS),
                       0, st, q, pools, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks,
                       cap, stride, skip_dead);
            return;
        }
#else
        (void) fp8;
#endif
        if (pipe_kv)
            launch_pdl(attn_chunk_kernel_pre75_pipe<1, kPre75PipeNc, kPre75PipeDpp, false, true>, grid, dim3(THREADS),
                       0, st, q, pools, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks,
                       cap, stride, skip_dead);
        else
            launch_pdl(attn_chunk_kernel_pre75_pipe<1, kPre75PipeNc, kPre75PipeDpp, false, false>, grid, dim3(THREADS),
                       0, st, q, pools, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks,
                       cap, stride, skip_dead);
    } else if (kv_mode == 3) {
        launch_pdl(attn_chunk_kernel_pre75_pipe<3, kPre75PipeNc, kPre75PipeDpp, false, false>, grid, dim3(THREADS), 0,
                   st, q, pools, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap,
                   stride, skip_dead);
    } else if (kv_mode == 2) {
        launch_pdl(attn_chunk_kernel_pre75_pipe<2, kPre75PipeNc, kPre75PipeDpp, false, false>, grid, dim3(THREADS), 0,
                   st, q, pools, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap,
                   stride, skip_dead);
    } else if (kv_mode == kKvModeBf16) {
        launch_pdl(attn_chunk_kernel_pre75_pipe<kKvModeBf16, kPre75PipeNc, kPre75PipeDpp, false, false>, grid, dim3(THREADS), 0,
                   st, q, pools, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap,
                   stride, skip_dead);
    } else {
        launch_pdl(attn_chunk_kernel_pre75_pipe<0, kPre75PipeNc, kPre75PipeDpp, false, false>, grid, dim3(THREADS), 0,
                   st, q, pools, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l, n_chunks, cap,
                   stride, skip_dead);
    }
}

inline void launch_pre75_pipe_slots(int kv_mode, bool use64, bool fp8, bool pipe_kv, int skip_dead, dim3 grid,
                                    cudaStream_t st, const float* q, const QsaAttnLegacySlots& legacy,
                                    const QsaAttnSlotPtrs64& compact, const int32_t* ids, const int32_t* steps,
                                    int n_kv_heads, int page_size, float scale, float* part_acc, float* part_m,
                                    float* part_l, int n_chunks, int cap, long long stride) {
    if (kv_mode == kKvModeFp8) { kv_mode = 1; fp8 = true; }
    strata::dispatch::note("attn_chunk_pre75_pipe");
    if (use64) {
        if (kv_mode == 1) {
            if (pipe_kv)
                launch_pdl(attn_chunk_slots64_pre75_pipe_kernel<1, kPre75PipeNc, kPre75PipeDpp, true>, grid,
                           dim3(THREADS), 0, st, q, compact, ids, steps, n_kv_heads, page_size, scale, part_acc,
                           part_m, part_l, n_chunks, cap, stride, skip_dead);
            else
                launch_pdl(attn_chunk_slots64_pre75_pipe_kernel<1, kPre75PipeNc, kPre75PipeDpp, false>, grid,
                           dim3(THREADS), 0, st, q, compact, ids, steps, n_kv_heads, page_size, scale, part_acc,
                           part_m, part_l, n_chunks, cap, stride, skip_dead);
        } else if (kv_mode == 3) {
            launch_pdl(attn_chunk_slots64_pre75_pipe_kernel<3, kPre75PipeNc, kPre75PipeDpp, false>, grid,
                       dim3(THREADS), 0, st, q, compact, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
        } else if (kv_mode == 2) {
            launch_pdl(attn_chunk_slots64_pre75_pipe_kernel<2, kPre75PipeNc, kPre75PipeDpp, false>, grid,
                       dim3(THREADS), 0, st, q, compact, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
        } else if (kv_mode == kKvModeBf16) {
            launch_pdl(attn_chunk_slots64_pre75_pipe_kernel<kKvModeBf16, kPre75PipeNc, kPre75PipeDpp, false>, grid,
                       dim3(THREADS), 0, st, q, compact, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
        } else {
            launch_pdl(attn_chunk_slots64_pre75_pipe_kernel<0, kPre75PipeNc, kPre75PipeDpp, false>, grid,
                       dim3(THREADS), 0, st, q, compact, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
        }
        return;
    }
    if (kv_mode == 1) {
#if defined(STRATA_KV_FP8)
        if (fp8) {
            launch_pdl(attn_chunk_slots_pre75_pipe_kernel<1, kPre75PipeNc, kPre75PipeDpp, true, false>, grid,
                       dim3(THREADS), 0, st, q, legacy, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
            return;
        }
#else
        (void) fp8;
#endif
        if (pipe_kv)
            launch_pdl(attn_chunk_slots_pre75_pipe_kernel<1, kPre75PipeNc, kPre75PipeDpp, false, true>, grid,
                       dim3(THREADS), 0, st, q, legacy, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
        else
            launch_pdl(attn_chunk_slots_pre75_pipe_kernel<1, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                       dim3(THREADS), 0, st, q, legacy, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
    } else if (kv_mode == 3) {
        launch_pdl(attn_chunk_slots_pre75_pipe_kernel<3, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                   dim3(THREADS), 0, st, q, legacy, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                   n_chunks, cap, stride, skip_dead);
    } else if (kv_mode == 2) {
        launch_pdl(attn_chunk_slots_pre75_pipe_kernel<2, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                   dim3(THREADS), 0, st, q, legacy, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                   n_chunks, cap, stride, skip_dead);
    } else if (kv_mode == kKvModeBf16) {
        launch_pdl(attn_chunk_slots_pre75_pipe_kernel<kKvModeBf16, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                   dim3(THREADS), 0, st, q, legacy, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                   n_chunks, cap, stride, skip_dead);
    } else {
        launch_pdl(attn_chunk_slots_pre75_pipe_kernel<0, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                   dim3(THREADS), 0, st, q, legacy, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                   n_chunks, cap, stride, skip_dead);
    }
}

inline void launch_pre75_pipe_rows(int kv_mode, bool fp8, bool pipe_kv, int skip_dead, dim3 grid, cudaStream_t st,
                                   const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids,
                                   const int32_t* steps, int n_kv_heads, int page_size, float scale, float* part_acc,
                                   float* part_m, float* part_l, int n_chunks, int cap, long long stride) {
    if (kv_mode == kKvModeFp8) { kv_mode = 1; fp8 = true; }
    strata::dispatch::note("attn_chunk_pre75_pipe");
    if (kv_mode == 1) {
#if defined(STRATA_KV_FP8)
        if (fp8) {
            launch_pdl(attn_chunk_rows_pre75_pipe_kernel<1, kPre75PipeNc, kPre75PipeDpp, true, false>, grid,
                       dim3(THREADS), 0, st, q, rows, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
            return;
        }
#else
        (void) fp8;
#endif
        if (pipe_kv)
            launch_pdl(attn_chunk_rows_pre75_pipe_kernel<1, kPre75PipeNc, kPre75PipeDpp, false, true>, grid,
                       dim3(THREADS), 0, st, q, rows, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
        else
            launch_pdl(attn_chunk_rows_pre75_pipe_kernel<1, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                       dim3(THREADS), 0, st, q, rows, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m,
                       part_l, n_chunks, cap, stride, skip_dead);
    } else if (kv_mode == 3) {
        launch_pdl(attn_chunk_rows_pre75_pipe_kernel<3, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                   dim3(THREADS), 0, st, q, rows, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                   n_chunks, cap, stride, skip_dead);
    } else if (kv_mode == 2) {
        launch_pdl(attn_chunk_rows_pre75_pipe_kernel<2, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                   dim3(THREADS), 0, st, q, rows, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                   n_chunks, cap, stride, skip_dead);
    } else if (kv_mode == kKvModeBf16) {
        launch_pdl(attn_chunk_rows_pre75_pipe_kernel<kKvModeBf16, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                   dim3(THREADS), 0, st, q, rows, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                   n_chunks, cap, stride, skip_dead);
    } else {
        launch_pdl(attn_chunk_rows_pre75_pipe_kernel<0, kPre75PipeNc, kPre75PipeDpp, false, false>, grid,
                   dim3(THREADS), 0, st, q, rows, ids, steps, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                   n_chunks, cap, stride, skip_dead);
    }
}
#endif  // STRATA_ATTN_PRE75_BUILT

#if defined(STRATA_HIP_GFX906)
// The compat backend can target other architectures. Check the calling thread's current device,
// caching only its last ordinal so a layer split or another thread cannot reuse the wrong answer.
bool query_swizzle_gfx906_device() {
    static thread_local int cached_device = -1;
    static thread_local bool cached_supported = false;
    int device = -1;
    if (hipGetDevice(&device) != hipSuccess || device < 0) {
        cached_device = -1;
        cached_supported = false;
        (void) hipGetLastError();
        return false;
    }
    if (device != cached_device) {
        cached_device = -1;
        cached_supported = false;
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
        cached_supported = gfx_arch_is(prop.gcnArchName, "gfx906") && prop.warpSize == 64;
        cached_device = device;
    }
    return cached_supported;
}
#endif

// Fork (lab/upsync): STRATA_ATTN_DAILY=1 runs the Daily's (be4cf1c) decode attention on every CUDA card: the chunk
// pass on PR #540's kernel (attn_chunk_kernel_pre75<M, 2, false>, the Daily's attn_chunk_kernel), bit for bit the
// default kernel's partials.  CUDA only; unset or anything but "1" keeps upstream 0.1.42's kernels.
// STRATA_ATTN_PRE75=0 still turns the chunk kernel off (A/B).
// 147-verify: unset, it is on for a compute capability 12.0 card (sm120_series.hpp; RTX PRO 5000, a 4-token verify round
// -2.6%, bitwise); STRATA_ATTN_DAILY=0 (anything but "1") keeps upstream's kernels there too.
[[maybe_unused]] bool daily_attn() {
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_DAILY");
        if (v == nullptr) return -1;
        return v[0] == '1' && v[1] == '\0' ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::sm12x_default(maj, mnr, strata::kGb10AttnDaily) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}

#if defined(STRATA_ATTN_PRE75_BUILT)
// CUDA: the current device is below sm_75 (experimental build) or STRATA_ATTN_DAILY=1 (any card); HIP: it is gfx103x
// (per device: a layer split can mix cards).
// STRATA_ATTN_PRE75=0 turns PR #540's kernel off (A/B); on HIP =1 also runs it on another wave32 card.
bool pre75_attn() {
    static const int env = [] {
        const char* e = std::getenv("STRATA_ATTN_PRE75");
        return e == nullptr ? -1 : e[0] == '0' ? 0 : e[0] == '1' ? 1 : -1;
    }();
    if (env == 0) return false;
#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60)
    return daily_attn();   // the ready-made engine: upstream's attn_chunk_kernel unless STRATA_ATTN_DAILY=1
#else
#if !defined(__HIPCC__)
    if (daily_attn()) return true;
#endif
    static int cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
#if defined(__HIPCC__)
    if (cc[dev] == 0) {   // 2: gfx103x, 1: another card
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        cc[dev] = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 2 : 1;
    }
    return env == 1 || cc[dev] == 2 || (strata::core::r9700_q4_active() && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_ATTN_DPP", true));
#else
    if (cc[dev] == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cc[dev] = 10 * major + minor;
    }
    return cc[dev] < 75;
#endif
#endif  // ready-made CUDA engine
}
// `PRE` picks PR #540's kernel; the environment's choice is STRATA_ATTN_CHUNK.
#if defined(__HIPCC__)
#define STRATA_ATTN_CHUNK_SEL(M, PRE) ((PRE) ? attn_chunk_kernel_pre75<M, 8, true> : attn_chunk_kernel<M>)
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE) ((PRE) ? attn_chunk_kernel_pre75<M> : attn_chunk_kernel<M>)
#endif
#define STRATA_ATTN_CHUNK(M) STRATA_ATTN_CHUNK_SEL(M, pre75_attn())
#else
#define STRATA_ATTN_CHUNK_SEL(M, PRE) attn_chunk_kernel<M>
#define STRATA_ATTN_CHUNK(M) attn_chunk_kernel<M>
#endif

#if defined(STRATA_ATTN_PRE75_BUILT)
bool attn_pf_dev() {   // the current card runs the STRATA_ATTN_PF kernels: a CUDA sm_86 device, the q4_lite build and sm_86 code in the binary
#if defined(__HIPCC__) || !defined(STRATA_Q4_OPT)
    return false;
#else
    static strata::core::PerDeviceFlag<> flag;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return flag.get(dev, [](int d) {
        int ma = 0, mi = 0;
        cudaFuncAttributes fa{};
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess && ma == 8 && mi == 6 &&
                        cudaFuncGetAttributes(&fa, (const void*) attn_chunk_kernel_pre75<1, 8, false, false, 16>) == cudaSuccess &&
                        fa.ptxVersion == 86;   // (a compute_80 PTX JIT reads binaryVersion 86, with the empty body)
        if (!ok) (void) cudaGetLastError();
        return ok;
    });
#endif
}
// STRATA_ATTN_PF=1 (opt-in, the q4_lite build; see launch_chunks_batch)
bool attn_pf_on() {   // per device: a layer split can mix cards
    static const bool env = [] {
        const char* v = std::getenv("STRATA_ATTN_PF");
        return v != nullptr && std::atoi(v) != 0 && strata::core::q4_opt_enabled();
    }();
    return env && attn_pf_dev();
}
// Opt-in (default OFF): unlock batched multi-slot / multi-row pre75 attention when STRATA_ATTN_DAILY=1 / pre75_attn()
// is active. Explicit STRATA_ATTN_PRE75_SLOTS=0/1 wins; otherwise follows STRATA_BATCH_QSA_STREAM_OPT or STRATA_QSA_ATTN_BATCH64=1.
bool pre75_slots_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_ATTN_PRE75_SLOTS");
        if (v != nullptr) return std::atoi(v) != 0;
        const char* b = std::getenv("STRATA_BATCH_QSA_STREAM_OPT");
        if (b != nullptr && std::atoi(b) != 0) return true;
        const char* w = std::getenv("STRATA_QSA_ATTN_BATCH64");
        if (w != nullptr && w[0] != '\0') return w[0] == '1' && w[1] == '\0';
        return strata::core::kqp_parallel_active() || strata::core::kqp_amd_batch();
    }();
    return on;
}
#endif

// S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
bool lane_cell_attn() {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (strata::core::r9700_q4_active() && !strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_ATTN_LANECELL", false))
        return false;
#endif
    static const bool on = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    return on;
}

// 0 fp16, 1 int8, 2 q4_0, 3 int8 K with q4_0 V
int attn_kv_mode(const QsaAttnPools& p) {
    return p.k_q4 != nullptr ? 2 : (p.k_q != nullptr && p.v_q4 != nullptr ? 3 : (p.k_q != nullptr ? 1 : 0));
}

// The chunk kernels' KV_MODE for these pools: attn_kv_mode, except kKvModeFp8 for int8-layout pools holding E4M3 bytes
// (#8089: the int8 kernels have no FP8 code).  --kv fp8 and --kv k8v4 are one process-wide choice, so fp8 bytes never
// sit in k8v4 pools; were they ever to, the K side would be misread, so that stops instead.
int attn_kernel_mode(const QsaAttnPools& p) {
    const int m = attn_kv_mode(p);
    if (m == 0 && p.storage == memory::KvFormat::Bf16) return kKvModeBf16;
#if defined(STRATA_KV_FP8)
    if (qsa_pools_fp8(p)) {
        if (m == 1) return kKvModeFp8;
        if (m == 3) {
            std::fprintf(stderr, "qsa_decode_attn: E4M3 (--kv fp8) bytes in k8v4 pools are not supported\n");
            std::exit(1);
        }
    }
#endif
    return m;
}

// STRATA_ATTN_MERGE_V2: 1 merges with attn_merge_v2_kernel, 0 with attn_merge_kernel.  Unset it follows
// STRATA_ATTN_DAILY (the Daily had it on by default on NVIDIA), so upstream's merger stays the default.
int attn_merge_v2() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_ATTN_MERGE_V2");
        return v != nullptr && *v != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    return env >= 0 ? env : (daily_attn() ? 1 : 0);
}

// the merge of `n_q` queries' partials: v2 = 0 attn_merge_kernel, 1 attn_merge_v2_kernel (bitwise the same output)
void launch_merge(int v2, const float* part_acc, const float* part_m, const float* part_l, int n_chunks,
                  const int32_t* steps, float* attn, long long stride, unsigned n_head, unsigned n_q, cudaStream_t st) {
    if (v2)
        launch_pdl(attn_merge_v2_kernel<kMergeU>, dim3(n_head, n_q), dim3(HD), 0, st, part_acc, part_m, part_l,
                   n_chunks, steps, attn, stride);
    else
        launch_pdl(attn_merge_kernel, dim3(n_head, n_q), dim3(HD), 0, st, part_acc, part_m, part_l, n_chunks, attn,
                   stride);
}

#if !defined(__HIPCC__)
__device__ __forceinline__ void mma16816_f16_dec(float* c, const uint32_t* a, const uint32_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) c; (void) a; (void) b;
    __trap();
#endif
}

// Offset-binary INT8x2 -> exact FP16x2: 1024 + (c + 128) - 1152 (0 rounding error for all c in [-128, 127]).
__device__ __forceinline__ uint32_t i8x2_to_h2_dec(uint32_t x) {
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.0f), __float2half(1152.0f)));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_h2_dec(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h);
}

// Compact FP16 Tensor-Core INT8-KV decode/verify attention chunk kernel (sm_80+, G==8, HD==256, CHUNK==64).
// Uses mma.sync.m16n8k16 with 8 query heads as MMA columns, exact offset-binary INT8->FP16 unpack,
// hi+lo FP16 split on Q and P (packed into one MMA for P*V) for <1e-6 precision and 100% row invariance (T=1..64).
__global__ void __launch_bounds__(128)
attn_chunk_i8_fp16tc_kernel(const float* q_, QsaAttnPools p, const int32_t* ids_, const int32_t* steps_,
                            int n_kv_heads, int page_size, float scale, float* part_acc_, float* part_m_,
                            float* part_l_, int n_chunks, int cap, long long scratch_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (G == 8 && HD == 256 && KV_Q8_GROUP == 64 && CHUNK == 64) {
        pdl_trigger();
        pdl_wait();
        const float* STRATA_PDL_RESTRICT_SM90 q = q_;
        const int32_t* STRATA_PDL_RESTRICT_SM90 ids = ids_;
        const int32_t* STRATA_PDL_RESTRICT_SM90 steps = steps_;
        float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
        float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
        float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;

        const int chunk = (int) blockIdx.x;
        const int kvh = (int) blockIdx.y;
        const int m = (int) blockIdx.z;
        const int t = (int) threadIdx.x;
        const int warp = t >> 5;
        const int lane = t & 31;
        const int gid = lane >> 2;
        const int tig = lane & 3;
        const int n_head = n_kv_heads * G;
        const int slot = kvh * n_chunks + chunk;

        const int n_ids = __ldg(steps + (size_t) m * kStepCount + kStepWidth);
        const int c0 = chunk * CHUNK;
        const int n_here = min(CHUNK, n_ids - c0);
        if (n_here <= 0) {
            if (t < G) {
                part_m[(size_t) m * scratch_stride + slot * G + t] = -FLT_MAX;
                part_l[(size_t) m * scratch_stride + slot * G + t] = 0.0f;
            }
            return;
        }

        __shared__ __align__(16) __half s_qh[G][HD + 8];
        __shared__ __align__(16) __half s_ql[G][HD + 8];
        __shared__ float s_sp[G][CHUNK + 1];
        __shared__ __align__(16) int8_t s_v[16][HD + 16];
        __shared__ float s_vs[16][4];
        __shared__ long long s_row[CHUNK];
        __shared__ float s_qmax[4];

        const float* qm = q + (size_t) m * (size_t) n_head * HD + (size_t) (kvh * G) * HD;
        float qm_val = 0.0f;
        for (int i = t; i < G * HD; i += 128) qm_val = fmaxf(qm_val, fabsf(qm[i]));
        qm_val = warp_max(qm_val);
        if (lane == 0) s_qmax[warp] = qm_val;
        __syncthreads();
        const float qmax = fmaxf(fmaxf(s_qmax[0], s_qmax[1]), fmaxf(s_qmax[2], s_qmax[3]));
        int qe = 0;
        if (qmax > 0.0f) frexpf(qmax, &qe);
        const float qup = qmax > 0.0f ? ldexpf(1.0f, 14 - qe) : 0.0f;
        const float qdown = qmax > 0.0f ? ldexpf(scale, qe - 14) : 0.0f;
        for (int i = t; i < G * HD; i += 128) {
            const int h = i / HD;
            const int d = i % HD;
            const float x = qm[i] * qup;
            const __half hi = __float2half_rn(x);
            s_qh[h][d] = hi;
            s_ql[h][d] = __float2half_rn(x - __half2float(hi));
        }
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int32_t cell = __ldg(ids + (size_t) m * cap + c0 + t);
                const long long page = (long long) __ldg(p.page_table + cell / page_size);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            s_row[t] = r;
        }
        __syncthreads();

        // Score pass: 4 warps x 16 cells = 64 cells; 8 query heads as MMA N=8 columns.
        const int c_base = warp * 16;
        const long long r0 = s_row[c_base + gid];
        const long long r1 = s_row[c_base + gid + 8];
        float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int sg = 0; sg < 4; ++sg) {
            const int d_sg = sg * 64;
            const float sc0 = r0 >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r0 * 4 + sg))) : 0.0f;
            const float sc1 = r1 >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r1 * 4 + sg))) : 0.0f;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int d0 = d_sg + ks * 16;
                uint32_t ka[4];
                ka[0] = r0 >= 0 ? i8x2_to_h2_dec((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p.k_q + r0 * HD + d0 + 2 * tig))) : 0u;
                ka[1] = r1 >= 0 ? i8x2_to_h2_dec((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p.k_q + r1 * HD + d0 + 2 * tig))) : 0u;
                ka[2] = r0 >= 0 ? i8x2_to_h2_dec((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p.k_q + r0 * HD + d0 + 8 + 2 * tig))) : 0u;
                ka[3] = r1 >= 0 ? i8x2_to_h2_dec((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p.k_q + r1 * HD + d0 + 8 + 2 * tig))) : 0u;
                uint32_t bh[2], bl[2];
                bh[0] = *reinterpret_cast<const uint32_t*>(&s_qh[gid][d0 + 2 * tig]);
                bh[1] = *reinterpret_cast<const uint32_t*>(&s_qh[gid][d0 + 8 + 2 * tig]);
                bl[0] = *reinterpret_cast<const uint32_t*>(&s_ql[gid][d0 + 2 * tig]);
                bl[1] = *reinterpret_cast<const uint32_t*>(&s_ql[gid][d0 + 8 + 2 * tig]);
                mma16816_f16_dec(acc, ka, bh);
                mma16816_f16_dec(acc, ka, bl);
            }
            tot[0] = fmaf(acc[0], sc0, tot[0]);
            tot[1] = fmaf(acc[1], sc0, tot[1]);
            tot[2] = fmaf(acc[2], sc1, tot[2]);
            tot[3] = fmaf(acc[3], sc1, tot[3]);
        }
        const int h0 = 2 * tig;
        s_sp[h0][c_base + gid] = (r0 >= 0) ? (tot[0] * qdown) : -FLT_MAX;
        s_sp[h0 + 1][c_base + gid] = (r0 >= 0) ? (tot[1] * qdown) : -FLT_MAX;
        s_sp[h0][c_base + gid + 8] = (r1 >= 0) ? (tot[2] * qdown) : -FLT_MAX;
        s_sp[h0 + 1][c_base + gid + 8] = (r1 >= 0) ? (tot[3] * qdown) : -FLT_MAX;
        __syncthreads();

        // Chunk softmax across all 8 heads (2 heads per warp).
        for (int h = warp; h < G; h += 4) {
            const float a = s_sp[h][lane];
            const float b = s_sp[h][lane + 32];
            const float mx = warp_max(fmaxf(a, b));
            const bool va = (lane < n_here && s_row[lane] >= 0 && a > -FLT_MAX * 0.5f);
            const bool vb = (lane + 32 < n_here && s_row[lane + 32] >= 0 && b > -FLT_MAX * 0.5f);
            const float ea = va ? __expf(a - mx) : 0.0f;
            const float eb = vb ? __expf(b - mx) : 0.0f;
            s_sp[h][lane] = ea;
            s_sp[h][lane + 32] = eb;
            const float l = warp_sum(ea + eb);
            if (lane == 0) {
                part_m[(size_t) m * scratch_stride + slot * G + h] = (l > 0.0f) ? mx : -FLT_MAX;
                part_l[(size_t) m * scratch_stride + slot * G + h] = l;
            }
        }
        __syncthreads();

        // Value pass: each warp owns 64 output dims (one V scale group sg = warp), 8 N-tiles of 8 dims.
        float out_acc[8][2];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) { out_acc[nt][0] = 0.0f; out_acc[nt][1] = 0.0f; }

        for (int cc = 0; cc < n_here; cc += 16) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx = t + j * 128;
                const int ci = idx >> 4;
                const int pc = idx & 15;
                const long long r = (cc + ci < n_here) ? s_row[cc + ci] : -1;
                *reinterpret_cast<uint4*>(&s_v[ci][pc * 16]) =
                    (r >= 0) ? __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc) : make_uint4(0u, 0u, 0u, 0u);
            }
            if (t < 64) {
                const int ci = t >> 2;
                const int sgi = t & 3;
                const long long r = (cc + ci < n_here) ? s_row[cc + ci] : -1;
                s_vs[ci][sgi] = (r >= 0) ? __half2float(__ushort_as_half(__ldg(p.v_scale + r * 4 + sgi))) : 0.0f;
            }
            __syncthreads();

            const int sg = warp;
            const float p0 = s_sp[gid][cc + 2 * tig] * s_vs[2 * tig][sg];
            const float p1 = s_sp[gid][cc + 2 * tig + 1] * s_vs[2 * tig + 1][sg];
            const float p2 = s_sp[gid][cc + 8 + 2 * tig] * s_vs[8 + 2 * tig][sg];
            const float p3 = s_sp[gid][cc + 8 + 2 * tig + 1] * s_vs[8 + 2 * tig + 1][sg];
            float pmx = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
            pmx = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 1));
            pmx = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 2));
            if (__any_sync(0xffffffffu, pmx > 0.0f)) {
                int pe = 0;
                if (pmx > 0.0f) frexpf(pmx, &pe);
                const float pup = pmx > 0.0f ? ldexpf(1.0f, 14 - pe) : 0.0f;
                const float pdown = pmx > 0.0f ? ldexpf(1.0f, pe - 14) : 0.0f;
                const float x0 = p0 * pup, x1 = p1 * pup, x2 = p2 * pup, x3 = p3 * pup;
                const __half h_0 = __float2half_rn(x0), h_1 = __float2half_rn(x1);
                const __half h_2 = __float2half_rn(x2), h_3 = __float2half_rn(x3);
                uint32_t pa[4];
                __half2 hh0 = __halves2half2(h_0, h_1), hh1 = __halves2half2(h_2, h_3);
                pa[0] = *reinterpret_cast<uint32_t*>(&hh0);
                pa[1] = pack_h2_dec(x0 - __half2float(h_0), x1 - __half2float(h_1));
                pa[2] = *reinterpret_cast<uint32_t*>(&hh1);
                pa[3] = pack_h2_dec(x2 - __half2float(h_2), x3 - __half2float(h_3));
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int col = sg * 64 + nt * 8 + gid;
                    const uint32_t v01 = ((uint32_t) (uint8_t) s_v[2 * tig][col]) |
                                         ((uint32_t) (uint8_t) s_v[2 * tig + 1][col] << 8);
                    const uint32_t v23 = ((uint32_t) (uint8_t) s_v[8 + 2 * tig][col]) |
                                         ((uint32_t) (uint8_t) s_v[8 + 2 * tig + 1][col] << 8);
                    const uint32_t bv[2] = {i8x2_to_h2_dec(v01), i8x2_to_h2_dec(v23)};
                    float vc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    mma16816_f16_dec(vc, pa, bv);
                    out_acc[nt][0] = fmaf(vc[0] + vc[2], pdown, out_acc[nt][0]);
                    out_acc[nt][1] = fmaf(vc[1] + vc[3], pdown, out_acc[nt][1]);
                }
            }
            __syncthreads();
        }

        float* dst = part_acc + (size_t) m * scratch_stride + ((size_t) slot * G + gid) * HD + warp * 64;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            dst[nt * 8 + 2 * tig] = out_acc[nt][0];
            dst[nt * 8 + 2 * tig + 1] = out_acc[nt][1];
        }
    }
#else
    (void) q_; (void) p; (void) ids_; (void) steps_; (void) n_kv_heads; (void) page_size; (void) scale;
    (void) part_acc_; (void) part_m_; (void) part_l_; (void) n_chunks; (void) cap; (void) scratch_stride;
    __trap();
#endif
}

bool attn_dec_fp16tc_on() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_QSA_DEC_FP16TC");
        return (v != nullptr && v[0] != '\0') ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env == 0) return false;
    if (env < 0 && strata::qwen_defaults_026()) return false;
    static int dev_ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (dev_ok[dev] == 0) {
        cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
        int maj = 0;
        cudaFuncAttributes fa{};
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        strata::cc_major_of(maj) >= 8 &&
                        cudaFuncGetAttributes(&fa, attn_chunk_i8_fp16tc_kernel) == cudaSuccess &&
                        fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        if (swapped) cudaThreadExchangeStreamCaptureMode(&prev);
        dev_ok[dev] = ok ? 1 : -1;
    }
    return dev_ok[dev] > 0;
}
#endif

// qsa_decode_attn_batch's chunk pass: `n_q` queries' partials into `scratch` (one stride each).  `kernel` < 0 is the
// environment's choice (lane cell, gfx906 swizzle, STRATA_ATTN_DAILY / PR #540); 0 is attn_chunk_kernel and 1 PR #540's
// kernel where it is built (the parity harness: never the environment).
void launch_chunks_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, cudaStream_t st, int kernel) {
    // kKvModeFp8 for fp8 pools: the gfx906 swizzle and the Turing q8_v3 kernel below are INT8 only (each is
    // attn_chunk_kernel<1> bit for bit), so fp8 pools take the generic chunk kernel there, with the same output
    const int kv_mode = attn_kernel_mode(pools);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    // per query: [acc: n_chunks*n_head*HD][m: n_chunks*n_head][l: n_chunks*n_head], all offsets from one stride
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
#if defined(STRATA_ATTN_PRE75_BUILT)
    const bool pre = kernel < 0 ? pre75_attn() : kernel == 1;
#endif
    // S25: STRATA_ATTN_LANECELL=1 - the score phase one cell per thread (bit-identical scores, no shuffle reductions)
    // (not for fp8 pools: attn_chunk_kernel<kKvModeFp8, true> spills on gfx1100 - 256 VGPRs, 2.7 KB scratch per lane - where
    // the warp-scored kernel takes 39 VGPRs; the lane-cell scores are the warp kernel's bit for bit, so the output is the same)
    const bool lane_cell = kernel < 0 && lane_cell_attn() && kv_mode != kKvModeFp8 && kv_mode != kKvModeBf16;
#if defined(STRATA_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    const bool use_query_swizzle = kernel < 0 && query_swizzle && !lane_cell && kv_mode == 1 &&
                                   query_swizzle_gfx906_device();
    static const bool query_swizzle_trace = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE_TRACE") != nullptr;
    static thread_local bool query_swizzle_said = false;
    if (query_swizzle_trace && !query_swizzle_said) {
        query_swizzle_said = true;
        std::fprintf(stderr, "strata attn-query-swizzle: active=%d nq=%lld cap=%lld kv_mode=%d lane_cell=%d\n",
                     use_query_swizzle, (long long) n_q, (long long) cap, kv_mode, lane_cell);
    }
#endif
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    // Wave32 HIP: opt-in only, STRATA_ATTN_V3=1 (here it also overrides STRATA_ATTN_LANECELL=1, e.g. from
    // STRATA_GFX11_DEFAULTS).  Unset: upstream's HIP path below.  (the parity harness names its kernel: never the environment)
    if (kernel < 0 && kv_mode == 1 && attn_v3_env() == 1)
        launch_pdl(attn_chunk_q8_v3_kernel, grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
#endif
#define STRATA_ATTN_LC(M) launch_pdl(attn_chunk_kernel<M, true>, grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
    if (lane_cell) {
        if (kv_mode == 3) STRATA_ATTN_LC(3);
        else if (kv_mode == 2) STRATA_ATTN_LC(2);
        else if (kv_mode == 1) STRATA_ATTN_LC(1);
        else STRATA_ATTN_LC(0);
    } else
#undef STRATA_ATTN_LC
#if defined(STRATA_HIP_GFX906)
    // Opt-in INT8 batched attention: prefill, verification and MTP (including n_q=1).
    // Other pool formats and lane-cell scoring keep their paths; qsa_decode_attn_step is unchanged.
    // A k8v4 model's MTP drafter uses INT8 pools and can therefore take this path.
    if (use_query_swizzle) {
        // use_query_swizzle already requires INT8, warp scoring, and the calling
        // thread's current device to be exactly gfx906 with a 64-lane wavefront.
        static const bool reduce12 = [] {
            const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        if (reduce12) {
            launch_pdl(attn_chunk_kernel<1, false, true, true>, grid, dim3(THREADS), 0, st, q, pools, ids, steps,
                       (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            static const bool trace = [] {
                const char* v = std::getenv("STRATA_GFX906_ATTN_REDUCE12_TRACE");
                return v && v[0] == '1' && v[1] == '\0';
            }();
            static thread_local bool said = false;
            if (trace && !said) {
                said = true;
                std::fprintf(stderr, "strata attn-reduce12: selected=1 query_swizzle=1 kv_mode=1 nq=%lld cap=%lld\n",
                             (long long) n_q, (long long) cap);
            }
        } else {
            launch_pdl(attn_chunk_kernel<1, false, true>, grid, dim3(THREADS), 0, st, q, pools, ids, steps,
                       (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        }
    } else
#endif
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (kernel < 0 && !lane_cell && kv_mode != kKvModeFp8 && kv_mode != kKvModeBf16 && strata::core::r9700_q4_attn_wmma()) {
        if (kv_mode == 3)
            launch_pdl(attn_chunk_wmma_r97_kernel<3>, grid, dim3(128), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                       (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else if (kv_mode == 2)
            launch_pdl(attn_chunk_wmma_r97_kernel<2>, grid, dim3(128), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                       (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else if (kv_mode == 1)
            launch_pdl(attn_chunk_wmma_r97_kernel<1>, grid, dim3(128), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                       (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else
            launch_pdl(attn_chunk_wmma_r97_kernel<0>, grid, dim3(128), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                       (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else
#endif
#if !defined(__HIPCC__)
    if (kernel < 0 && kv_mode == 1 && G == 8 && HD == 256 && KV_Q8_GROUP == 64 && attn_dec_fp16tc_on()) {
        launch_pdl(attn_chunk_i8_fp16tc_kernel, grid, dim3(128), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else if (kernel < 0 && kv_mode == 1 && attn_v3_on())   // (the parity harness names its kernel: never the environment)
        launch_pdl(attn_chunk_q8_v3_kernel, grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
#endif
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && defined(STRATA_ATTN_PRE75_BUILT)
#if defined(STRATA_Q4_LITE)
    if (kernel < 0 && pre && n_q >= 2 && kv_mode == 2 && G == 8 && HD == 256 &&
        ([] {
            static const bool on = [] {
                const char* e = std::getenv("STRATA_ATTN_PRE75_F16");
                if (e != nullptr && e[0] != '\0') return e[0] != '0';
                return !strata::qwen_defaults_026();
            }();
            return on;
        }())) {
        static bool logged_dec_f16 = false;
        if (!logged_dec_f16) {
            logged_dec_f16 = true;
            std::fprintf(stderr, "strata: qsa_attn: packed-FP16 Q4_0 decode attention active "
                                 "(STRATA_ATTN_PRE75_F16=0 turns it off)\n");
        }
        const dim3 grid_sw((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) n_chunks);
        launch_pdl(attn_chunk_kernel_pre75_q4_f16<true>, grid_sw, dim3(THREADS), 0, st, q, pools, ids, steps,
                   (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else
#endif
    if (kernel < 0 && pre && n_q >= 2 && kv_mode != kKvModeFp8 && kv_mode != kKvModeBf16 && strata::core::r9700_q4_active()) {
        const dim3 grid_sw((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) n_chunks);
        if (kv_mode == 3)
            launch_pdl(attn_chunk_kernel_pre75<3, 8, true, true>, grid_sw, dim3(THREADS), 0, st, q, pools, ids, steps,
                       (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else if (kv_mode == 2)
            launch_pdl(attn_chunk_kernel_pre75<2, 8, true, true>, grid_sw, dim3(THREADS), 0, st, q, pools, ids, steps,
                       (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else if (kv_mode == 1)
            launch_pdl(attn_chunk_kernel_pre75<1, 8, true, true>, grid_sw, dim3(THREADS), 0, st, q, pools, ids, steps,
                       (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else
            launch_pdl(attn_chunk_kernel_pre75<0, 8, true, true>, grid_sw, dim3(THREADS), 0, st, q, pools, ids, steps,
                       (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else
#endif
#if defined(STRATA_ATTN_PRE75_BUILT) && !defined(__HIPCC__)
    // STRATA_ATTN_PF (INT8 pools on pre75 kernel): more K cells per score step (NC=8) and V loads in flight (VC=16)
    if (kv_mode == 1 && ((kernel < 0 && pre && attn_pf_on()) || kernel == 2)) {
        attn_chunk_kernel_pre75<1, 8, false, false, 16><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
            (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    } else
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (kernel < 0 && pre && attn_pre75_pipe_mode() != 0) {
        const int pm = attn_pre75_pipe_mode();
        launch_pre75_pipe_batch(kv_mode, qsa_pools_fp8(pools), attn_pre75_pipe_use_lookahead(pm),
                                attn_pre75_pipe_skip_dead_writes(pm, attn_merge_v2() != 0) ? 1 : 0, grid, st, q, pools,
                                ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                                n_chunks, (int) cap, stride);
    } else
#endif
    if (kv_mode == 3)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(3, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (kv_mode == 2)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(2, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else if (kv_mode == 1)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(1, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
#if defined(STRATA_KV_FP8)
    else if (kv_mode == kKvModeFp8)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(kKvModeFp8, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps,
                   (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
#endif
    else if (kv_mode == kKvModeBf16)
        launch_pdl(STRATA_ATTN_CHUNK_SEL(kKvModeBf16, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps,
                   (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
    else
        launch_pdl(STRATA_ATTN_CHUNK_SEL(0, pre), grid, dim3(THREADS), 0, st, q, pools, ids, steps, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
}

// qsa_decode_attn_batch's merge pass over the partials launch_chunks_batch wrote; `v2` names the merge kernel
void launch_merge_batch(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch, float* attn,
                        int64_t n_q, int v2, cudaStream_t st) {
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    const float* part_acc = scratch;
    const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    const float* part_l = part_m + (size_t) n_chunks * s.n_head;
    launch_merge(v2, part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head, (unsigned) n_q, st);
}

