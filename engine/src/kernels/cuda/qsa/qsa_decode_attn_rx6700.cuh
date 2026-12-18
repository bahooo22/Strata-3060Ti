// qsa: qsa_decode_attn - the __HIPCC__ && !gfx906 guard block with its own anonymous namespace: attn_prompt_rx6700_exact_kernel and attn_prompt_rx6700_fast_kernel.

#pragma once

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
namespace {

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_prompt_rx6700_exact_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ attn, int cap) {
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    q += (size_t) qi * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) qi * (size_t) cap;
    step += (size_t) qi * kStepCount;
    attn += (size_t) qi * (size_t) (n_kv_heads * G) * HD;

    const int raw_ids = __ldg(step + kStepWidth);
    const int n_chunks = (cap + CHUNK - 1) / CHUNK;
    const int n_act = raw_ids > 0 ? min(n_chunks, (raw_ids + CHUNK - 1) / CHUNK) : 0;
    const int n_ids = min(raw_ids, n_act * CHUNK);
    if (n_act <= 0) {
#pragma unroll
        for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = 0.0f;
        return;
    }

    constexpr int kCacheChunks = (G <= 8) ? 8 : 1;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ float sp_buf[kCacheChunks][G][CHUNK];
    __shared__ long long srow_buf[kCacheChunks][CHUNK];
    __shared__ float sm_buf[kCacheChunks][G];
    __shared__ float sM[G];
    __shared__ float sm_c[G];
    __shared__ float sl_c[G];

    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < G) sM[t] = -FLT_MAX;
    __syncthreads();

    constexpr int NC = 8;
    const int hd = head_of_lane(lane);
    const bool cached_scores = (n_act <= kCacheChunks);

    auto load_chunk_rows_and_scores = [&](int slot, int c0, int n_here) {
        long long* srow = srow_buf[slot];
        float (*sp)[CHUNK] = sp_buf[slot];
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();
        for (int i = 0; i < CHUNK / WARPS; i += NC) {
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
                for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
                float pp[NC][16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                    for (int j = 0; j < NC; ++j)
                        pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                   kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
#pragma unroll
                    for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                    const float sj = reduce12<true>(pp[j], lane);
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
                    load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                    float part[16];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                        part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                  k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float s = reduce12<true>(part, lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
                }
            }
        }
        __syncthreads();
    };

    if (cached_scores) {
        for (int ci = 0; ci < n_act; ++ci) {
            const int c0 = ci * CHUNK;
            const int n_here = min(CHUNK, n_ids - c0);
            load_chunk_rows_and_scores(ci, c0, n_here);
            for (int h = warp; h < G; h += WARPS) {
                const float a = sp_buf[ci][h][lane], b = sp_buf[ci][h][lane + 32];
                const float m = warp_max_x<true>(fmaxf(a, b));
                if (lane == 0) {
                    sm_buf[ci][h] = m;
                    sM[h] = fmaxf(sM[h], m);
                }
            }
            __syncthreads();
        }
    } else {
        for (int c0 = 0; c0 < n_ids; c0 += CHUNK) {
            const int n_here = min(CHUNK, n_ids - c0);
            load_chunk_rows_and_scores(0, c0, n_here);
            for (int h = warp; h < G; h += WARPS) {
                const float a = sp_buf[0][h][lane], b = sp_buf[0][h][lane + 32];
                const float m = warp_max_x<true>(fmaxf(a, b));
                if (lane == 0) sM[h] = fmaxf(sM[h], m);
            }
            __syncthreads();
        }
    }

    float L[G], out_acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) { L[h] = 0.0f; out_acc[h] = 0.0f; }

    for (int ci = 0; ci < n_act; ++ci) {
        const int c0 = ci * CHUNK;
        const int n_here = min(CHUNK, n_ids - c0);
        const int slot = cached_scores ? ci : 0;
        if (!cached_scores) load_chunk_rows_and_scores(0, c0, n_here);
        const long long* srow = srow_buf[slot];
        const float (*sp)[CHUNK] = sp_buf[slot];
        for (int h = warp; h < G; h += WARPS) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = cached_scores ? sm_buf[ci][h] : warp_max_x<true>(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            spt[lane][h] = ea;
            spt[lane + 32][h] = eb;
            const float l = warp_sum_x<true>(ea + eb);
            if (lane == 0) {
                sm_c[h] = m;
                sl_c[h] = l;
            }
        }
        __syncthreads();

        float chunk_acc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) chunk_acc[h] = 0.0f;
        int c = 0;
        for (; c + 4 <= n_here; c += 4) {
            const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
            const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
            fold_cell<G>(chunk_acc, spt[c], v0);
            fold_cell<G>(chunk_acc, spt[c + 1], v1);
            fold_cell<G>(chunk_acc, spt[c + 2], v2);
            fold_cell<G>(chunk_acc, spt[c + 3], v3);
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold_cell<G>(chunk_acc, spt[c], load_v1<KV_MODE>(p, srow[c], t));
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float mc = sm_c[h];
            if (mc != -FLT_MAX) {
                const float w = __expf(mc - sM[h]);
                L[h] = fmaf(sl_c[h], w, L[h]);
                out_acc[h] = fmaf(chunk_acc[h], w, out_acc[h]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = L[h] > 0.0f ? (out_acc[h] / L[h]) : 0.0f;
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_prompt_rx6700_fast_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale, float* __restrict__ attn, int cap) {
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    q += (size_t) qi * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) qi * (size_t) cap;
    step += (size_t) qi * kStepCount;
    attn += (size_t) qi * (size_t) (n_kv_heads * G) * HD;

    const int raw_ids = __ldg(step + kStepWidth);
    const int n_chunks = (cap + CHUNK - 1) / CHUNK;
    const int n_act = raw_ids > 0 ? min(n_chunks, (raw_ids + CHUNK - 1) / CHUNK) : 0;
    const int n_ids = min(raw_ids, n_act * CHUNK);
    if (n_act <= 0) {
#pragma unroll
        for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = 0.0f;
        return;
    }

    __shared__ __align__(16) float sq[G][HD];
    __shared__ int2 sq_i8[G][32];
    __shared__ float sq_sc[G][4];
    __shared__ float sp[G][CHUNK];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ long long srow[CHUNK];
    __shared__ float sm_c[G];
    __shared__ float sl_c[G];

    if constexpr (KV_MODE == 1) {
        auto pack4 = [](float a, float b, float c, float d, float inv) -> int {
            const uint32_t b0 = (uint8_t) (int8_t) __float2int_rn(a * inv);
            const uint32_t b1 = (uint8_t) (int8_t) __float2int_rn(b * inv);
            const uint32_t b2 = (uint8_t) (int8_t) __float2int_rn(c * inv);
            const uint32_t b3 = (uint8_t) (int8_t) __float2int_rn(d * inv);
            return (int) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        };
        for (int h = warp; h < G; h += WARPS) {
            const float* qh = q + (size_t) (kvh * G + h) * HD + lane * 8;
            const float4 qa = *reinterpret_cast<const float4*>(qh);
            const float4 qb = *reinterpret_cast<const float4*>(qh + 4);
            float mx = fmaxf(fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w))),
                             fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))));
            mx = fmaxf(mx, shfl_x<true, 4>(mx));
            mx = fmaxf(mx, shfl_x<true, 2>(mx));
            mx = fmaxf(mx, shfl_x<true, 1>(mx));
            const float qsc = mx > 0.0f ? (mx / 127.0f) : 0.0f;
            const float inv = mx > 0.0f ? (127.0f / mx) : 0.0f;
            sq_i8[h][lane] = make_int2(pack4(qa.x, qa.y, qa.z, qa.w, inv), pack4(qb.x, qb.y, qb.z, qb.w, inv));
            if ((lane & 7) == 0) sq_sc[h][lane >> 3] = qsc;
        }
    } else {
        for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    }
    __syncthreads();

    float M[G], L[G], out_acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) { M[h] = -FLT_MAX; L[h] = 0.0f; out_acc[h] = 0.0f; }

    constexpr int NC = 8;
    const int hd = head_of_lane(lane);

    for (int c0 = 0; c0 < n_ids; c0 += CHUNK) {
        const int n_here = min(CHUNK, n_ids - c0);
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();

        for (int i = 0; i < CHUNK / WARPS; i += NC) {
            int cc[NC];
            bool all_ok = true;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                cc[j] = warp + WARPS * (i + j);
                all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
            }
            if (all_ok) {
                float pp[NC][16];
                if constexpr (KV_MODE == 1) {
                    int2 kq[NC];
                    float ksc[NC];
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const long long row = srow[cc[j]];
                        kq[j] = *reinterpret_cast<const int2*>(p.k_q + row * HD + lane * 8);
                        ksc[j] = __half2float(__ushort_as_half(p.k_scale[row * (HD / KV_Q8_GROUP) + (lane >> 3)]));
                    }
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const int2 qq = sq_i8[h][lane];
                        const float qsc = sq_sc[h][lane >> 3];
#pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            int idot = STRATA_DP4A(kq[j].x, qq.x, 0);
                            idot = STRATA_DP4A(kq[j].y, qq.y, idot);
                            pp[j][h] = (float) idot * (ksc[j] * qsc);
                        }
                    }
                } else {
                    float kk[NC][8];
#pragma unroll
                    for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                        for (int j = 0; j < NC; ++j)
                            pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                                       kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
                    }
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
#pragma unroll
                    for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                    const float sj = reduce12<true>(pp[j], lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
                }
            } else {
                for (int k = 0; k < NC; ++k) {
                    const int c = cc[k];
                    if (c >= n_here || srow[c] < 0) {
                        if (lane < G) sp[lane][c] = -FLT_MAX;
                        continue;
                    }
                    float part[16];
                    if constexpr (KV_MODE == 1) {
                        const long long row = srow[c];
                        const int2 kq = *reinterpret_cast<const int2*>(p.k_q + row * HD + lane * 8);
                        const float ksc = __half2float(__ushort_as_half(p.k_scale[row * (HD / KV_Q8_GROUP) + (lane >> 3)]));
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const int2 qq = sq_i8[h][lane];
                            int idot = STRATA_DP4A(kq.x, qq.x, 0);
                            idot = STRATA_DP4A(kq.y, qq.y, idot);
                            part[h] = (float) idot * (ksc * sq_sc[h][lane >> 3]);
                        }
                    } else {
                        float k8[8];
                        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                            part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                        }
                    }
#pragma unroll
                    for (int h = G; h < 16; ++h) part[h] = 0.0f;
                    const float s = reduce12<true>(part, lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
                }
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += WARPS) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = warp_max_x<true>(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            spt[lane][h] = ea;
            spt[lane + 32][h] = eb;
            const float l = warp_sum_x<true>(ea + eb);
            if (lane == 0) { sm_c[h] = m; sl_c[h] = l; }
        }
        __syncthreads();

        float chunk_acc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) chunk_acc[h] = 0.0f;
        int c = 0;
        for (; c + 4 <= n_here; c += 4) {
            const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) < 0) break;
            const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
            const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
            fold_cell<G>(chunk_acc, spt[c], v0);
            fold_cell<G>(chunk_acc, spt[c + 1], v1);
            fold_cell<G>(chunk_acc, spt[c + 2], v2);
            fold_cell<G>(chunk_acc, spt[c + 3], v3);
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold_cell<G>(chunk_acc, spt[c], load_v1<KV_MODE>(p, srow[c], t));
        }

#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float mc = sm_c[h];
            if (mc != -FLT_MAX) {
                const float Mold = M[h];
                const float Mnew = fmaxf(Mold, mc);
                const float alpha = (Mold == -FLT_MAX) ? 0.0f : __expf(Mold - Mnew);
                const float beta = __expf(mc - Mnew);
                M[h] = Mnew;
                L[h] = fmaf(sl_c[h], beta, L[h] * alpha);
                out_acc[h] = fmaf(chunk_acc[h], beta, out_acc[h] * alpha);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int h = 0; h < G; ++h) attn[(size_t) (kvh * G + h) * HD + t] = L[h] > 0.0f ? (out_acc[h] / L[h]) : 0.0f;
}

}  // namespace
#endif
