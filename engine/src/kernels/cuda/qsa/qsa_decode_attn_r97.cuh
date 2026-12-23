// qsa: qsa_decode_attn - the R9700 guard block (__HIPCC__ && !STRATA_HIP_GFX906): attn_chunk_slots64_r97_kernel, attn_flash_wmma_slots64_r97_kernel (its gfx1200 inner guard) and attn_merge_splits_slots64_r97_kernel.

#pragma once

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// R9700 (gfx1201, wave32): 0-ULP bit-exact coalesced warp-scoring + reduce12_gfx906 (16 shuffles instead of 60,
// ~42 VGPRs = 6 waves/SIMD vs 110 VGPRs / 2 waves/SIMD and 32-way uncoalesced KV loads of LANE_CELL=true).
template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots64_r97_kernel(const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps,
        const int32_t* __restrict__ ids, const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
        float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long stride) {
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[blockIdx.z], ps.storage);
    attn_chunk_body<KV_MODE, false, false, true>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                 part_acc, part_m, part_l, n_chunks, cap, stride);
}

// Multi-slot R9700 (gfx1201) 5-sync 32-cell parallel WMMA Flash-Split QSA Decode Attention (up to 64 slots).
// Direct raw-INT8 WMMA Q@K^T (supports KV_Q8_GROUP==32 and 64!) + FP16 WMMA P@V, 29.1 KB LDS, PRIV=0!
template <int KV_MODE>
__global__ void __launch_bounds__(THREADS, 2) attn_flash_wmma_slots64_r97_kernel(
    const float* __restrict__ q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps,
    const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
    int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_splits, int cap, long long scratch_stride) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
    using f32x8_t = float    __attribute__((ext_vector_type(8)));
    using i8x8_t  = int      __attribute__((ext_vector_type(2)));
    using i32x8_t = int      __attribute__((ext_vector_type(8)));

    const int qi_b = (int) blockIdx.x;
    const int kvh  = (int) blockIdx.y;
    const int sp_i = (int) blockIdx.z;
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[qi_b], ps.storage);

    q        += (size_t) qi_b * (size_t) (n_kv_heads * G) * HD;
    ids      += (size_t) qi_b * (size_t) cap;
    step     += (size_t) qi_b * kStepCount;
    part_acc += (size_t) qi_b * (size_t) scratch_stride;
    part_m   += (size_t) qi_b * (size_t) scratch_stride;
    part_l   += (size_t) qi_b * (size_t) scratch_stride;

    const int t = (int) threadIdx.x, wave = t >> 5, lane = t & 31, l16 = lane & 15, hi = lane >> 4;
    const int n_ids = __ldg(step + kStepWidth);
    const int slot  = kvh * n_splits + sp_i;

    constexpr int TILE = 32;
    const int n_tiles_tot = (n_ids + TILE - 1) / TILE;
    const int tiles_per   = (n_tiles_tot + n_splits - 1) / n_splits;
    const int tile0       = sp_i * tiles_per;
    const int tile1       = min(n_tiles_tot, tile0 + tiles_per);

    if (tile0 >= tile1) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }

    __shared__ union {
        __align__(16) _Float16 f16[16][HD + 8];
        struct { __align__(8) int8_t q[16][HD + 8]; float d[16][8]; } i8;
    } sq;
    __shared__ union {
        __align__(16) _Float16 s_k[TILE][HD + 8];
        struct { __align__(8) int8_t k[TILE][HD + 8]; float d[TILE][8]; } ki8;
        __align__(4) _Float16 s_vt[HD][TILE + 2];
        float s_part[2][4][G][16];
    } u;
    __shared__ float s_sp[G][TILE];
    __shared__ __align__(16) _Float16 s_p[16][TILE + 8];
    __shared__ long long srow[TILE];
    __shared__ float sm_run[G], sl_run[G], s_alpha[G];

#if defined(STRATA_KV_FP8)
    const bool use_i8_qk = (KV_MODE == 1) && (KV_Q8_GROUP == 32 || KV_Q8_GROUP == 64) && !qsa_pools_fp8(p);
#else
    const bool use_i8_qk = (KV_MODE == 1) && (KV_Q8_GROUP == 32 || KV_Q8_GROUP == 64);
#endif
    const float* qkvh = q + (size_t) (kvh * G) * HD;
    if (use_i8_qk) {
        for (int blk = wave; blk < G * 8; blk += 8) {
            const int hr = blk >> 3, g = blk & 7;
            const float v = qkvh[(size_t) hr * HD + g * 32 + lane];
            float amax = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const int qi = (sc > 0.0f) ? __float2int_rn(v / sc) : 0;
            sq.i8.q[hr][g * 32 + lane] = (int8_t) max(-127, min(127, qi));
            if (lane == 0) sq.i8.d[hr][g] = sc;
        }
        for (int i = t; i < (16 - G) * (HD / 8); i += 256)
            *reinterpret_cast<uint2*>(&sq.i8.q[G + i / (HD / 8)][(i % (HD / 8)) * 8]) = make_uint2(0u, 0u);
        for (int i = t; i < (16 - G) * 8; i += 256) sq.i8.d[G + (i >> 3)][i & 7] = 0.0f;
    } else {
        for (int i = t; i < G * (HD / 4); i += 256) {
            const int hr = i / (HD / 4), d4 = (i % (HD / 4)) * 4;
            const float4 qv = *reinterpret_cast<const float4*>(qkvh + (size_t) hr * HD + d4);
            sq.f16[hr][d4+0]=(_Float16)qv.x; sq.f16[hr][d4+1]=(_Float16)qv.y;
            sq.f16[hr][d4+2]=(_Float16)qv.z; sq.f16[hr][d4+3]=(_Float16)qv.w;
        }
        for (int i = t; i < (16 - G) * (HD / 8); i += 256)
            *reinterpret_cast<uint4*>(&sq.f16[G + i / (HD / 8)][(i % (HD / 8)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    for (int i = t; i < (16 - G) * (TILE / 8); i += 256)
        *reinterpret_cast<uint4*>(&s_p[G + i / (TILE / 8)][(i % (TILE / 8)) * 8]) = make_uint4(0u, 0u, 0u, 0u);
    if (t < G) { sm_run[t] = -FLT_MAX; sl_run[t] = 0.0f; }
    __syncthreads();

    f32x8_t o_acc[2];
    o_acc[0] = f32x8_t{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    o_acc[1] = f32x8_t{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    const int d8 = lane * 8, qk_h16 = wave >> 2, qk_dw = wave & 3;

#pragma unroll 1
    for (int tile = tile0; tile < tile1; ++tile) {
        const int c0 = tile * TILE, n_here = min(TILE, n_ids - c0);
        if (t < TILE) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();

        f32x8_t acc = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        const int k_row = qk_h16 * 16 + l16;
        if (use_i8_qk) {
#pragma unroll
            for (int p4 = 0; p4 < 4; ++p4) {
                const int c = p4 * 8 + wave;
                const long long r = (c < n_here) ? srow[c] : -1LL;
                if (r >= 0) {
                    *reinterpret_cast<uint2*>(&u.ki8.k[c][d8]) = *reinterpret_cast<const uint2*>(p.k_q + r * HD + d8);
                    if (lane < 8) u.ki8.d[c][lane] = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + (lane * 32) / KV_Q8_GROUP]));
                } else {
                    *reinterpret_cast<uint2*>(&u.ki8.k[c][d8]) = make_uint2(0u, 0u);
                    if (lane < 8) u.ki8.d[c][lane] = 0.0f;
                }
            }
            __syncthreads();
#pragma unroll
            for (int g2 = 0; g2 < 2; ++g2) {
                const int g = qk_dw * 2 + g2, d0 = g * 32;
                const int2 qa0 = *reinterpret_cast<const int2*>(&sq.i8.q[l16][d0 + hi * 8]);
                const int2 qa1 = *reinterpret_cast<const int2*>(&sq.i8.q[l16][d0 + 16 + hi * 8]);
                const int2 kb0 = *reinterpret_cast<const int2*>(&u.ki8.k[k_row][d0 + hi * 8]);
                const int2 kb1 = *reinterpret_cast<const int2*>(&u.ki8.k[k_row][d0 + 16 + hi * 8]);
                i32x8_t dot = {0,0,0,0,0,0,0,0};
                dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, i8x8_t{qa0.x, qa0.y}, true, i8x8_t{kb0.x, kb0.y}, dot, false);
                dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, i8x8_t{qa1.x, qa1.y}, true, i8x8_t{kb1.x, kb1.y}, dot, false);
                const float kd = u.ki8.d[k_row][g];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int h = hi * 8 + i;
                    if (h < G) acc[i] = fmaf(sq.i8.d[h][g] * kd, (float) dot[i], acc[i]);
                }
            }
        } else {
#pragma unroll
            for (int p4 = 0; p4 < 4; ++p4) {
                const int c = p4 * 8 + wave;
                const long long r = (c < n_here) ? srow[c] : -1LL;
                if (r >= 0) {
                    float k8[8]; load8<KV_MODE>(p, false, r, d8, k8);
                    _Float16 kh[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) kh[j] = (_Float16) k8[j];
                    *reinterpret_cast<uint4*>(&u.s_k[c][d8]) = *reinterpret_cast<const uint4*>(kh);
                } else {
                    *reinterpret_cast<uint4*>(&u.s_k[c][d8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int d0 = qk_dw * 64 + dt * 16;
                const uint4 qa_u = *reinterpret_cast<const uint4*>(&sq.f16[l16][d0 + hi * 8]);
                const uint4 kb_u = *reinterpret_cast<const uint4*>(&u.s_k[k_row][d0 + hi * 8]);
                const uint32_t qa_w[4] = {qa_u.x, qa_u.y, qa_u.z, qa_u.w};
                const uint32_t kb_w[4] = {kb_u.x, kb_u.y, kb_u.z, kb_u.w};
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    __builtin_bit_cast(f16x8_t, qa_w), __builtin_bit_cast(f16x8_t, kb_w), acc);
            }
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = hi * 8 + i;
            if (h < G) u.s_part[qk_h16][qk_dw][h][l16] = acc[i];
        }
        __syncthreads();

        for (int idx = t; idx < G * TILE; idx += 256) {
            const int h = idx >> 5, c = idx & 31, h16 = c >> 4, lc = c & 15;
            const bool ok = (c < n_here && srow[c] >= 0);
            const float sum = (u.s_part[h16][0][h][lc] + u.s_part[h16][1][h][lc]) +
                              (u.s_part[h16][2][h][lc] + u.s_part[h16][3][h][lc]);
            s_sp[h][c] = ok ? (sum * scale) : -FLT_MAX;
        }
        __syncthreads();

        for (int h = wave; h < G; h += 8) {
            const float a = s_sp[h][lane];
            const float m_tile = warp_max(a), m_old = sm_run[h], m_new = fmaxf(m_old, m_tile);
            const float alpha = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m_new) : 0.0f;
            s_p[h][lane] = (_Float16) ea;
            const float l_tile = warp_sum(ea);
            if (lane == 0) { s_alpha[h] = alpha; sm_run[h] = m_new; sl_run[h] = sl_run[h] * alpha + l_tile; }
        }
#pragma unroll
        for (int p4 = 0; p4 < 4; ++p4) {
            const int c = p4 * 8 + wave;
            const long long r = (c < n_here) ? srow[c] : -1LL;
            if (r >= 0) {
                float v8[8]; load8<KV_MODE>(p, true, r, d8, v8);
#pragma unroll
                for (int j = 0; j < 8; ++j) u.s_vt[d8 + j][c] = (_Float16) v8[j];
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) u.s_vt[d8 + j][c] = (_Float16) 0;
            }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = hi * 8 + i;
            if (h < G) { const float al = s_alpha[h]; o_acc[0][i] *= al; o_acc[1][i] *= al; }
        }
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            const int cb = h16 * 16;
            const uint4 pa_u = *reinterpret_cast<const uint4*>(&s_p[l16][cb + hi * 8]);
            const uint32_t pa_w[4] = {pa_u.x, pa_u.y, pa_u.z, pa_u.w};
            const f16x8_t ap = __builtin_bit_cast(f16x8_t, pa_w);
#pragma unroll
            for (int dt = 0; dt < 2; ++dt) {
                const int d_col = wave * 32 + dt * 16 + l16;
                const uint32_t* vp = reinterpret_cast<const uint32_t*>(&u.s_vt[d_col][cb + hi * 8]);
                const uint32_t vb_w[4] = {vp[0], vp[1], vp[2], vp[3]};
                o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ap, __builtin_bit_cast(f16x8_t, vb_w), o_acc[dt]);
            }
        }
    }

    if (t < G) { part_m[slot * G + t] = sm_run[t]; part_l[slot * G + t] = sl_run[t]; }
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        const int d_col = wave * 32 + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = hi * 8 + i;
            if (h < G) part_acc[((size_t) slot * G + h) * HD + d_col] = o_acc[dt][i];
        }
    }
#else
    (void) q; (void) ps; (void) ids; (void) step; (void) n_kv_heads; (void) page_size; (void) scale;
    (void) part_acc; (void) part_m; (void) part_l; (void) n_splits; (void) cap; (void) scratch_stride;
#endif
}

__global__ void __launch_bounds__(HD) attn_merge_splits_slots64_r97_kernel(
    const float* __restrict__ part_acc, const float* __restrict__ part_m, const float* __restrict__ part_l,
    int n_splits, float* __restrict__ attn, long long scratch_stride) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m   += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l   += (size_t) blockIdx.y * (size_t) scratch_stride;
    attn     += (size_t) blockIdx.y * (size_t) gridDim.x * HD;
    const int h = blockIdx.x, kvh = h / G, hl = h % G, d = threadIdx.x;
    const size_t base = (size_t) kvh * (size_t) n_splits * G + (size_t) hl;
    const float *pm = part_m + base, *pl = part_l + base, *pa = part_acc + base * HD + (size_t) d;
    float M = -FLT_MAX;
    for (int c = 0; c < n_splits; ++c) M = fmaxf(M, pm[(size_t) c * G]);
    float L = 0.0f, acc = 0.0f;
    for (int c = 0; c < n_splits; ++c) {
        const float mc = pm[(size_t) c * G], lc = pl[(size_t) c * G];
        if (lc > 0.0f) {
            const float w = __expf(mc - M);
            L = fmaf(w, lc, L);
            acc = fmaf(w, pa[(size_t) c * G * HD], acc);
        }
    }
    attn[(size_t) h * HD + d] = L > 0.0f ? acc / L : 0.0f;
}
#endif
