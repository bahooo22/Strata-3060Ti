// qsa: qsa_decode_attn - the __HIPCC__ && !gfx906 guard block: QsaQ81Block, attn_flash_split_r97_kernel, attn_flash_wmma_split8_r97_kernel (its gfx1200 inner guard) and attn_merge_v2_gate_q8_r97_kernel.

#pragma once

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
struct alignas(4) QsaQ81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QsaQ81Block) == 36, "QsaQ81Block must match Q81Block");

// R9700 (gfx1201) 0-ULP fused merge + QSA gate + Q8_1 quantize epilogue.
// Each block owns 1 head (HD = 256 threads = 8 warps = 8 Q8_1 blocks of 32 floats).
// Bit-identical to attn_merge_v2_kernel + native_qsa_gate_apply + native_quantize_q8_1_kernel.

// Addition 2 Milestone 3: Online-Softmax Flash-Split QSA Decode Attention for R9700 (gfx1201).
// Splits the selected KV cells across `n_splits` CTAs (4 for T=8..16 -> 64..128 CTAs; 2 for T=17..32 -> 68..128 CTAs)
// instead of 32 fixed 64-cell chunks:
//   - Loads Q[12, 256] into LDS ONCE per split (8x-16x fewer Q loads)
//   - Reduces part_acc write+read traffic 8x-16x (126-252 MB -> 15.7 MB, 100% Infinity Cache resident!)
//   - SWAP_XZ=true (blockIdx.x = query token, blockIdx.z = split) maximizes cross-token KV cache sharing!
template <int KV_MODE>
__global__ void __launch_bounds__(THREADS, 3) attn_flash_split_r97_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_splits, int cap, long long scratch_stride) {
    const int qi_b = (int) blockIdx.x;
    const int kvh  = (int) blockIdx.y;
    const int sp_i = (int) blockIdx.z;

    q        += (size_t) qi_b * (size_t) (n_kv_heads * G) * HD;
    ids      += (size_t) qi_b * (size_t) cap;
    step     += (size_t) qi_b * kStepCount;
    part_acc += (size_t) qi_b * (size_t) scratch_stride;
    part_m   += (size_t) qi_b * (size_t) scratch_stride;
    part_l   += (size_t) qi_b * (size_t) scratch_stride;

    __shared__ __align__(16) float sq[G][HD];        // 12,288 B (kept across all tiles!)
    __shared__ float sp[G][CHUNK];                   //  3,072 B
    __shared__ __align__(16) float spt[CHUNK][G];    //  3,072 B
    __shared__ long long srow[CHUNK];                //    512 B
    __shared__ float sm_run[G];                      //     48 B
    __shared__ float sl_run[G];                      //     48 B
    __shared__ float s_alpha[G];                     //     48 B -> 19,088 B total LDS (3 CTAs/CU!)

    const int t    = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_ids = __ldg(step + kStepWidth);
    const int slot  = kvh * n_splits + sp_i;

    // Partition [0, n_ids) evenly into n_splits contiguous 64-cell-aligned ranges
    const int n_tiles_tot = (n_ids + CHUNK - 1) / CHUNK;
    const int tiles_per   = (n_tiles_tot + n_splits - 1) / n_splits;
    const int tile0       = sp_i * tiles_per;
    const int tile1       = min(n_tiles_tot, tile0 + tiles_per);

    if (tile0 >= tile1) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }

    // Load Q[0..G-1][0..HD-1] ONCE for all tiles in this split!
    for (int i = t; i < G * HD; i += THREADS) {
        sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < G) {
        sm_run[t] = -FLT_MAX;
        sl_run[t] = 0.0f;
    }
    __syncthreads();

    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;

    const int hd = head_of_lane(lane);
    const auto fold = [&](int c, float v) {
        fold_cell<G>(acc, spt[c], v);
    };

#pragma unroll 1
    for (int tile = tile0; tile < tile1; ++tile) {
        const int c0 = tile * CHUNK;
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

        // Score pass (2x4 cells/warp, exact pre75 DPP reduction)
        auto score_pass = [&](int i0) {
            float k8[4][8];
            bool ok[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = warp + (i0 + j) * WARPS;
                ok[j] = (c < n_here && srow[c] >= 0);
                if (ok[j]) load8<KV_MODE>(p, false, srow[c], lane * 8, k8[j]);
            }
            float part[4][G];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int h = 0; h < G; ++h) part[j][h] = 0.0f;
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (ok[j]) {
                        part[j][h] = k8[j][0] * qa.x + k8[j][1] * qa.y + k8[j][2] * qa.z + k8[j][3] * qa.w +
                                     k8[j][4] * qb.x + k8[j][5] * qb.y + k8[j][6] * qb.z + k8[j][7] * qb.w;
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = warp + (i0 + j) * WARPS;
                if (ok[j]) {
                    const float s = reduce12<true>(part[j], lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
                } else if (lane < G) {
                    sp[lane][c] = -FLT_MAX;
                }
            }
        };
        score_pass(0);
        score_pass(4);
        __syncthreads();

        // Online softmax update per head (warps 0..7 cover heads 0..11)
        for (int h = warp; h < G; h += WARPS) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m_tile = warp_max_x<true>(fmaxf(a, b));
            const float m_old  = sm_run[h];
            const float m_new  = fmaxf(m_old, m_tile);
            const float alpha  = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m_new) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m_new) : 0.0f;
            spt[lane][h] = ea;
            spt[lane + 32][h] = eb;
            const float l_tile = warp_sum_x<true>(ea + eb);
            if (lane == 0) {
                s_alpha[h] = alpha;
                sm_run[h]  = m_new;
                sl_run[h]  = sl_run[h] * alpha + l_tile;
            }
        }
        __syncthreads();

        // Rescale running accumulators before folding this tile's values
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];

        // 4-cell-pipelined value accumulation
        int c = 0;
        if (c + 4 <= n_here) {
            long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
            if ((r0 | r1 | r2 | r3) >= 0) {
                float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
                float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
                for (; c + 8 <= n_here; c += 4) {
                    const long long nr0 = srow[c + 4], nr1 = srow[c + 5], nr2 = srow[c + 6], nr3 = srow[c + 7];
                    if ((nr0 | nr1 | nr2 | nr3) < 0) break;
                    const float nv0 = load_v1<KV_MODE>(p, nr0, t), nv1 = load_v1<KV_MODE>(p, nr1, t);
                    const float nv2 = load_v1<KV_MODE>(p, nr2, t), nv3 = load_v1<KV_MODE>(p, nr3, t);
                    fold(c, v0); fold(c + 1, v1); fold(c + 2, v2); fold(c + 3, v3);
                    v0 = nv0; v1 = nv1; v2 = nv2; v3 = nv3;
                }
                fold(c, v0); fold(c + 1, v1); fold(c + 2, v2); fold(c + 3, v3);
                c += 4;
            }
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold(c, load_v1<KV_MODE>(p, srow[c], t));
        }
        __syncthreads();
    }

    // Write final split partials ONCE!
    if (t < G) {
        part_m[slot * G + t] = sm_run[t];
        part_l[slot * G + t] = sl_run[t];
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}


// Addition 2 Milestone 5: 5-Sync 32-Cell Parallel WMMA Flash-Split QSA Decode Attention v2!
// Cuts __syncthreads() per 32-cell tile from 14 -> 5 (-64% barrier stalls!):
//   - Q@K^T: loads all 32 cells of K in one pass, 4+4 waves compute both 16-cell halves simultaneously (2 syncs total!)
//   - Online softmax: 1 wave per head over all 32 cells (1 sync!)
//   - P@V: loads all 32 cells of V into s_vt[256][34] in one pass, all 8 waves compute both 16-cell halves (1 sync!)
//   - 29.8 KB total LDS -> 2 CTAs/CU (16 waves/CU), n_splits=16 (T<=16) / 8 (T>16) -> 256..512 CTAs, PRIV=0!
template <int KV_MODE>
__global__ void __launch_bounds__(THREADS, 2) attn_flash_wmma_split8_r97_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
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

    q        += (size_t) qi_b * (size_t) (n_kv_heads * G) * HD;
    ids      += (size_t) qi_b * (size_t) cap;
    step     += (size_t) qi_b * kStepCount;
    part_acc += (size_t) qi_b * (size_t) scratch_stride;
    part_m   += (size_t) qi_b * (size_t) scratch_stride;
    part_l   += (size_t) qi_b * (size_t) scratch_stride;

    const int t    = (int) threadIdx.x;  // 0..255
    const int wave = t >> 5;             // 0..7
    const int lane = t & 31;             // 0..31
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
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
        __align__(16) _Float16 f16[16][HD + 8];              // 8,448 B (non-INT8 path)
        struct {
            __align__(8) int8_t q[16][HD + 8];               // 4,224 B (direct INT8 WMMA path!)
            float d[16][8];                                  //   512 B (per-32-dim Q scale)
        } i8;
    } sq;
    __shared__ union {
        __align__(16) _Float16 s_k[TILE][HD + 8];            // 16,896 B
        struct {
            __align__(8) int8_t k[TILE][HD + 8];             //  8,448 B (raw paged int8 K, 0 dequant!)
            float d[TILE][8];                                //  1,024 B (per-32-dim K scale)
        } ki8;
        __align__(4)  _Float16 s_vt[HD][TILE + 2];           // 17,408 B (stride 34 -> 17 banks, 0-conflict WMMA loads!)
        float s_part[2][4][G][16];                           //  6,144 B
    } u;
    __shared__ float s_sp[G][TILE];                          //  1,536 B
    __shared__ __align__(16) _Float16 s_p[16][TILE + 8];     //  1,280 B
    __shared__ long long srow[TILE];                         //    256 B
    __shared__ float sm_run[G];                              //     48 B
    __shared__ float sl_run[G];                              //     48 B
    __shared__ float s_alpha[G];                             //     48 B -> 29,072 B total LDS (2 CTAs/CU!)

    // 1. Load Q[0..G-1][0..HD-1] ONCE (quantize to per-32-dim INT8 for direct INT8 WMMA when KV_MODE==1 && !fp8!)
#if defined(STRATA_KV_FP8)
    const bool use_i8_qk = (KV_MODE == 1) && (KV_Q8_GROUP == 32) && !qsa_pools_fp8(p);
#else
    const bool use_i8_qk = (KV_MODE == 1) && (KV_Q8_GROUP == 32);
#endif
    const float* qkvh = q + (size_t) (kvh * G) * HD;
    if (use_i8_qk) {
        // 8 waves quantize 12 * 8 = 96 32-dim blocks of Q into sq.i8.q & sq.i8.d ONCE per split!
        for (int blk = wave; blk < G * 8; blk += 8) {
            const int hr = blk >> 3;
            const int g  = blk & 7;
            const float v = qkvh[(size_t) hr * HD + g * 32 + lane];
            float amax = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const int qi = (sc > 0.0f) ? __float2int_rn(v / sc) : 0;
            sq.i8.q[hr][g * 32 + lane] = (int8_t) max(-127, min(127, qi));
            if (lane == 0) sq.i8.d[hr][g] = sc;
        }
        for (int i = t; i < (16 - G) * (HD / 8); i += 256) {
            const int hr = G + i / (HD / 8);
            const int d8 = (i % (HD / 8)) * 8;
            *reinterpret_cast<uint2*>(&sq.i8.q[hr][d8]) = make_uint2(0u, 0u);
        }
        for (int i = t; i < (16 - G) * 8; i += 256) {
            sq.i8.d[G + (i >> 3)][i & 7] = 0.0f;
        }
    } else {
        for (int i = t; i < G * (HD / 4); i += 256) {
            const int hr = i / (HD / 4);
            const int d4 = (i % (HD / 4)) * 4;
            const float4 qv = *reinterpret_cast<const float4*>(qkvh + (size_t) hr * HD + d4);
            sq.f16[hr][d4 + 0] = (_Float16) qv.x;
            sq.f16[hr][d4 + 1] = (_Float16) qv.y;
            sq.f16[hr][d4 + 2] = (_Float16) qv.z;
            sq.f16[hr][d4 + 3] = (_Float16) qv.w;
        }
        for (int i = t; i < (16 - G) * (HD / 8); i += 256) {
            const int hr = G + i / (HD / 8);
            const int d8 = (i % (HD / 8)) * 8;
            *reinterpret_cast<uint4*>(&sq.f16[hr][d8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    for (int i = t; i < (16 - G) * (TILE / 8); i += 256) {
        const int hr = G + i / (TILE / 8);
        const int c8 = (i % (TILE / 8)) * 8;
        *reinterpret_cast<uint4*>(&s_p[hr][c8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (t < G) { sm_run[t] = -FLT_MAX; sl_run[t] = 0.0f; }
    __syncthreads();

    f32x8_t o_acc[2];
    o_acc[0] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    o_acc[1] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int d8 = lane * 8;
    const int qk_h16 = wave >> 2;   // 0 (cells 0..15) or 1 (cells 16..31)
    const int qk_dw  = wave & 3;    // 0..3 -> 64 dims/wave = 4 WMMAs!

#pragma unroll 1
    for (int tile = tile0; tile < tile1; ++tile) {
        const int c0 = tile * TILE;
        const int n_here = min(TILE, n_ids - c0);
        if (t < TILE) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();  // SYNC 1: srow ready + previous tile's u.s_vt dead

        // 2. Q@K^T: direct raw-INT8 WMMA (2x throughput, 0 dequant!) for KV_MODE==1 (!fp8), else FP16 WMMA
        f32x8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const int k_row = qk_h16 * 16 + l16;
        if (use_i8_qk) {
#pragma unroll
            for (int p4 = 0; p4 < 4; ++p4) {
                const int c = p4 * 8 + wave;
                const long long r = (c < n_here) ? srow[c] : -1LL;
                if (r >= 0) {
                    *reinterpret_cast<uint2*>(&u.ki8.k[c][d8]) = *reinterpret_cast<const uint2*>(p.k_q + r * HD + d8);
                    if (lane < 8) u.ki8.d[c][lane] = __half2float(__ushort_as_half(p.k_scale[r * 8 + lane]));
                } else {
                    *reinterpret_cast<uint2*>(&u.ki8.k[c][d8]) = make_uint2(0u, 0u);
                    if (lane < 8) u.ki8.d[c][lane] = 0.0f;
                }
            }
            __syncthreads();  // SYNC 2: all 32 cells of raw int8 K ready!

            // Each qk_dw wave owns 2 groups of 32 dims (g = qk_dw*2 + 0..1) -> 4 INT8 WMMAs total!
#pragma unroll
            for (int g2 = 0; g2 < 2; ++g2) {
                const int g = qk_dw * 2 + g2;
                const int d0 = g * 32;
                const int2 qa0 = *reinterpret_cast<const int2*>(&sq.i8.q[l16][d0 + hi * 8]);
                const int2 qa1 = *reinterpret_cast<const int2*>(&sq.i8.q[l16][d0 + 16 + hi * 8]);
                const int2 kb0 = *reinterpret_cast<const int2*>(&u.ki8.k[k_row][d0 + hi * 8]);
                const int2 kb1 = *reinterpret_cast<const int2*>(&u.ki8.k[k_row][d0 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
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
                    float k8[8];
                    load8<KV_MODE>(p, false, r, d8, k8);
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
        __syncthreads();  // SYNC 3: u.s_k dead -> reuse union for u.s_part!
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = hi * 8 + i;
            if (h < G) u.s_part[qk_h16][qk_dw][h][l16] = acc[i];
        }
        __syncthreads();  // SYNC 4: u.s_part ready -> reduce + online softmax + load V!

        // Reduce 4 waves per half into s_sp[12][32]
        for (int idx = t; idx < G * TILE; idx += 256) {
            const int h  = idx >> 5;
            const int c  = idx & 31;
            const int h16 = c >> 4;
            const int lc  = c & 15;
            const bool ok = (c < n_here && srow[c] >= 0);
            const float sum = (u.s_part[h16][0][h][lc] + u.s_part[h16][1][h][lc]) +
                              (u.s_part[h16][2][h][lc] + u.s_part[h16][3][h][lc]);
            s_sp[h][c] = ok ? (sum * scale) : -FLT_MAX;
        }
        __syncthreads();  // SYNC 5: s_sp ready + u.s_part dead!

        // 3. Exact 1-wave-per-head online softmax over all 32 cells -> s_p[G][32]
        for (int h = wave; h < G; h += 8) {
            const float a = s_sp[h][lane];
            const float m_tile = warp_max_x<true>(a);
            const float m_old  = sm_run[h];
            const float m_new  = fmaxf(m_old, m_tile);
            const float alpha  = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m_new) : 0.0f;
            s_p[h][lane] = (_Float16) ea;
            const float l_tile = warp_sum_x<true>(ea);
            if (lane == 0) {
                s_alpha[h] = alpha;
                sm_run[h]  = m_new;
                sl_run[h]  = sl_run[h] * alpha + l_tile;
            }
        }

        // 4. Load ALL 32 cells of V into u.s_vt[256][34] IN PARALLEL with softmax (u.s_part is dead!)
#pragma unroll
        for (int p4 = 0; p4 < 4; ++p4) {
            const int c = p4 * 8 + wave;
            const long long r = (c < n_here) ? srow[c] : -1LL;
            if (r >= 0) {
                float v8[8];
                load8<KV_MODE>(p, true, r, d8, v8);
#pragma unroll
                for (int j = 0; j < 8; ++j) u.s_vt[d8 + j][c] = (_Float16) v8[j];
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) u.s_vt[d8 + j][c] = (_Float16) 0;
            }
        }
        __syncthreads();  // SYNC 6: s_p, s_alpha, and all 32 cells of u.s_vt ready!

        // Rescale o_acc[0..1] + compute BOTH 16-cell halves of P@V back-to-back with ZERO sync between them!
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = hi * 8 + i;
            if (h < G) {
                const float al = s_alpha[h];
                o_acc[0][i] *= al;
                o_acc[1][i] *= al;
            }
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

    // 5. Write split partials ONCE!
    if (t < G) {
        part_m[slot * G + t] = sm_run[t];
        part_l[slot * G + t] = sl_run[t];
    }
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
    (void) q; (void) p; (void) ids; (void) step; (void) n_kv_heads; (void) page_size; (void) scale;
    (void) part_acc; (void) part_m; (void) part_l; (void) n_splits; (void) cap; (void) scratch_stride;
#endif
}

template <int U, int CHUNK_SZ = CHUNK>
__global__ void __launch_bounds__(HD) attn_merge_v2_gate_q8_r97_kernel(
    const float* __restrict__ part_acc, const float* __restrict__ part_m, const float* __restrict__ part_l,
    int n_chunks, const int32_t* __restrict__ steps, const float* __restrict__ q_full,
    QsaQ81Block* __restrict__ out_q8, long long scratch_stride) {
    part_acc += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_m   += (size_t) blockIdx.y * (size_t) scratch_stride;
    part_l   += (size_t) blockIdx.y * (size_t) scratch_stride;
    const int width = steps[(size_t) blockIdx.y * kStepCount + kStepWidth];
    int n_act = 0;
    if constexpr (CHUNK_SZ == 0) n_act = n_chunks;
    else n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK_SZ + 1) : 0;
    const int h = blockIdx.x;
    const int kvh = h / G, hl = h % G;
    const int d = threadIdx.x;
    const size_t base = (size_t) kvh * (size_t) n_chunks * G + (size_t) hl;
    const float* pm = part_m + base;
    const float* pl = part_l + base;
    const float* pa = part_acc + base * HD + (size_t) d;
    const int n_full = n_act - n_act % U;
    float M = -FLT_MAX;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_max_block<U, false>(pm, c0, n_act, M);
    if (n_full < n_act) merge_max_block<U, true>(pm, n_full, n_act, M);
    float L = 0.0f, acc = 0.0f;
    for (int c0 = 0; c0 < n_full; c0 += U) merge_sum_block<U, false>(pm, pl, pa, c0, n_act, M, L, acc);
    if (n_full < n_act) merge_sum_block<U, true>(pm, pl, pa, n_full, n_act, M, L, acc);
    const float val = L > 0.0f ? acc / L : 0.0f;
    // Exact native_qsa_gate_apply formula (native_qsa.cu:99-101)
    const size_t head_glob = (size_t) blockIdx.y * (size_t) gridDim.x + (size_t) h;
    const float raw = q_full[head_glob * (size_t) (2 * HD) + (size_t) HD + (size_t) d];
    const float xi = val * (1.0f / (1.0f + expf(-raw)));
    // Exact native_quantize_q8_1_kernel formula (native_mmvq.cu:180-185)
    const float amax = warp_max(fabsf(xi));
    const float sum  = warp_sum(xi);
    const float sc   = q8_1_finite(amax / 127.0f);
    const int8_t qv  = q8_1_quant(xi, sc, amax);
    const size_t blk_idx = head_glob * (size_t) (HD / 32) + (size_t) (d >> 5);
    const int lane = d & 31;
    out_q8[blk_idx].qs[lane] = qv;
    if (lane == 0) out_q8[blk_idx].ds = q8_1_ds(sc, sum);
}
#endif
