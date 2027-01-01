// q4s: q4s_expert_hip_wmma_warp.cuh - warp

#pragma once

// ------------------------------------------------------------------------------------------------
// RDNA4 (gfx1200 / gfx1201) dedicated HIP-Graph-capturable Q4S Decode / Verify Kernels:
//   - TB=8 LDS sdot4 (8 entries staged in 19 KiB LDS, 2 rows/warp = 8 rows/CTA, 128 threads)
//   - Specialized cnt==1 / cnt<=4 / cnt<=8 loops: minimal VGPRs at T=1, 8x weight reuse at T=9..32 & C8..C64
//   - Fused Stage-2 SwiGLU / S_xd -> FWHT-128 -> in-register INT8 quant directly into act_scratch
// ------------------------------------------------------------------------------------------------
template <bool DN>
__global__ void __launch_bounds__(128, 3)
k_q4s_grouped_sdot4_r97(const unsigned long long* __restrict__ grp_ptr,
                        const int32_t* __restrict__ grp_start,
                        const int32_t* __restrict__ n_groups_dev,
                        int cap_groups,
                        const int32_t* __restrict__ ent_dst,
                        const int32_t* __restrict__ ent_tok,
                        const void* __restrict__ act_in,
                        size_t dn_xs_byte_off,
                        float* __restrict__ out,
                        int rows,
                        int K,
                        const uint32_t* __restrict__ e8p,
                        const uint32_t* __restrict__ trit) {
#if defined(Q4S_HW_GFX12)
    constexpr int kTB = 8;
    __shared__ __align__(16) uint32_t s_tab[512];
    __shared__ __align__(16) uint32_t s_xq[kTB][512];   // up to 8 entries x 2048 int8 (16 KiB)
    __shared__ __align__(16) float s_xs[kTB][32];       // up to 8 entries x 32 64-elem scales (1 KiB)
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = static_cast<int>(blockIdx.x) * 8 + warp * 2;
    const int r1 = r0 + 1;
    const int ng = n_groups_dev ? min(n_groups_dev[0], cap_groups) : cap_groups;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int nw_row = K >> 2;
    const int g_sub = lane >> 3;
    int tab_kind = 0;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        if (!blob) continue;
        const int s0 = grp_start[g];
        const int s1 = grp_start[g + 1];
        if (s1 <= s0) continue;

        const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
        const int code = DN ? static_cast<int>(hdr->dn_code) : static_cast<int>(hdr->gu_code);
        const int sbb = sb_bytes(code);
        if (sbb == 0) continue;

        ensure_tab_dyn(code, tab_kind, s_tab, e8p, trit, tid, 128);

        const uint8_t* body = blob + kQ4sHeaderBytes;
        const uint8_t* wbase = body + (DN ? hdr->dn_off : hdr->gu_off);
        const int sr0 = (r0 < rows) ? r0 : (rows - 1);
        const int sr1 = (r1 < rows) ? r1 : (rows - 1);
        const size_t row_stride = static_cast<size_t>(nsb) * static_cast<size_t>(sbb);
        const uint8_t* rowp0 = wbase + static_cast<size_t>(sr0) * row_stride;
        const uint8_t* rowp1 = wbase + static_cast<size_t>(sr1) * row_stride;
        const bool is_sgn = code_signed(code);
        const uint32_t kC = is_sgn ? 0u : ((1u << code) - 1u);
        const uint32_t kBias = is_sgn ? 0u : ((128u - kC) * 0x01010101u);
        const float hscale = is_sgn ? 1.0f : 0.5f;

        for (int e0 = s0; e0 < s1; e0 += kTB) {
            const int cnt = min(kTB, s1 - e0);
            if constexpr (!DN) {
                const float* xr = reinterpret_cast<const float*>(act_in);
                const int total_g = cnt * ngr;
                for (int idx = warp; idx < total_g; idx += 4) {
                    const int j = idx / ngr;
                    const int gi = idx - j * ngr;
                    const int tok = ent_tok[e0 + j];
                    const float2 v = *reinterpret_cast<const float2*>(
                        xr + static_cast<size_t>(tok) * static_cast<size_t>(K) + gi * 64 + lane * 2);
                    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
                    const float sc = (am > 0.0f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
                    const float inv = (am > 0.0f && isfinite(am)) ? (127.0f / am) : 0.0f;
                    const int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
                    const int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
                    const uint32_t lo16 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
                    const uint32_t hi16 = __shfl_xor_sync(kFullMask, lo16, 1);
                    if ((lane & 1) == 0) s_xq[j][gi * 16 + (lane >> 1)] = lo16 | (hi16 << 16);
                    if (lane == 0) s_xs[j][gi] = sc;
                }
            } else {
                const uint32_t* xq_all = reinterpret_cast<const uint32_t*>(act_in);
                const float* xs_all = reinterpret_cast<const float*>(
                    reinterpret_cast<const uint8_t*>(act_in) + dn_xs_byte_off);
                const int total_w = cnt * nw_row;
                for (int idx = tid; idx < total_w; idx += 128) {
                    const int j = idx / nw_row;
                    const int wi = idx - j * nw_row;
                    s_xq[j][wi] = xq_all[static_cast<size_t>(e0 + j) * static_cast<size_t>(nw_row) + wi];
                }
                const int total_g = cnt * ngr;
                for (int idx = tid; idx < total_g; idx += 128) {
                    const int j = idx / ngr;
                    const int gi = idx - j * ngr;
                    s_xs[j][gi] = xs_all[static_cast<size_t>(e0 + j) * static_cast<size_t>(ngr) + gi];
                }
            }
            __syncthreads();

            auto store_pair = [&](int j, float v0, float v1) {
                if (lane == 0 && r0 < rows) {
                    const size_t dr = DN ? static_cast<size_t>(ent_dst ? ent_dst[e0 + j] : (e0 + j))
                                         : static_cast<size_t>(e0 + j);
                    const size_t base = dr * static_cast<size_t>(rows);
                    out[base + r0] = v0;
                    if (r1 < rows) out[base + r1] = v1;
                }
            };

            if (cnt == 1) {
                float a0 = 0.0f, a1 = 0.0f;
                if (r0 < rows) {
#pragma unroll 1
                    for (int sb = 0; sb < nsb; ++sb) {
                        const uint8_t* blk0 = rowp0 + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                        const uint8_t* blk1 = rowp1 + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                        const float eff0 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk0)))) * div255(blk0[2 + g_sub]) * hscale;
                        const float eff1 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk1)))) * div255(blk1[2 + g_sub]) * hscale;
                        uint32_t w0a, w1a, w0b, w1b;
                        unpack8_dyn(code, blk0, lane, s_tab, w0a, w1a);
                        unpack8_dyn(code, blk1, lane, s_tab, w0b, w1b);
                        if (!is_sgn) {
                            w0a = ((w0a << 1) + kBias) ^ 0x80808080u;
                            w1a = ((w1a << 1) + kBias) ^ 0x80808080u;
                            w0b = ((w0b << 1) + kBias) ^ 0x80808080u;
                            w1b = ((w1b << 1) + kBias) ^ 0x80808080u;
                        }
                        const int gi = sb * 4 + g_sub;
                        const int wi = sb * 64 + lane * 2;
                        const int32_t x0 = static_cast<int32_t>(s_xq[0][wi]);
                        const int32_t x1 = static_cast<int32_t>(s_xq[0][wi + 1]);
                        const float xs = s_xs[0][gi];
                        int32_t da = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0a), true, x0, 0, false);
                        da = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1a), true, x1, da, false);
                        a0 = fmaf(eff0 * xs, static_cast<float>(da), a0);
                        int32_t db = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0b), true, x0, 0, false);
                        db = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1b), true, x1, db, false);
                        a1 = fmaf(eff1 * xs, static_cast<float>(db), a1);
                    }
                }
                store_pair(0, warp_sum(a0), warp_sum(a1));
            } else if (cnt <= 4) {
                float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (r0 < rows) {
#pragma unroll 1
                    for (int sb = 0; sb < nsb; ++sb) {
                        const uint8_t* blk0 = rowp0 + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                        const uint8_t* blk1 = rowp1 + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                        const float eff0 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk0)))) * div255(blk0[2 + g_sub]) * hscale;
                        const float eff1 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk1)))) * div255(blk1[2 + g_sub]) * hscale;
                        uint32_t w0a, w1a, w0b, w1b;
                        unpack8_dyn(code, blk0, lane, s_tab, w0a, w1a);
                        unpack8_dyn(code, blk1, lane, s_tab, w0b, w1b);
                        if (!is_sgn) {
                            w0a = ((w0a << 1) + kBias) ^ 0x80808080u;
                            w1a = ((w1a << 1) + kBias) ^ 0x80808080u;
                            w0b = ((w0b << 1) + kBias) ^ 0x80808080u;
                            w1b = ((w1b << 1) + kBias) ^ 0x80808080u;
                        }
                        const int gi = sb * 4 + g_sub;
                        const int wi = sb * 64 + lane * 2;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (j < cnt) {
                                const int32_t x0 = static_cast<int32_t>(s_xq[j][wi]);
                                const int32_t x1 = static_cast<int32_t>(s_xq[j][wi + 1]);
                                const float xs = s_xs[j][gi];
                                int32_t da = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0a), true, x0, 0, false);
                                da = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1a), true, x1, da, false);
                                a0[j] = fmaf(eff0 * xs, static_cast<float>(da), a0[j]);
                                int32_t db = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0b), true, x0, 0, false);
                                db = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1b), true, x1, db, false);
                                a1[j] = fmaf(eff1 * xs, static_cast<float>(db), a1[j]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (j < cnt) store_pair(j, warp_sum(a0[j]), warp_sum(a1[j]));
                }
            } else {
                float a0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float a1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (r0 < rows) {
#pragma unroll 1
                    for (int sb = 0; sb < nsb; ++sb) {
                        const uint8_t* blk0 = rowp0 + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                        const uint8_t* blk1 = rowp1 + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                        const float eff0 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk0)))) * div255(blk0[2 + g_sub]) * hscale;
                        const float eff1 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk1)))) * div255(blk1[2 + g_sub]) * hscale;
                        uint32_t w0a, w1a, w0b, w1b;
                        unpack8_dyn(code, blk0, lane, s_tab, w0a, w1a);
                        unpack8_dyn(code, blk1, lane, s_tab, w0b, w1b);
                        if (!is_sgn) {
                            w0a = ((w0a << 1) + kBias) ^ 0x80808080u;
                            w1a = ((w1a << 1) + kBias) ^ 0x80808080u;
                            w0b = ((w0b << 1) + kBias) ^ 0x80808080u;
                            w1b = ((w1b << 1) + kBias) ^ 0x80808080u;
                        }
                        const int gi = sb * 4 + g_sub;
                        const int wi = sb * 64 + lane * 2;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if (j < cnt) {
                                const int32_t x0 = static_cast<int32_t>(s_xq[j][wi]);
                                const int32_t x1 = static_cast<int32_t>(s_xq[j][wi + 1]);
                                const float xs = s_xs[j][gi];
                                int32_t da = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0a), true, x0, 0, false);
                                da = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1a), true, x1, da, false);
                                a0[j] = fmaf(eff0 * xs, static_cast<float>(da), a0[j]);
                                int32_t db = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w0b), true, x0, 0, false);
                                db = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(w1b), true, x1, db, false);
                                a1[j] = fmaf(eff1 * xs, static_cast<float>(db), a1[j]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j < cnt) store_pair(j, warp_sum(a0[j]), warp_sum(a1[j]));
                }
            }
            __syncthreads();
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups_dev; (void) cap_groups;
    (void) ent_dst; (void) ent_tok; (void) act_in; (void) dn_xs_byte_off;
    (void) out; (void) rows; (void) K; (void) e8p; (void) trit;
#endif
}

// Fused Stage-2 for RDNA4 sdot4 decode/verify: SwiGLU / S_xd -> FWHT-128 -> in-register per-64 INT8 quant into act_scratch.
__global__ void __launch_bounds__(256)
k_q4s_grouped_act_i8_r97(const unsigned long long* __restrict__ grp_ptr,
                         const int32_t* __restrict__ grp_start,
                         const int32_t* __restrict__ n_groups_dev,
                         int cap_groups,
                         const float* __restrict__ gu_scratch,
                         void* __restrict__ act_scratch,
                         size_t dn_xs_byte_off,
                         int n_ff) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const int n128 = n_ff >> 7;
    const int ngr = n_ff >> 6;
    const int ng = n_groups_dev ? min(n_groups_dev[0], cap_groups) : cap_groups;
    uint8_t* xq_base = reinterpret_cast<uint8_t*>(act_scratch);
    float* xs_base = reinterpret_cast<float*>(xq_base + dn_xs_byte_off);

    for (int g = static_cast<int>(blockIdx.x); g < ng; g += static_cast<int>(gridDim.x)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        if (!blob) continue;
        const int s0 = grp_start[g];
        const int s1 = grp_start[g + 1];
        if (s1 <= s0) continue;

        const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
        const bool has_sxd = ((hdr->flags & kQ4sFlagHasSxd) != 0) && (hdr->sxd_off >= 0);
        const __half* sxd = has_sxd ? reinterpret_cast<const __half*>(blob + kQ4sHeaderBytes + hdr->sxd_off) : nullptr;

        for (int e = s0; e < s1; ++e) {
            const float* g_row = gu_scratch + static_cast<size_t>(e) * static_cast<size_t>(2 * n_ff);
            uint8_t* xq_row = xq_base + static_cast<size_t>(e) * static_cast<size_t>(n_ff);
            float* xs_row = xs_base + static_cast<size_t>(e) * static_cast<size_t>(ngr);
            for (int b = warp; b < n128; b += nwarps) {
                const int idx = b * 128 + lane * 4;
                float v0 = q4_silu(g_row[idx + 0]) * g_row[n_ff + idx + 0];
                float v1 = q4_silu(g_row[idx + 1]) * g_row[n_ff + idx + 1];
                float v2 = q4_silu(g_row[idx + 2]) * g_row[n_ff + idx + 2];
                float v3 = q4_silu(g_row[idx + 3]) * g_row[n_ff + idx + 3];
                if (sxd != nullptr) {
                    v0 /= __half2float(sxd[idx + 0]);
                    v1 /= __half2float(sxd[idx + 1]);
                    v2 /= __half2float(sxd[idx + 2]);
                    v3 /= __half2float(sxd[idx + 3]);
                }
                fwht128_warp(v0, v1, v2, v3, lane);
                float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
                for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
                const float sc = (am > 0.0f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
                const float inv = (am > 0.0f && isfinite(am)) ? (127.0f / am) : 0.0f;
                const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v0 * inv)))));
                const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v1 * inv)))));
                const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v2 * inv)))));
                const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v3 * inv)))));
                *reinterpret_cast<uint32_t*>(xq_row + idx) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                if ((lane & 15) == 0) xs_row[b * 2 + (lane >> 4)] = sc;
            }
        }
    }
}

inline bool q4s_r97_sdot4_env_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4S_R97_SDOT4");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

// ------------------------------------------------------------------------------------------------
// RDNA2 (gfx1030 / gfx1031 / gfx1032) zero-spill INT8 sdot4 Q4S grouped prefill (64x32 tile, 128 threads, 4x4 reg tile)
// Uses __builtin_amdgcn_sdot4 (4 INT8 MACs/clk = 2x fdot2 throughput, 4x smaller activation buffers, LDS s_eff cache).
// ------------------------------------------------------------------------------------------------
constexpr int kRdna2I8Ld = 68;   // 17 banks (68 bytes = 17 dwords): zero bank conflicts on ds_read_b32 across 16 rows
constexpr size_t kRdna2I8WsB = static_cast<size_t>(kTcM) * kRdna2I8Ld;
constexpr size_t kRdna2I8XsB = static_cast<size_t>(kTcN) * kRdna2I8Ld;
constexpr size_t kRdna2I8SmemB = kRdna2I8WsB + kRdna2I8XsB + 2048 + static_cast<size_t>(kTcM) * 4 * 4 + kTcN * 4;

template <int C, bool DN>
__global__ void __launch_bounds__(128, 4)
k_q4s_rdna2_sdot4(const unsigned long long* __restrict__ grp_ptr,
                  const int32_t* __restrict__ grp_start,
                  const int32_t* __restrict__ tile_g,
                  const int32_t* __restrict__ tile_j,
                  const int32_t* __restrict__ ntiles_ptr,
                  const int32_t* __restrict__ ent_dst,
                  const int32_t* __restrict__ ent_tok,
                  const int8_t* __restrict__ xq,
                  const float* __restrict__ xs,
                  float* __restrict__ out,
                  int rows,
                  int K,
                  const uint32_t* __restrict__ e8p,
                  const uint32_t* __restrict__ trit) {
#if defined(Q4S_HW_RDNA2)
    __shared__ __align__(16) uint8_t smem[kRdna2I8SmemB];
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= ntiles_ptr[0]) return;
    const int g_id = tile_g[tile];
    const int jt = tile_j[tile];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g_id]);
    if (!blob) return;
    const int s0 = grp_start[g_id];
    const int s1 = grp_start[g_id + 1];
    const int first = s0 + jt * kTcN;
    const int nt = min(kTcN, s1 - first);
    if (nt <= 0) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const uint8_t* wbase = blob + kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);
    constexpr int SBB = sb_bytes(C);

    int8_t* Ws = reinterpret_cast<int8_t*>(smem);
    int8_t* Xs = reinterpret_cast<int8_t*>(smem + kRdna2I8WsB);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem + kRdna2I8WsB + kRdna2I8XsB);
    float* s_eff = reinterpret_cast<float*>(smem + kRdna2I8WsB + kRdna2I8XsB + 2048);
    float* Sx = s_eff + kTcM * 4;

    const int tid = static_cast<int>(threadIdx.x);
    const int row0 = static_cast<int>(blockIdx.x) * kTcM;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int wr = tid >> 1;
    const bool wok = (row0 + wr < rows);
    const int grow = wok ? (row0 + wr) : row0;
    const uint8_t* wrow = wbase + static_cast<size_t>(grow) * static_cast<size_t>(nsb) * SBB;

    const int xr = tid >> 2;
    const int xc16 = (tid & 3) * 16;
    const int xrow = (xr < nt) ? (DN ? (first + xr) : ent_tok[first + xr]) : -1;
    const int sxrow = (tid < kTcN && tid < nt) ? (DN ? (first + tid) : ent_tok[first + tid]) : -1;

    fill_tab_static<C>(s_tab, e8p, trit, tid, 128);

    const int tr = tid >> 3;  // 0..15 -> rows tr*4 + 0..3
    const int tc = tid & 7;   // 0..7  -> cols tc*4 + 0..3

    float tot[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) tot[r][c] = 0.0f;

    uint4 rx = make_uint4(0u, 0u, 0u, 0u);
    float rs = 0.0f;
    auto fetch_x = [&](int gi) {
        if (xrow >= 0) rx = *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(xrow) * K + static_cast<size_t>(gi) * 64 + xc16);
        if (tid < kTcN) rs = (sxrow >= 0) ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 0.0f;
    };
    auto store_x = [&]() {
        uint32_t* dst = reinterpret_cast<uint32_t*>(Xs + xr * kRdna2I8Ld + xc16);
        dst[0] = rx.x; dst[1] = rx.y; dst[2] = rx.z; dst[3] = rx.w;
        if (tid < kTcN) Sx[tid] = rs;
    };
    fetch_x(0);
    store_x();

    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * SBB;
        if ((tid & 1) == 0) {
            const float dh = wok ? (__half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk)))) * kHalfScale) : 0.0f;
            const uint32_t u4 = static_cast<uint32_t>(blk[2]) |
                                (static_cast<uint32_t>(blk[3]) << 8) |
                                (static_cast<uint32_t>(blk[4]) << 16) |
                                (static_cast<uint32_t>(blk[5]) << 24);
            s_eff[wr * 4 + 0] = dh * div255(u4 & 0xFFu);
            s_eff[wr * 4 + 1] = dh * div255((u4 >> 8) & 0xFFu);
            s_eff[wr * 4 + 2] = dh * div255((u4 >> 16) & 0xFFu);
            s_eff[wr * 4 + 3] = dh * div255((u4 >> 24) & 0xFFu);
        }
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1);
            uint32_t* wd = reinterpret_cast<uint32_t*>(Ws + wr * kRdna2I8Ld + (tid & 1) * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                const uint2 p = q4s_hw_decode8_i8<C>(w0, w1);
                wd[c * 2 + 0] = p.x;
                wd[c * 2 + 1] = p.y;
            }
            __syncthreads();

            int32_t ig[4][4];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) ig[r][c] = 0;

#pragma unroll 4
            for (int k4 = 0; k4 < 64; k4 += 4) {
                int32_t wv[4], xv[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) wv[r] = *reinterpret_cast<const int32_t*>(Ws + (tr * 4 + r) * kRdna2I8Ld + k4);
#pragma unroll
                for (int c = 0; c < 4; ++c) xv[c] = *reinterpret_cast<const int32_t*>(Xs + (tc * 4 + c) * kRdna2I8Ld + k4);
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        ig[r][c] = __builtin_amdgcn_sdot4(wv[r], xv[c], ig[r][c], false);
            }

            float eff[4], sx[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) eff[r] = s_eff[(tr * 4 + r) * 4 + g];
#pragma unroll
            for (int c = 0; c < 4; ++c) sx[c] = Sx[tc * 4 + c];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) tot[r][c] = fmaf(eff[r] * sx[c], static_cast<float>(ig[r][c]), tot[r][c]);

            __syncthreads();
            if (gi + 1 < nsb * 4) store_x();
        }
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int lc = tc * 4 + c;
        if (lc < nt) {
            const int e = first + lc;
            const size_t dst_row = DN ? static_cast<size_t>(ent_dst ? ent_dst[e] : e) : static_cast<size_t>(e);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int gr = row0 + tr * 4 + r;
                if (gr < rows) out[dst_row * static_cast<size_t>(rows) + gr] = tot[r][c];
            }
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) tile_g; (void) tile_j; (void) ntiles_ptr;
    (void) ent_dst; (void) ent_tok; (void) xq; (void) xs; (void) out;
    (void) rows; (void) K; (void) e8p; (void) trit;
#endif
}

template <int C, bool DN>
void launch_rdna2_sdot4_code(const unsigned long long* grp_ptr, const int32_t* grp_start,
                             const int32_t* tile_g, const int32_t* tile_j, const int32_t* code_ntiles,
                             int tile_stride, int max_tiles_tc,
                             const int32_t* ent_dst, const int32_t* ent_tok,
                             const int8_t* xq, const float* xs,
                             float* out, int rows, int K,
                             const uint32_t* e8p, const uint32_t* trit, cudaStream_t s) {
    const dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
    k_q4s_rdna2_sdot4<C, DN><<<grid, 128, 0, s>>>(
        grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
        ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
}

inline bool q4s_rdna2_sdot4_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4S_RDNA2_SDOT4");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// ------------------------------------------------------------------------------------------------
// RDNA2 (gfx1030 / gfx1031 / gfx1032) zero-spill fdot2 Q4S grouped prefill (64x32 tile, 128 threads, 4x4 reg tile)
// ------------------------------------------------------------------------------------------------
