// ncx: ncx_kernels_decode.cuh - part 01 of the ncx_kernels split. fwht128 helpers, codec decode to BF16, embedding gather, decode kernels
// ncx_kernels.cu - NemoChonk-on-.strata kernels that the PR-derived library (ncpr/) does not have:
// codec decode to BF16 (+ inverse FWHT128), embedding gather, and the codec-aware routed expert path.
#include "ncx_kernels.hpp"

#include "ncx_codec.cuh"
#include "kernels/pdl.cuh"
#if !defined(STRATA_USE_HIP)
#include <cooperative_groups.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "ncx_hip_dpp.cuh"  // RDNA2: register-file lane exchanges (bit-identical)


namespace ncx {

// ------------------------------------------------------------------------------------------------
// FWHT128 helper: all 128 threads of the block call it on s[0..127]
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ void fwht128_smem(float* s, int tid) {
    #pragma unroll
    for (int len = 1; len < 128; len <<= 1) {
        __syncthreads();
        const float a = s[tid];
        const float b = s[tid ^ len];
        __syncthreads();
        s[tid] = (tid & len) ? (b - a) : (a + b);
    }
    __syncthreads();
    s[tid] *= 0.08838834764831845f;  // 1/sqrt(128)
    __syncthreads();
}

// Normalised 128-point Walsh-Hadamard transform of 128 values held by one warp (lane owns elements 4*lane .. 4*lane+3)
__device__ __forceinline__ void warp_fwht128(float (&v)[4], int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[2] = a - c; v[1] = b + d; v[3] = b - d;
    #pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
        const bool up = (lane & sh) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], sh);
            v[i] = up ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;
}

// sp-pp-bw: experts whose two matrices are MXFP4 / S3_K / E8P can run on the sm_120 block-scaled MMA kernels (ncx_expert_bw.inc)
__device__ __forceinline__ bool ncx_bw_ok(const ExpDesc& d) {
    return (d.c1 == DC_MX || d.c1 == DC_S3 || d.c1 == DC_E8P) && (d.c2 == DC_MX || d.c2 == DC_S3 || d.c2 == DC_E8P);
}

__device__ __forceinline__ float act_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.f ? c : 0.f;
    return __fmul_rn(r, r);  // nc-fastmtp: never contracted into the transform's first add (fma(r, r, x)), so fused and unfused paths round alike
}

template <typename OutT> __device__ __forceinline__ OutT cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
template <> __device__ __forceinline__ __half cvt_out<__half>(float v) { return __float2half_rn(v); }

// one block (128 threads) per matrix row; W = decode(code) [ -> FWHT128 along the columns ]
template <typename OutT>
__global__ void k_decode_mat(int code, const uint8_t* __restrict__ src, int rows, int cols, int fwht,
                             const uint8_t* __restrict__ e8p, OutT* __restrict__ out) {
    __shared__ float s[128];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    for (int cb = 0; cb < cols; cb += 128) {
        float v = mat_dec(code, src, rows, cols, row, cb + tid, e8p);
        s[tid] = v;
        if (fwht) {
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
        }
        out[(size_t)row * cols + cb + tid] = cvt_out<OutT>(v);
        __syncthreads();
    }
}

// Fast superblock-parallel GGUF IQ* / Q4_K / Q8_0 -> BF16/F32 decoder (1 warp = 32 lanes x 8 elems = 256-weight superblock)
template <typename OutT>
__global__ void k_decode_iq_mat(int code, const uint8_t* __restrict__ src, int n_sb, OutT* __restrict__ out) {
    const int sb_idx = (blockIdx.x * 8) + (threadIdx.x >> 5);
    if (sb_idx >= n_sb) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* sb = src + (size_t)sb_idx * (size_t)iq_sb_bytes(code);
    OutT* dst = out + (size_t)sb_idx * 256 + lane * 8;
    const int ib = lane >> 2;
    const int l  = lane & 3;
    float v[8];
    switch (code) {
        case DC_IQ1_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint16_t hw = iq_rd16(sb + 34 + ib * 2);
            const float dl = d * static_cast<float>(2 * ((hw >> 12) & 7u) + 1);
            const float delta = (hw & 0x8000u) ? -0.125f : 0.125f;
            const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) |
                                 (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
            const uint2 gv = iq_load_iq1s_u2(idx);
            const uint32_t mw[2] = {gv.x, gv.y};
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = dl * (static_cast<float>(static_cast<int8_t>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu)) + delta);
            break;
        }
        case DC_IQ1_M: {
            const uint16_t s0 = iq_rd16(sb + 48), s1 = iq_rd16(sb + 50), s2 = iq_rd16(sb + 52), s3 = iq_rd16(sb + 54);
            const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
            const float d = iq_fp16(d_bits);
            const uint16_t sw = (ib < 2) ? s0 : (ib < 4) ? s1 : (ib < 6) ? s2 : s3;
            const int sh = 6 * (ib & 1) + (l >= 2 ? 3 : 0);
            const float dl = d * static_cast<float>(2 * ((sw >> sh) & 7u) + 1);
            const uint8_t hb = sb[32 + ib * 2 + (l >> 1)];
            const uint32_t idx = static_cast<uint32_t>(sb[ib * 4 + l]) |
                                 ((l & 1) ? ((static_cast<uint32_t>(hb) << 4) & 0x700u)
                                          : ((static_cast<uint32_t>(hb) << 8) & 0x700u));
            const float delta = (hb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
            const uint2 gv = iq_load_iq1s_u2(idx);
            const uint32_t mw[2] = {gv.x, gv.y};
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = dl * (static_cast<float>(static_cast<int8_t>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu)) + delta);
            break;
        }
        case DC_IQ2_XXS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t* gidx = sb + 2 + ib * 8;
            const uint32_t aux = iq_rd32(gidx + 4);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
            const uint64_t gval = iqtab::iq2xxs_grid[gidx[l]];
            const uint8_t sgn = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint32_t mw[2] = {static_cast<uint32_t>(gval), static_cast<uint32_t>(gval >> 32)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = db * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ2_XS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[66 + ib];
            const float dl = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
            const uint16_t qw = iq_rd16(sb + 2 + lane * 2);
            const uint64_t gval = iqtab::iq2xs_grid[qw & 511u];
            const uint8_t sgn = iqtab::ksigns_iq2xs[qw >> 9];
            const uint32_t mw[2] = {static_cast<uint32_t>(gval), static_cast<uint32_t>(gval >> 32)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = dl * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ2_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[74 + ib];
            const float dl = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
            const uint32_t idx = static_cast<uint32_t>(sb[2 + lane]) | ((static_cast<uint32_t>(sb[66 + ib]) << (8 - 2 * l)) & 0x300u);
            const uint64_t gval = iqtab::iq2s_grid[idx];
            const uint8_t sgn = sb[34 + lane];
            const uint32_t mw[2] = {static_cast<uint32_t>(gval), static_cast<uint32_t>(gval >> 32)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = dl * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ3_XXS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint32_t aux = iq_rd32(sb + 66 + ib * 4);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint8_t sgn = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint32_t mw[2] = {iqtab::iq3xxs_grid[sb[2 + lane * 2]], iqtab::iq3xxs_grid[sb[2 + lane * 2 + 1]]};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = db * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ3_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[106 + (ib >> 1)];
            const float dl = d * static_cast<float>(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
            const uint8_t hb = sb[66 + ib];
            const uint32_t i0 = static_cast<uint32_t>(sb[2 + lane * 2]) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
            const uint32_t i1 = static_cast<uint32_t>(sb[2 + lane * 2 + 1]) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
            const uint32_t mw[2] = {iqtab::iq3s_grid[i0], iqtab::iq3s_grid[i1]};
            const uint8_t sgn = sb[74 + lane];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = dl * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ4_XS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint16_t sch = iq_rd16(sb + 2);
            const uint8_t scl = sb[4 + (ib >> 1)];
            const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* qs = sb + 8 + ib * 16 + (l & 1) * 8;
            if (l < 2) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = dl * static_cast<float>(iqtab::kvalues_iq4nl[qs[k] & 0x0Fu]);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = dl * static_cast<float>(iqtab::kvalues_iq4nl[qs[k] >> 4]);
            }
            break;
        }
        case DC_Q4_K: {
            const float d = iq_fp16(iq_rd16(sb));
            const float dmin = iq_fp16(iq_rd16(sb + 2));
            uint8_t sc = 0, mn = 0;
            iq_k4_sc_min(ib, sb + 4, sc, mn);
            const float dl = d * static_cast<float>(sc), ml = dmin * static_cast<float>(mn);
            const uint8_t* qs = sb + 16 + ((ib >> 1) << 5) + l * 8;
            if (ib & 1) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = fmaf(dl, static_cast<float>(qs[k] >> 4), -ml);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = fmaf(dl, static_cast<float>(qs[k] & 0x0Fu), -ml);
            }
            break;
        }
        case DC_Q8_0: {
            const uint8_t* blk = sb + ib * 34;
            const float d = iq_fp16(iq_rd16(blk));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2 + l * 8);
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = d * static_cast<float>(qs[k]);
            break;
        }
        default:
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = 0.0f;
            break;
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) dst[k] = cvt_out<OutT>(v[k]);
}

// P18: Generic single-pass IQ/Q4_K/Q8_0 -> (int8_t wq[N, K], float wsc[N, K/64]) decoder (1 warp = 256 weights = 4 x 64-weight blocks)
__global__ void __launch_bounds__(256) k_decode_iq_to_q8_64(
    int code, const uint8_t* __restrict__ src, int n_sb, int8_t* __restrict__ wq, float* __restrict__ wsc) {
    const int sb_idx = (blockIdx.x * 8) + (threadIdx.x >> 5);
    if (sb_idx >= n_sb) return;
    const int lane = threadIdx.x & 31;
    const int ib = lane >> 2;
    const int l = lane & 3;
    const uint8_t* sb = src + (size_t)sb_idx * (size_t)iq_sb_bytes(code);
    float v[8];
    switch (code) {
        case DC_IQ1_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint16_t hw = iq_rd16(sb + 34 + ib * 2);
            const float dl = d * static_cast<float>(2 * ((hw >> 12) & 7u) + 1);
            const float delta = (hw & 0x8000u) ? -0.125f : 0.125f;
            const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) | (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
            const uint2 gv = iq_load_iq1s_u2(idx);
            const uint32_t mw[2] = {gv.x, gv.y};
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = dl * (static_cast<float>(static_cast<int8_t>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu)) + delta);
            break;
        }
        case DC_IQ1_M: {
            const uint16_t s0 = iq_rd16(sb + 48), s1 = iq_rd16(sb + 50), s2 = iq_rd16(sb + 52), s3 = iq_rd16(sb + 54);
            const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
            const float d = iq_fp16(d_bits);
            const uint16_t sw = (ib < 2) ? s0 : (ib < 4) ? s1 : (ib < 6) ? s2 : s3;
            const int sh = 6 * (ib & 1) + (l >= 2 ? 3 : 0);
            const float dl = d * static_cast<float>(2 * ((sw >> sh) & 7u) + 1);
            const uint8_t hb = sb[32 + ib * 2 + (l >> 1)];
            const uint32_t idx = static_cast<uint32_t>(sb[ib * 4 + l]) | ((l & 1) ? ((static_cast<uint32_t>(hb) << 4) & 0x700u) : ((static_cast<uint32_t>(hb) << 8) & 0x700u));
            const float delta = (hb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
            const uint2 gv = iq_load_iq1s_u2(idx);
            const uint32_t mw[2] = {gv.x, gv.y};
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = dl * (static_cast<float>(static_cast<int8_t>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu)) + delta);
            break;
        }
        case DC_IQ2_XXS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t* gidx = sb + 2 + ib * 8;
            const uint32_t aux = iq_rd32(gidx + 4);
            const float db = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
            const uint64_t gval = iqtab::iq2xxs_grid[gidx[l]];
            const uint8_t sgn = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint32_t mw[2] = {static_cast<uint32_t>(gval), static_cast<uint32_t>(gval >> 32)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = db * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ2_XS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[66 + ib];
            const float dl = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
            const uint16_t qw = iq_rd16(sb + 2 + lane * 2);
            const uint64_t gval = iqtab::iq2xs_grid[qw & 511u];
            const uint8_t sgn = iqtab::ksigns_iq2xs[qw >> 9];
            const uint32_t mw[2] = {static_cast<uint32_t>(gval), static_cast<uint32_t>(gval >> 32)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = dl * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ2_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[74 + ib];
            const float dl = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
            const uint32_t idx = static_cast<uint32_t>(sb[2 + lane]) | ((static_cast<uint32_t>(sb[66 + ib]) << (8 - 2 * l)) & 0x300u);
            const uint64_t gval = iqtab::iq2s_grid[idx];
            const uint8_t sgn = sb[34 + lane];
            const uint32_t mw[2] = {static_cast<uint32_t>(gval), static_cast<uint32_t>(gval >> 32)};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = dl * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ3_XXS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint32_t aux = iq_rd32(sb + 66 + ib * 4);
            const float dl = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            const uint8_t sgn = iqtab::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const uint32_t mw[2] = {iqtab::iq3xxs_grid[sb[2 + lane * 2]], iqtab::iq3xxs_grid[sb[2 + lane * 2 + 1]]};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = dl * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ3_S: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint8_t scb = sb[106 + (ib >> 1)];
            const float dl = d * static_cast<float>(1 + 2 * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
            const uint8_t hb = sb[66 + ib];
            const uint32_t i0 = static_cast<uint32_t>(sb[2 + lane * 2 + 0]) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
            const uint32_t i1 = static_cast<uint32_t>(sb[2 + lane * 2 + 1]) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
            const uint8_t sgn = sb[74 + lane];
            const uint32_t mw[2] = {iqtab::iq3s_grid[i0], iqtab::iq3s_grid[i1]};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float mag = static_cast<float>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
                v[k] = dl * (((sgn >> k) & 1u) ? -mag : mag);
            }
            break;
        }
        case DC_IQ4_XS: {
            const float d = iq_fp16(iq_rd16(sb));
            const uint16_t sch = iq_rd16(sb + 2);
            const uint8_t scl = sb[4 + (ib >> 1)];
            const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t* qs = sb + 8 + ib * 16 + (l & 1) * 8;
            if (l < 2) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = dl * static_cast<float>(iqtab::kvalues_iq4nl[qs[k] & 0x0Fu]);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = dl * static_cast<float>(iqtab::kvalues_iq4nl[qs[k] >> 4]);
            }
            break;
        }
        case DC_Q4_K: {
            const float d = iq_fp16(iq_rd16(sb));
            const float dmin = iq_fp16(iq_rd16(sb + 2));
            uint8_t sc = 0, mn = 0;
            iq_k4_sc_min(ib, sb + 4, sc, mn);
            const float dl = d * static_cast<float>(sc), ml = dmin * static_cast<float>(mn);
            const uint8_t* qs = sb + 16 + ((ib >> 1) << 5) + l * 8;
            if (ib & 1) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = fmaf(dl, static_cast<float>(qs[k] >> 4), -ml);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) v[k] = fmaf(dl, static_cast<float>(qs[k] & 0x0Fu), -ml);
            }
            break;
        }
        case DC_Q8_0: {
            const uint8_t* blk = sb + ib * 34;
            const float d = iq_fp16(iq_rd16(blk));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2 + l * 8);
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = d * static_cast<float>(qs[k]);
            break;
        }
        default:
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = 0.0f;
            break;
    }
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) amax = fmaxf(amax, fabsf(v[k]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float sc64 = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q0 = max(-127, min(127, __float2int_rn(v[k] * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v[k + 4] * inv)));
        p0 |= (static_cast<uint32_t>(q0 & 0xFF) << (8 * k));
        p1 |= (static_cast<uint32_t>(q1 & 0xFF) << (8 * k));
    }
    *reinterpret_cast<uint2*>(wq + (size_t)sb_idx * 256u + (size_t)lane * 8u) = make_uint2(p0, p1);
    if ((lane & 7) == 0) wsc[(size_t)sb_idx * 4u + (size_t)(lane >> 3)] = sc64;
}

#if defined(STRATA_USE_HIP)
namespace hipiq {
bool launch_decode_r4_bf16(int code, const uint8_t* src, int rows, int cols, __nv_bfloat16* out, cudaStream_t st);
bool launch_decode_r4_f32(int code, const uint8_t* src, int rows, int cols, float* out, cudaStream_t st);
}
#else
#include "ncx_iq_repack.cuh"
#include "ncx_iq_trunk.cuh"
#endif

void launch_decode_bf16(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p,
                        __nv_bfloat16* out, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    if (!fwht && (cols & 255) == 0 && hipiq::launch_decode_r4_bf16(code, src, rows, cols, out, st)) return;
#endif
    if (is_gguf_iq_code(code) && !fwht && (cols & 255) == 0) {
        const int n_sb = (int)(((size_t)rows * (size_t)cols) >> 8);
#if !defined(STRATA_USE_HIP)
        if (is_r4_iq_code(code)) { iqtrunk::try_launch_decode_r4<__nv_bfloat16>(code, src, n_sb, out, st); return; }
#endif
        k_decode_iq_mat<__nv_bfloat16><<<(n_sb + 7) / 8, 256, 0, st>>>(code, src, n_sb, out);
        return;
    }
    k_decode_mat<__nv_bfloat16><<<rows, 128, 0, st>>>(code, src, rows, cols, fwht ? 1 : 0, e8p, out);
}
void launch_decode_f32(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p,
                       float* out, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    if (!fwht && (cols & 255) == 0 && hipiq::launch_decode_r4_f32(code, src, rows, cols, out, st)) return;
#endif
    if (is_gguf_iq_code(code) && !fwht && (cols & 255) == 0) {
        const int n_sb = (int)(((size_t)rows * (size_t)cols) >> 8);
#if !defined(STRATA_USE_HIP)
        if (is_r4_iq_code(code)) { iqtrunk::try_launch_decode_r4<float>(code, src, n_sb, out, st); return; }
#endif
        k_decode_iq_mat<float><<<(n_sb + 7) / 8, 256, 0, st>>>(code, src, n_sb, out);
        return;
    }
    k_decode_mat<float><<<rows, 128, 0, st>>>(code, src, rows, cols, fwht ? 1 : 0, e8p, out);
}
#if !defined(STRATA_USE_HIP)
void launch_decode_iq_h(int code, const uint8_t* src, int rows, int cols, __half* out, cudaStream_t st) {
    const int n_sb = (int)(((size_t)rows * (size_t)cols) >> 8);
    if (is_r4_iq_code(code)) { iqtrunk::try_launch_decode_r4<__half>(code, src, n_sb, out, st); return; }
    k_decode_iq_mat<__half><<<(n_sb + 7) / 8, 256, 0, st>>>(code, src, n_sb, out);
}
void launch_decode_iq_to_q8_64(int code, const uint8_t* src, int rows, int cols, int8_t* wq, float* wsc, cudaStream_t st) {
    const int n_sb = (int)(((size_t)rows * (size_t)cols) >> 8);
    if (is_r4_iq_code(code)) { iqtrunk::try_launch_decode_r4_q8_64(code, src, n_sb, wq, wsc, st); return; }
    k_decode_iq_to_q8_64<<<(n_sb + 7) / 8, 256, 0, st>>>(code, src, n_sb, wq, wsc);
}
bool launch_repack_iq_to_r4(int src_code, const uint8_t* src, uint8_t* dst, int64_t total_blocks, cudaStream_t st) {
    return launch_repack_iq_to_r4_impl(src_code, src, dst, total_blocks, st);
}
#endif

// ------------------------------------------------------------------------------------------------
__global__ void k_gather_embed(const __nv_bfloat16* __restrict__ table, const int* __restrict__ ids, int T, int H,
                               __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    const __nv_bfloat16* row = table + (size_t)ids[t] * H;
    for (int h = threadIdx.x; h < H; h += blockDim.x) out[(size_t)t * H + h] = row[h];
}
void launch_gather_embed(const __nv_bfloat16* table, const int* d_ids, int T, int H, __nv_bfloat16* out, cudaStream_t st) {
    k_gather_embed<<<T, 256, 0, st>>>(table, d_ids, T, H, out);
}

// ------------------------------------------------------------------------------------------------
// Routed experts. z [T,768] bf16 (the latent), ids [T*10], wts [T*10].
