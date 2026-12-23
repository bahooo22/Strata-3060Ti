// pack: nemochonk_tier1_kernels.cuh - part 01 of the nemochonk_tier1_accel split. tier1 kernels: fwht128 warp, DSA stage1/2, blackwell/mxfp4 TC gemms
// =============================================================================
// engine/src/nemochonk/nemochonk_tier1_accel.cu
//
// Tier 1 Kernel & Long-Context Accelerators Implementation:
//   1. `BucketedShortcutMoE`: CSR Token-Expert Histogram Bucketer & Fused
//      Tile-Batched `W1 -> Clamped-ReLU^2 -> FWHT-128 -> Q8_1 -> W2` Bridge
//   2. `TwoStageDsaIndexer`: Hierarchical Per-64-Token Bounding-Envelope
//      Two-Stage Lightning Indexer (`0` false negatives)
//   3. `BlackwellMxfp4BlockScaleGemm`: Blackwell (`sm_100/120/121`) Block-Scaled
//      `MXFP4 (E2M1+UE8M0) x MXFP8 (E4M3+UE8M0)` Prefill Kernel + Hopper
//      (`sm_90a`) TMA Ping-Pong Staging + `2 * E2M1` INT8 Isomorphism Fallback
// =============================================================================

#if __has_include("strata/nemochonk/nemochonk_tier1_accel.hpp")
#include "strata/nemochonk/nemochonk_tier1_accel.hpp"
#else
#include "../../include/strata/nemochonk/nemochonk_tier1_accel.hpp"
#endif

#include "nemochonk_cuda_stage.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <vector>

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// Real GPU Device Kernels (Blackwell mxf8f6f4, Hopper TMA Ping-Pong, DSA, MoE)
// -----------------------------------------------------------------------------
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
namespace dev {

__device__ __forceinline__ void tier1_fwht128_warp(float v[4], int lane) noexcept {
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#if defined(__HIP_DEVICE_COMPILE__)
            const float peer = __shfl_xor(v[i], mask);
#else
            const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask);
#endif
            v[i] = upper ? (peer - v[i]) : (v[i] + peer);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= kInvSqrt128;
}

// Stage 1 page bound. Mirrors `TwoStageDsaIndexer::page_upper_bound` exactly (fp64
// accumulation, the same Stage-2 fp32 rounding slack, explicit round-to-nearest ops
// so no FMA contraction): `out_ub[p] + out_err[p]` is the same provable 0-false-negative
// bound the host computes, bit for bit.
__global__ void dsa_stage1_page_ub_kernel(
    const float* __restrict__ iq,
    const float* __restrict__ w_idx,
    const float* __restrict__ page_ik_min,
    const float* __restrict__ page_ik_max,
    float*       __restrict__ out_ub,
    float*       __restrict__ out_err,
    uint32_t num_pages,
    uint32_t idx_heads,
    uint32_t idx_dim
) {
    const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= num_pages) return;

    const float* __restrict__ mn = page_ik_min + static_cast<size_t>(p) * idx_dim;
    const float* __restrict__ mx = page_ik_max + static_cast<size_t>(p) * idx_dim;
    gpu::pdl_wait_primary();

    double ub_total    = 0.0;
    double abs_err_acc = 0.0;
    for (uint32_t h = 0u; h < idx_heads; ++h) {
        const float* __restrict__ qh = iq + static_cast<size_t>(h) * idx_dim;
        const float wh = (w_idx != nullptr) ? w_idx[h] : 1.0f;
        double dot_b = 0.0;
        double abs_b = 0.0;
        for (uint32_t d = 0u; d < idx_dim; ++d) {
            const double qv = static_cast<double>(qh[d]);
            const bool   use_max = (wh >= 0.0f) ? (qv >= 0.0) : (qv < 0.0);
            const double term = __dmul_rn(qv, static_cast<double>(use_max ? mx[d] : mn[d]));
            dot_b = __dadd_rn(dot_b, term);
            abs_b = __dadd_rn(abs_b, fabs(term));
        }
        const double head_ulp = __dadd_rn(__dmul_rn(abs_b, __dmul_rn(static_cast<double>(idx_dim), 1.5e-7)), 1e-7);
        const double relu_b   = fmax(0.0, __dadd_rn(dot_b, (wh >= 0.0f ? head_ulp : -head_ulp)));
        ub_total    = __dadd_rn(ub_total, __dmul_rn(static_cast<double>(wh), relu_b));
        abs_err_acc = __dadd_rn(abs_err_acc, __dmul_rn(fabs(static_cast<double>(wh)), head_ulp));
    }
    out_ub[p]  = static_cast<float>(ub_total);
    out_err[p] = static_cast<float>(__dadd_rn(abs_err_acc, 1e-6));
    gpu::pdl_trigger_dependents();
}

__global__ void dsa_stage2_exact_page_kernel(
    const float*    __restrict__ iq,
    const float*    __restrict__ w_idx,
    const float*    __restrict__ ik_storage,
    const uint32_t* __restrict__ surviving_pages,
    uint32_t num_surviving,
    uint32_t page_tokens,
    uint32_t visible_len,
    uint32_t idx_heads,
    uint32_t idx_dim,
    float*   __restrict__ out_scores
) {
    const uint32_t sp = blockIdx.x;
    if (sp >= num_surviving) return;
    const uint32_t p   = surviving_pages[sp];
    const uint32_t pos = p * page_tokens + threadIdx.x;
    if (threadIdx.x >= page_tokens || pos >= visible_len) return;

    // Same op order and rounding as `TwoStageDsaIndexer::exact_token_score` (explicit
    // round-to-nearest, no FMA contraction): device and host scores are bit-identical.
    const float* __restrict__ ik = ik_storage + static_cast<size_t>(pos) * idx_dim;
    float score = 0.0f;
    for (uint32_t h = 0u; h < idx_heads; ++h) {
        const float* __restrict__ qh = iq + static_cast<size_t>(h) * idx_dim;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < idx_dim; ++d) {
            dot = __fadd_rn(dot, __fmul_rn(qh[d], ik[d]));
        }
        const float relu_d = (dot > 0.0f) ? dot : 0.0f;
        score = __fadd_rn(score, (w_idx != nullptr) ? __fmul_rn(w_idx[h], relu_d) : relu_d);
    }
    out_scores[static_cast<size_t>(sp) * page_tokens + threadIdx.x] = score;
}

// Blackwell (sm_100/120/121) native block-scaled MXFP4 (E2M1+UE8M0) x MXFP8 (E4M3+UE8M0)
// tile kernel with Hopper (sm_90a) TMA async-bulk 2-stage ping-pong shared-memory staging.
__global__ void blackwell_mxfp4_mxfp8_block_scale_gemm_kernel(
    const uint8_t* __restrict__ w_nibbles,
    const uint8_t* __restrict__ w_ue8m0,
    const uint8_t* __restrict__ a_e4m3,
    const uint8_t* __restrict__ a_ue8m0,
    float*         __restrict__ c_out,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && !defined(__HIP_DEVICE_COMPILE__)
    // Hopper (sm_90a+) 2-stage ping-pong shared-memory staging buffers for [16, 64] A & [8, 64] W
    __shared__ alignas(128) uint8_t  smem_a[2][16u * 64u];
    __shared__ alignas(128) uint8_t  smem_w[2][8u * 32u];
    __shared__ alignas(16)  uint8_t  smem_sa[2][16u * 2u];
    __shared__ alignas(16)  uint8_t  smem_sw[2][8u * 2u];
#if defined(NEMOCHONK_ENABLE_PTX_TMA)
    __shared__ alignas(8)   uint64_t mbar[2];
#endif

    const uint32_t m_base = blockIdx.y * 16u;
    const uint32_t n_base = blockIdx.x * 8u;
    const uint32_t tid    = threadIdx.x;
    const uint32_t k_blk  = K / 32u;
    const uint32_t k_half = K / 2u;
    const uint32_t n_k64  = K / 64u;

#if defined(NEMOCHONK_ENABLE_PTX_TMA)
    if (tid == 0u) {
        for (int s = 0; s < 2; ++s) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[s]))));
        }
    }
    __syncthreads();
#endif

    auto stage_k64_async = [&](uint32_t k64_idx, uint32_t stage) noexcept {
        const uint32_t k0 = k64_idx * 64u;
        const uint32_t b0 = k64_idx * 2u;
#if defined(NEMOCHONK_ENABLE_PTX_TMA)
        if (tid == 0u && m_base + 16u <= M && n_base + 8u <= N) {
            const uint32_t mbar_s = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[stage]));
            const uint32_t tx_bytes = 16u * 64u + 8u * 32u;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mbar_s), "r"(tx_bytes));
            for (uint32_t r = 0u; r < 16u; ++r) {
                const uint32_t dst_s = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_a[stage][r * 64u]));
                const void* src_g = a_e4m3 + static_cast<size_t>(m_base + r) * K + k0;
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 64, [%2];\n"
                             :: "r"(dst_s), "l"(src_g), "r"(mbar_s));
            }
            for (uint32_t r = 0u; r < 8u; ++r) {
                const uint32_t dst_s = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_w[stage][r * 32u]));
                const void* src_g = w_nibbles + static_cast<size_t>(n_base + r) * k_half + (k0 / 2u);
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 32, [%2];\n"
                             :: "r"(dst_s), "l"(src_g), "r"(mbar_s));
            }
        } else if (m_base + 16u > M || n_base + 8u > N) {
            for (uint32_t idx = tid; idx < 16u * 64u; idx += blockDim.x) {
                const uint32_t r = idx >> 6;
                const uint32_t c = idx & 63u;
                smem_a[stage][idx] = (m_base + r < M) ? a_e4m3[static_cast<size_t>(m_base + r) * K + k0 + c] : 0u;
            }
            for (uint32_t idx = tid; idx < 8u * 32u; idx += blockDim.x) {
                const uint32_t r = idx >> 5;
                const uint32_t c = idx & 31u;
                smem_w[stage][idx] = (n_base + r < N) ? w_nibbles[static_cast<size_t>(n_base + r) * k_half + (k0 / 2u) + c] : 0u;
            }
            if (tid == 0u) {
                const uint32_t mbar_s = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[stage]));
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 0;\n" :: "r"(mbar_s));
            }
        }
#else
        for (uint32_t idx = tid; idx < 16u * 64u; idx += blockDim.x) {
            const uint32_t r = idx >> 6;
            const uint32_t c = idx & 63u;
            smem_a[stage][idx] = (m_base + r < M) ? a_e4m3[static_cast<size_t>(m_base + r) * K + k0 + c] : 0u;
        }
        for (uint32_t idx = tid; idx < 8u * 32u; idx += blockDim.x) {
            const uint32_t r = idx >> 5;
            const uint32_t c = idx & 31u;
            smem_w[stage][idx] = (n_base + r < N) ? w_nibbles[static_cast<size_t>(n_base + r) * k_half + (k0 / 2u) + c] : 0u;
        }
#endif
        if (tid < 32u) {
            const uint32_t r = tid >> 1;
            const uint32_t s = tid & 1u;
            smem_sa[stage][tid] = (m_base + r < M) ? a_ue8m0[static_cast<size_t>(m_base + r) * k_blk + b0 + s] : 127u;
        }
        if (tid < 16u) {
            const uint32_t r = tid >> 1;
            const uint32_t s = tid & 1u;
            smem_sw[stage][tid] = (n_base + r < N) ? w_ue8m0[static_cast<size_t>(n_base + r) * k_blk + b0 + s] : 127u;
        }
    };

    if (n_k64 == 0u) return;
    uint32_t stage = 0u;
    stage_k64_async(0u, stage);
    __syncthreads();

    float acc[4]{0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t lane = tid & 31u;

    for (uint32_t k64 = 0u; k64 < n_k64; ++k64) {
#if defined(NEMOCHONK_ENABLE_PTX_TMA)
        if (tid == 0u) {
            const uint32_t mbar_s = static_cast<uint32_t>(__cvta_generic_to_shared(&mbar[stage]));
            const uint32_t phase  = (k64 >> 1) & 1u;
            uint32_t done = 0u;
            while (!done) {
                asm volatile(
                    "{\n\t"
                    ".reg .pred p;\n\t"
                    "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\t"
                    "selp.u32 %0, 1, 0, p;\n\t"
                    "}\n"
                    : "=r"(done) : "r"(mbar_s), "r"(phase)
                );
            }
        }
        __syncthreads();
#endif
        if (k64 + 1u < n_k64) {
            stage_k64_async(k64 + 1u, stage ^ 1u);
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(NEMOCHONK_ENABLE_PTX_MXF4)
        // Blackwell sm_100/120/121 native mxf8f6f4 block-scale MMA m16n8k64 path
        if (tid < 32u) {
            uint32_t a_reg[4]{};
            uint32_t b_reg[2]{};
            const uint32_t group_id = lane >> 2;
            const uint32_t thr_in_grp = lane & 3u;
            for (int r = 0; r < 4; ++r) {
                const uint32_t row = group_id + ((r & 1) ? 8u : 0u);
                const uint32_t col = thr_in_grp * 4u + ((r & 2) ? 32u : 0u);
                uint32_t v = 0u;
                memcpy(&v, &smem_a[stage][row * 64u + col], 4u);
                a_reg[r] = v;
            }
            for (int r = 0; r < 2; ++r) {
                const uint32_t row = group_id;
                const uint32_t col = thr_in_grp * 4u + (r ? 16u : 0u);
                uint32_t v = 0u;
                memcpy(&v, &smem_w[stage][row * 32u + col], 4u);
                b_reg[r] = v;
            }
            const auto desc = arch::make_mxf4_scale_desc(
                smem_sa[stage][group_id * 2u], smem_sa[stage][group_id * 2u + 1u],
                smem_sw[stage][group_id * 2u], smem_sw[stage][group_id * 2u + 1u]
            );
            arch::mma_mxf8f6f4_m16n8k64_e4m3_e2m1(acc, a_reg, b_reg, acc, desc);
        }
#else
        (void)lane;
        if (tid < 128u) {
            const uint32_t mr = tid >> 3;
            const uint32_t nr = tid & 7u;
            if (m_base + mr < M && n_base + nr < N) {
                float sum = 0.0f;
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const float sa = ue8m0_to_scale(smem_sa[stage][mr * 2u + sub]);
                    const float sw = ue8m0_to_scale(smem_sw[stage][nr * 2u + sub]);
                    float bsum = 0.0f;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint8_t bv = smem_w[stage][nr * 32u + sub * 16u + j];
                        const float a0 = fp8_e4m3_to_fp32(smem_a[stage][mr * 64u + sub * 32u + 2u * j + 0u]);
                        const float a1 = fp8_e4m3_to_fp32(smem_a[stage][mr * 64u + sub * 32u + 2u * j + 1u]);
                        bsum = __fadd_rn(bsum, __fadd_rn(__fmul_rn(mxfp4_nib_e2m1_f32(bv & 0x0Fu), a0), __fmul_rn(mxfp4_nib_e2m1_f32((bv >> 4) & 0x0Fu), a1)));
                    }
                    sum = __fadd_rn(sum, __fmul_rn(__fmul_rn(sa, sw), bsum));
                }
                acc[0] += sum;
            }
        }
#endif
        __syncthreads();
        stage ^= 1u;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(NEMOCHONK_ENABLE_PTX_MXF4)
    if (tid < 32u) {
        const uint32_t g = lane >> 2;
        const uint32_t t = lane & 3u;
        const uint32_t r0 = m_base + g, r1 = m_base + g + 8u;
        const uint32_t c0 = n_base + t * 2u, c1 = c0 + 1u;
        if (r0 < M && c0 < N) c_out[static_cast<size_t>(r0) * N + c0] = acc[0];
        if (r0 < M && c1 < N) c_out[static_cast<size_t>(r0) * N + c1] = acc[1];
        if (r1 < M && c0 < N) c_out[static_cast<size_t>(r1) * N + c0] = acc[2];
        if (r1 < M && c1 < N) c_out[static_cast<size_t>(r1) * N + c1] = acc[3];
    }
#else
    if (tid < 128u) {
        const uint32_t mr = tid >> 3;
        const uint32_t nr = tid & 7u;
        if (m_base + mr < M && n_base + nr < N) {
            c_out[static_cast<size_t>(m_base + mr) * N + (n_base + nr)] = acc[0];
        }
    }
#endif
#else
    (void)w_nibbles; (void)w_ue8m0; (void)a_e4m3; (void)a_ue8m0; (void)c_out;
    (void)M; (void)N; (void)K;
#endif
}

// 0.0-ULP `2 * E2M1` INT8 isomorphism fallback kernel for `M < 16` or pre-Blackwell
__global__ void mxfp4_int8_iso_gemm_kernel(
    const uint8_t*       __restrict__ w_nibbles,
    const uint8_t*       __restrict__ w_ue8m0,
    const BlockQ8_1_G32* __restrict__ a_q8,
    float*               __restrict__ c_out,
    uint32_t M,
    uint32_t N,
    uint32_t K
) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= M || n >= N) return;

    const uint32_t k_blk  = K / 32u;
    const uint32_t k_half = K / 2u;
    const uint8_t*       wn = w_nibbles + static_cast<size_t>(n) * k_half;
    const uint8_t*       ws = w_ue8m0   + static_cast<size_t>(n) * k_blk;
    const BlockQ8_1_G32* aq = a_q8      + static_cast<size_t>(m) * k_blk;

    float acc = 0.0f;
    for (uint32_t b = 0u; b < k_blk; ++b) {
        const BlockQ8_1_G32& xb = aq[b];
        if (xb.d == 0.0f) continue;
        const float half_sc = (ws[b] == 255u) ? __int_as_float(0x7fffffff) : ldexpf(1.0f, static_cast<int>(ws[b]) - 128);
        const uint8_t* wb = wn + static_cast<size_t>(b) * 16u;
        int32_t isum = 0;
        for (uint32_t j = 0u; j < 16u; j += 2u) {
            const uint16_t nib4 = static_cast<uint16_t>(wb[j]) | (static_cast<uint16_t>(wb[j + 1u]) << 8);
            const uint32_t w_s8x4 = arch::unpack_4xe2m1_to_s8x4_prmt3(nib4);
            int32_t x_s8x4 = 0;
            memcpy(&x_s8x4, xb.qs + 2u * j, sizeof(int32_t));
            isum = gpu::dp4a_s32(static_cast<int32_t>(w_s8x4), x_s8x4, isum);
        }
        acc = __fadd_rn(acc, __fmul_rn(__fmul_rn(half_sc, xb.d), static_cast<float>(isum)));
    }
    c_out[static_cast<size_t>(m) * N + n] = acc;
}

} // namespace dev
#endif // __CUDACC__ || __HIPCC__

namespace {

// -----------------------------------------------------------------------------
// Portable Codec Unpack & Q8_1 `dp4a` Helpers for `BucketedShortcutMoE`
