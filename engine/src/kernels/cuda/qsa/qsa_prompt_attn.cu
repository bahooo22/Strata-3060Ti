// qsa: see include/strata/kernels/qsa_prompt_attn.hpp.
#include "../../../backends/cuda/native_bf16.cuh"
#include "strata/core/dispatch_stats.hpp"
// src/kernels/cuda/qsa_prompt_attn.cu - see include/strata/kernels/qsa_prompt_attn.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/halo_env.hpp"
#include "strata/core/gfx12_platform_defaults.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/core/q4_opt.hpp"
#include "../../../backends/cuda/schedule_scope.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#include "strata/prefill/rtx30_pf_exp.hpp"
#endif  // STRATA_RTX30_CUDA
#include <cstdlib>
#include <cstring>
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/pdl.hpp"
#define STRATA_Q81_FASTMATH_DIV
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

#include <atomic>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <type_traits>

// The gfx12 matrix-core prompt attention (STRATA_HIP_WMMA) with nothing set: on in a Linux build (kGfx12PromptDefaultsOn), and on Windows too in the
// HIP Qwen4-35B-A3B (q4_lite) build.  Measured on a Windows R9700, b1 tree, 3 rounds: Ultra 4K / 16K prompts 2,099 / 2,257 -> 2,501 / 3,039 tok/s,
// Balanced 2,264 / 2,407 -> 2,681 / 3,190, decode unchanged; golden (36 probes, 5,760 tokens vs BF16) within the WMMA margins (R9700-DEC, 2026-12-16).
// STRATA_HIP_WMMA=0 still turns it off.  Every other build reads kGfx12PromptDefaultsOn as before.
#if defined(STRATA_Q4_OPT) && defined(STRATA_USE_HIP)
#define STRATA_PA_GFX12_DEFAULT true
#else
#define STRATA_PA_GFX12_DEFAULT strata::core::kGfx12PromptDefaultsOn
#endif

// The Volta (sm_70) prompt-attention kernels (m8n8k4, further down) are compiled into the experimental CUDA build
// (STRATA_EXPERIMENTAL_SM60) and into strata-q4-lite's packages that carry an sm_70 image (its CMake defines
// STRATA_PA_VOLTA_KERNELS for this file alone).  Without them an sm_70 card has no kernel here: m16n8k8 / m16n8k16 are
// sm_75+ and compile to a trap, so the host must not launch them (qsa_prompt_attn_batch returns false below sm_75).
#if defined(STRATA_EXPERIMENTAL_SM60) || defined(STRATA_PA_VOLTA_KERNELS)
#define STRATA_PA_VOLTA_BUILD 1
#endif

namespace strata::kernels {
namespace {
#include "qsa_prompt_attn_v1.cuh"
#include "qsa_prompt_attn_v2.cuh"
#include "qsa_prompt_attn_v2_decode.cuh"
#include "qsa_prompt_attn_v2_launch.cuh"
#include "qsa_prompt_attn_v3.cuh"
#include "qsa_prompt_attn_v3_k8v4.cuh"
#if !defined(__HIPCC__)
#include "qsa_prompt_attn_v3_p2.cuh"
#include "qsa_prompt_attn_v3_fp16.cuh"
#include "qsa_prompt_attn_v3_p2t.cuh"
#include "qsa_prompt_attn_v3_p2t_decode.cuh"
#include "qsa_prompt_attn_v3_ozaki_g8.cuh"
#endif  // !__HIPCC__
#include "qsa_prompt_attn_launch.cuh"
#include "qsa_prompt_attn_v70.cuh"
#if defined(__HIPCC__)
#include "qsa_prompt_attn_wmma.cuh"
#include "qsa_prompt_attn_wmma_q2_r9700.cuh"
#include "qsa_prompt_attn_wmma_iu8_r9700.cuh"
#include "qsa_prompt_attn_wmma_launch.cuh"
#include "qsa_prompt_attn_wmma_halo.cuh"
#endif

#if !defined(__HIPCC__)
// 8-query-per-CTA Block-Union QSA Prompt Attention (sm_80+, G==8, HD==256, KV_MODE==1).
// Streams an exact 8-way sorted merge over 8 adjacent queries' ascending selected cell lists in 32-cell chunks,
// loading each unique K/V cell ONCE per CTA (4-6x fewer KV DRAM reads at 32K-512K) and computing Q*K^T and P*V
// on FP16 Tensor Cores (mma.sync.m16n8k16) with hi+lo FP16 split and offset-binary INT8->FP16 unpack.
struct UnionI8Smem {
    __half qh[8][8][HD + 8];
    __half ql[8][8][HD + 8];
    int8_t kv[32][HD + 16];
    float sc[32][4];
    float sp[8][8][33];
    long long row[32];
    uint8_t mask[32];
    float mrow[8][8];
    float lsum[8][8];
    float alpha[8][8];
    float qdown[8];
    int n_here;
};

__global__ void __launch_bounds__(256)
prompt_attn_i8_union_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                            const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                            float* __restrict__ attn, int cap, int n_q_total) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (G == 8 && HD == 256 && KV_Q8_GROUP == 64) {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        UnionI8Smem& S = *reinterpret_cast<UnionI8Smem*>(smem_raw);
        const int q0 = (int) blockIdx.x * 8;
        const int nq = min(8, n_q_total - q0);
        if (nq <= 0) return;
        const int kvh = (int) blockIdx.y;
        const int t = (int) threadIdx.x;
        const int warp = t >> 5;
        const int lane = t & 31;
        const int gid = lane >> 2;
        const int tig = lane & 3;
        const int n_head = n_kv_heads * G;

        // Warp m stages query q0 + m into S.qh[m] / S.ql[m] with exact power-of-2 scaling.
        const int m = warp;
        if (m < nq) {
            const float* qm = q + (size_t) (q0 + m) * (size_t) n_head * HD + (size_t) (kvh * G) * HD;
            float qmv = 0.0f;
            for (int i = lane; i < G * HD; i += 32) qmv = fmaxf(qmv, fabsf(qm[i]));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) qmv = fmaxf(qmv, __shfl_xor_sync(0xffffffffu, qmv, o));
            int qe = 0;
            if (qmv > 0.0f) frexpf(qmv, &qe);
            const float qup = qmv > 0.0f ? ldexpf(1.0f, 14 - qe) : 0.0f;
            if (lane == 0) S.qdown[m] = qmv > 0.0f ? ldexpf(scale_log2, qe - 14) : 0.0f;
            for (int i = lane; i < G * HD; i += 32) {
                const int h = i / HD;
                const int d = i % HD;
                const float x = qm[i] * qup;
                const __half hi = __float2half_rn(x);
                S.qh[m][h][d] = hi;
                S.ql[m][h][d] = __float2half_rn(x - __half2float(hi));
            }
            if (lane < G) {
                S.mrow[m][lane] = -INFINITY;
                S.lsum[m][lane] = 0.0f;
                S.alpha[m][lane] = 0.0f;
            }
        }

        // Streaming 8-way sorted merge state held in threads 0..7.
        int u_ptr = 0;
        const int u_len = (t < 8 && t < nq) ? __ldg(steps + (size_t) (q0 + t) * kStepCount + kStepWidth) : 0;
        const int32_t* u_ids = (t < 8 && t < nq) ? (ids + (size_t) (q0 + t) * cap) : nullptr;
        int32_t u_cur = (t < 8 && t < nq && u_ptr < u_len) ? __ldg(u_ids + u_ptr) : 0x7fffffff;

        float acc[32][2];
#pragma unroll
        for (int nt = 0; nt < 32; ++nt) { acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; }

        __syncthreads();
        const float my_qdown = (m < nq) ? S.qdown[m] : 0.0f;

        for (;;) {
            if (t < 8) {
                int nh = 0;
                for (int c = 0; c < 32; ++c) {
                    int32_t mn = u_cur;
                    mn = min(mn, __shfl_xor_sync(0xffu, mn, 4));
                    mn = min(mn, __shfl_xor_sync(0xffu, mn, 2));
                    mn = min(mn, __shfl_xor_sync(0xffu, mn, 1));
                    if (mn == 0x7fffffff) break;
                    const uint32_t bm = __ballot_sync(0xffu, u_cur == mn) & 0xffu;
                    if (u_cur == mn) {
                        ++u_ptr;
                        u_cur = (u_ptr < u_len) ? __ldg(u_ids + u_ptr) : 0x7fffffff;
                    }
                    if (t == 0) {
                        const long long pg = (long long) __ldg(p.page_table + mn / page_size);
                        S.row[c] = (pg >= 0) ? (pg * n_kv_heads + kvh) * page_size + (mn % page_size) : -1;
                        S.mask[c] = (uint8_t) bm;
                    }
                    ++nh;
                }
                if (t == 0) S.n_here = nh;
            }
            __syncthreads();
            const int n_here = S.n_here;
            if (n_here == 0) break;

            // Load up to 32 unique K rows ONCE for all 8 queries.
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx = t + j * 256;
                const int ci = idx >> 4;
                const int pc = idx & 15;
                const long long r = (ci < n_here) ? S.row[ci] : -1;
                *reinterpret_cast<uint4*>(&S.kv[ci][pc * 16]) =
                    (r >= 0) ? __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc) : make_uint4(0u, 0u, 0u, 0u);
            }
            if (t < 128) {
                const int ci = t >> 2;
                const int sgi = t & 3;
                const long long r = (ci < n_here) ? S.row[ci] : -1;
                S.sc[ci][sgi] = (r >= 0) ? __half2float(__ushort_as_half(__ldg(p.k_scale + r * 4 + sgi))) : 0.0f;
            }
            __syncthreads();

            const bool has_any = (m < nq) && (__ballot_sync(0xffffffffu, lane < n_here && ((S.mask[lane] >> m) & 1u) != 0) != 0u);
            if (has_any) {
#pragma unroll
                for (int ch = 0; ch < 2; ++ch) {
                    const int c_base = ch * 16;
                    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int sg = 0; sg < 4; ++sg) {
                        const int d_sg = sg * 64;
                        const float sc0 = S.sc[c_base + gid][sg];
                        const float sc1 = S.sc[c_base + gid + 8][sg];
                        float sa[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            const int d0 = d_sg + ks * 16;
                            uint32_t ka[4];
                            ka[0] = i8x2_to_h2((uint32_t) *reinterpret_cast<const uint16_t*>(&S.kv[c_base + gid][d0 + 2 * tig]));
                            ka[1] = i8x2_to_h2((uint32_t) *reinterpret_cast<const uint16_t*>(&S.kv[c_base + gid + 8][d0 + 2 * tig]));
                            ka[2] = i8x2_to_h2((uint32_t) *reinterpret_cast<const uint16_t*>(&S.kv[c_base + gid][d0 + 8 + 2 * tig]));
                            ka[3] = i8x2_to_h2((uint32_t) *reinterpret_cast<const uint16_t*>(&S.kv[c_base + gid + 8][d0 + 8 + 2 * tig]));
                            uint32_t bh[2], bl[2];
                            bh[0] = *reinterpret_cast<const uint32_t*>(&S.qh[m][gid][d0 + 2 * tig]);
                            bh[1] = *reinterpret_cast<const uint32_t*>(&S.qh[m][gid][d0 + 8 + 2 * tig]);
                            bl[0] = *reinterpret_cast<const uint32_t*>(&S.ql[m][gid][d0 + 2 * tig]);
                            bl[1] = *reinterpret_cast<const uint32_t*>(&S.ql[m][gid][d0 + 8 + 2 * tig]);
                            mma16816(sa, ka, bh);
                            mma16816(sa, ka, bl);
                        }
                        tot[0] = fmaf(sa[0], sc0, tot[0]);
                        tot[1] = fmaf(sa[1], sc0, tot[1]);
                        tot[2] = fmaf(sa[2], sc1, tot[2]);
                        tot[3] = fmaf(sa[3], sc1, tot[3]);
                    }
                    const int c0 = c_base + gid;
                    const int c1 = c_base + gid + 8;
                    const bool ok0 = (c0 < n_here && S.row[c0] >= 0 && ((S.mask[c0] >> m) & 1u) != 0);
                    const bool ok1 = (c1 < n_here && S.row[c1] >= 0 && ((S.mask[c1] >> m) & 1u) != 0);
                    const int h0 = 2 * tig;
                    S.sp[m][h0][c0] = ok0 ? (tot[0] * my_qdown) : -INFINITY;
                    S.sp[m][h0 + 1][c0] = ok0 ? (tot[1] * my_qdown) : -INFINITY;
                    S.sp[m][h0][c1] = ok1 ? (tot[2] * my_qdown) : -INFINITY;
                    S.sp[m][h0 + 1][c1] = ok1 ? (tot[3] * my_qdown) : -INFINITY;
                }
                __syncwarp();
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float x = (lane < n_here) ? S.sp[m][h][lane] : -INFINITY;
                    float mx = x;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    const float m_old = S.mrow[m][h];
                    const float m_new = fmaxf(m_old, mx);
                    const float e = (x > -INFINITY) ? exp2f(x - m_new) : 0.0f;
                    S.sp[m][h][lane] = e;
                    float sum = e;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    if (lane == 0) {
                        const float a = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new);
                        S.alpha[m][h] = a;
                        S.lsum[m][h] = fmaf(S.lsum[m][h], a, sum);
                        S.mrow[m][h] = m_new;
                    }
                }
                __syncwarp();
            }
            __syncthreads();

            // Load up to 32 unique V rows ONCE for all 8 queries.
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int idx = t + j * 256;
                const int ci = idx >> 4;
                const int pc = idx & 15;
                const long long r = (ci < n_here) ? S.row[ci] : -1;
                *reinterpret_cast<uint4*>(&S.kv[ci][pc * 16]) =
                    (r >= 0) ? __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc) : make_uint4(0u, 0u, 0u, 0u);
            }
            if (t < 128) {
                const int ci = t >> 2;
                const int sgi = t & 3;
                const long long r = (ci < n_here) ? S.row[ci] : -1;
                S.sc[ci][sgi] = (r >= 0) ? __half2float(__ushort_as_half(__ldg(p.v_scale + r * 4 + sgi))) : 0.0f;
            }
            __syncthreads();

            if (has_any) {
                const float a0 = S.alpha[m][gid];
#pragma unroll
                for (int nt = 0; nt < 32; ++nt) {
                    acc[nt][0] *= a0;
                    acc[nt][1] *= a0;
                }
#pragma unroll
                for (int sg = 0; sg < 4; ++sg) {
#pragma unroll
                    for (int ch = 0; ch < 2; ++ch) {
                        const int cc = ch * 16;
                        if (cc >= n_here) break;
                        const float p0 = S.sp[m][gid][cc + 2 * tig] * S.sc[cc + 2 * tig][sg];
                        const float p1 = S.sp[m][gid][cc + 2 * tig + 1] * S.sc[cc + 2 * tig + 1][sg];
                        const float p2 = S.sp[m][gid][cc + 8 + 2 * tig] * S.sc[cc + 8 + 2 * tig][sg];
                        const float p3 = S.sp[m][gid][cc + 8 + 2 * tig + 1] * S.sc[cc + 8 + 2 * tig + 1][sg];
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
                            __half2 hh0 = __halves2half2(h_0, h_1), hh1 = __halves2half2(h_2, h_3);
                            uint32_t pa[4];
                            pa[0] = *reinterpret_cast<uint32_t*>(&hh0);
                            pa[1] = pack_h2(x0 - __half2float(h_0), x1 - __half2float(h_1));
                            pa[2] = *reinterpret_cast<uint32_t*>(&hh1);
                            pa[3] = pack_h2(x2 - __half2float(h_2), x3 - __half2float(h_3));
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const int nt = sg * 8 + j;
                                const int col = nt * 8 + gid;
                                const uint32_t v01 = ((uint32_t) (uint8_t) S.kv[cc + 2 * tig][col]) |
                                                     ((uint32_t) (uint8_t) S.kv[cc + 2 * tig + 1][col] << 8);
                                const uint32_t v23 = ((uint32_t) (uint8_t) S.kv[cc + 8 + 2 * tig][col]) |
                                                     ((uint32_t) (uint8_t) S.kv[cc + 8 + 2 * tig + 1][col] << 8);
                                const uint32_t bv[2] = {i8x2_to_h2(v01), i8x2_to_h2(v23)};
                                float vc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                mma16816(vc, pa, bv);
                                acc[nt][0] = fmaf(vc[0] + vc[2], pdown, acc[nt][0]);
                                acc[nt][1] = fmaf(vc[1] + vc[3], pdown, acc[nt][1]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (m < nq) {
            const float l = S.lsum[m][gid];
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
            float* dst = attn + (size_t) (q0 + m) * (size_t) n_head * HD + (size_t) (kvh * G + gid) * HD;
#pragma unroll
            for (int nt = 0; nt < 32; ++nt) {
                dst[nt * 8 + 2 * tig] = acc[nt][0] * inv;
                dst[nt * 8 + 2 * tig + 1] = acc[nt][1] * inv;
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size;
    (void) scale_log2; (void) attn; (void) cap; (void) n_q_total;
    __trap();
#endif
}

bool launch_i8_union(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                     int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    if constexpr (G != 8 || HD != 256 || KV_Q8_GROUP != 64) return false;
    if (n_q < 8 || cap <= 0) return false;
    static int dev_ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (dev_ok[dev] == 0) {
        cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
        cudaFuncAttributes fa{};
        const int bytes = (int) sizeof(UnionI8Smem);
        const bool ok = cudaFuncGetAttributes(&fa, prompt_attn_i8_union_kernel) == cudaSuccess &&
                        fa.binaryVersion >= 80 && fa.ptxVersion >= 80 &&
                        cudaFuncSetAttribute(prompt_attn_i8_union_kernel,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
        if (ok) {
            cudaFuncSetAttribute(prompt_attn_i8_union_kernel,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        if (!ok) (void) cudaGetLastError();
        if (swapped) cudaThreadExchangeStreamCaptureMode(&prev);
        dev_ok[dev] = ok ? 1 : -1;
    }
    if (dev_ok[dev] < 0) return false;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535 * 8) {
        const int64_t nb = (n_q - q0) < (65535 * 8) ? (n_q - q0) : (65535 * 8);
        const dim3 grid((unsigned) ((nb + 7) / 8), (unsigned) s.n_head_kv);
        prompt_attn_i8_union_kernel<<<grid, 256, sizeof(UnionI8Smem), st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount,
            (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, (int) nb);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (i8_union): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    strata::dispatch::Stats::get().note("kv_prompt_int8_union8");
    return true;
}
#endif

int g_pa_imma = -1;   // STRATA_PROMPT_ATTN_IMMA: -1 not read yet; qsa_prompt_attn_set_imma (tests) overrides it
#if defined(STRATA_USE_HIP) && defined(STRATA_Q4_OPT)
// #11425 (X7): RDNA2 (gfx1030/1031/1032) wave32 INT8-KV prompt attention (sdot2 Q.K + fdot2 P.V, one wave per query and KV head).
typedef _Float16 rh2 __attribute__((ext_vector_type(2)));
constexpr int RCH = 32;          // cells per chunk = lanes
constexpr int RKS = HD / 2 + 8;  // staged K row stride in bytes

__device__ __forceinline__ rh2 r2_h2(uint32_t x) { return __builtin_bit_cast(rh2, x); }
__device__ __forceinline__ rh2 r2_codes(uint32_t hi, uint32_t lo, uint32_t sel) {
    const uint32_t y = __builtin_amdgcn_perm(hi, lo, sel) ^ 0x64806480u;
    return r2_h2(y) - rh2{(_Float16) 1152.0f, (_Float16) 1152.0f};
}
__device__ __forceinline__ float r2_dot(uint32_t a, rh2 b, float c) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    return __builtin_amdgcn_fdot2(r2_h2(a), b, c, false);
#else
    __builtin_trap();
#endif
}
__device__ __forceinline__ void r2_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
__device__ __forceinline__ float r2_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float r2_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ int r2_qi16(float v) { return min(max(__float2int_rn(v), -32767), 32767); }
__device__ __forceinline__ int r2_idot(uint32_t a, uint32_t b, int c) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    typedef short rs2 __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_sdot2(__builtin_bit_cast(rs2, a), __builtin_bit_cast(rs2, b), c, false);
#else
    __builtin_trap();
#endif
}
__device__ __forceinline__ int r2_exponent(const float* q) {
    float m = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) m = fmaxf(m, fabsf(q[k]));
    int e;
    frexpf(r2_max(m), &e);
    return e - 15;
}

__global__ void q_to_i16x2_rdna2_kernel(const float* q, int16_t* hi, int16_t* lo) {
    const size_t off = (size_t) blockIdx.x * HD + threadIdx.x * 8;
    const float up = ldexpf(1.0f, -r2_exponent(q + off));
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float x = q[off + k] * up;
        const int a = r2_qi16(x);
        hi[off + k] = (int16_t) a;
        lo[off + k] = (int16_t) __float2int_rn((x - a) * 32768.0f);
    }
}

__global__ void __launch_bounds__(RCH) __attribute__((amdgpu_waves_per_eu(5))) prompt_attn_rdna2_kernel(
    const float* __restrict__ q, const uint32_t* __restrict__ q16, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2, float* __restrict__ attn,
    int cap, const uint32_t* __restrict__ q16lo) {
    __shared__ __align__(16) int8_t kst[RCH * RKS];
    __shared__ __align__(16) uint32_t ps4[4][RCH / 2][G];
    __shared__ __align__(16) uint32_t ps4lo[4][RCH / 2][G];
    __shared__ long long srow[RCH];
    const int qi = blockIdx.x, kvh = blockIdx.y, lane = threadIdx.x;
    const size_t qoff = (size_t) qi * n_kv_heads * G * HD + (size_t) kvh * G * HD;
    q += qoff;
    q16 += qoff / 2;
    q16lo += qoff / 2;
    attn += qoff;
    ids += (size_t) qi * cap;
    const int n = steps[(size_t) qi * kStepCount + kStepWidth];
    float qdh[G], acc[G][8] = {}, lsum[G] = {}, mrun[G];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        qdh[h] = ldexpf(scale_log2, r2_exponent(q + h * HD + lane * 8));
        mrun[h] = -INFINITY;
    }
    const auto row_of = [&](int c) -> long long {
        if (c >= n || ids[c] < 0) return -1;
        const int cell = ids[c];
        const long long page = p.page_table[cell / page_size];
        return page < 0 ? -1 : (page * n_kv_heads + kvh) * page_size + cell % page_size;
    };
    const int grp = lane >> 3;
    long long r = row_of(lane);
    for (int c0 = 0; c0 < n; c0 += RCH) {
        const long long rc = r;
        uint2 ksr = *reinterpret_cast<const uint2*>(p.k_scale + (rc >= 0 ? rc : 0) * 4);
        uint2 vsr = *reinterpret_cast<const uint2*>(p.v_scale + (rc >= 0 ? rc : 0) * 4);
        if (rc < 0) ksr = vsr = make_uint2(0, 0);
        srow[lane] = rc;
        r2_sync();
        const auto load_v = [&](int c) -> uint2 {
            const long long rr = srow[c];
            const uint2 x = *reinterpret_cast<const uint2*>(p.v_q + (rr >= 0 ? rr : 0) * HD + lane * 8);
            return rr >= 0 ? x : make_uint2(0, 0);
        };
        uint2 vn[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) vn[c] = load_v(c);
        const auto stage_k = [&](int hk) {
            uint4 x[8];
            long long rr[8];
            const int off = (lane & 7) * 16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                rr[i] = srow[4 * i + (lane >> 3)];
                x[i] = *reinterpret_cast<const uint4*>(p.k_q + (rr[i] >= 0 ? rr[i] : 0) * HD + hk * (HD / 2) + off);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (rr[i] < 0) x[i] = make_uint4(0, 0, 0, 0);
                uint2* dst = reinterpret_cast<uint2*>(kst + (4 * i + (lane >> 3)) * RKS + off);
                dst[0] = make_uint2(x[i].x, x[i].y);
                dst[1] = make_uint2(x[i].z, x[i].w);
            }
        };
        stage_k(0);
        r = row_of(c0 + RCH + lane);
        r2_sync();
        float sc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) sc[h] = 0.0f;
        const int8_t* kr = kst + lane * RKS;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g == 2) {
                r2_sync();
                stage_k(1);
                r2_sync();
            }
            int ip[G], il[G];
#pragma unroll
            for (int h = 0; h < G; ++h) ip[h] = il[h] = 0;
#pragma unroll 1
            for (int s8 = 0; s8 < 8; ++s8) {
                const int d0 = g * 64 + s8 * 8;
                const uint2 kw = *reinterpret_cast<const uint2*>(kr + d0 % (HD / 2));
                const uint32_t sx = kw.x << 8, sy = kw.y << 8;
                const uint32_t k0 = __builtin_amdgcn_perm(sx, kw.x, 0x08010a00u), k1 = __builtin_amdgcn_perm(sx, kw.x, 0x09030b02u);
                const uint32_t k2 = __builtin_amdgcn_perm(sy, kw.y, 0x08010a00u), k3 = __builtin_amdgcn_perm(sy, kw.y, 0x09030b02u);
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const auto dot = [&](const uint32_t* src, int a) {
                        const uint4 v = *reinterpret_cast<const uint4*>(src + h * (HD / 2) + d0 / 2);
                        a = r2_idot(v.x, k0, a);
                        a = r2_idot(v.y, k1, a);
                        a = r2_idot(v.z, k2, a);
                        return r2_idot(v.w, k3, a);
                    };
                    ip[h] = dot(q16, ip[h]);
                    il[h] = dot(q16lo, il[h]);
                }
            }
            const uint32_t sbi = (g < 2 ? ksr.x : ksr.y) >> (16 * (g & 1));
            const float ksi = __half2float(__ushort_as_half((unsigned short) (sbi & 0xffffu)));
#pragma unroll
            for (int h = 0; h < G; ++h) sc[h] = fmaf(fmaf((float) il[h], 1.0f / 32768.0f, (float) ip[h]), ksi, sc[h]);
        }
        float alpha[G];
        bool rescale = false;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float s = rc >= 0 ? sc[h] * qdh[h] : -INFINITY;
            const float mnew = fmaxf(mrun[h], r2_max(s));
            float a = 1.0f, pr = 0.0f;
            if (mnew != -INFINITY) {
                a = exp2f(mrun[h] - mnew);
                pr = exp2f(s - mnew);
            }
            mrun[h] = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, mnew)));
            lsum[h] = fmaf(lsum[h], a, pr);
            const int at = ((lane >> 1) * G + h) * 2 + (lane & 1);
            const float pk = pr * 1024.0f;
            const uint32_t vw[4] = {vsr.x & 0xffffu, vsr.x >> 16, vsr.y & 0xffffu, vsr.y >> 16};
#pragma unroll
            for (int g4 = 0; g4 < 4; ++g4) {
                const float x = pk * __half2float(__ushort_as_half((unsigned short) vw[g4]));
                const _Float16 hi = (_Float16) x;
                reinterpret_cast<_Float16*>(&ps4[g4][0][0])[at] = hi;
                reinterpret_cast<_Float16*>(&ps4lo[g4][0][0])[at] = (_Float16) (x - (float) hi);
            }
            alpha[h] = a;
            rescale = rescale || a != 1.0f;
        }
        if (rescale) {
#pragma unroll
            for (int h = 0; h < G; ++h)
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[h][k] *= alpha[h];
        }
        r2_sync();
        const auto pv_pair = [&](int j, uint2 a, uint2 b) {
            rh2 v8[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t sel = 0x0c000c00u | (uint32_t) k | ((uint32_t) (4 + k) << 16);
                v8[k] = r2_codes(b.x, a.x, sel);
                v8[4 + k] = r2_codes(b.y, a.y, sel);
            }
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const auto* pl = reinterpret_cast<const uint4*>(part ? &ps4lo[grp][j][0] : &ps4[grp][j][0]);
#pragma unroll
                for (int q4 = 0; q4 < G / 4; ++q4) {
                    const uint4 pq = pl[q4];
                    const uint32_t lw[4] = {pq.x, pq.y, pq.z, pq.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int k = 0; k < 8; ++k) acc[4 * q4 + i][k] = r2_dot(lw[i], v8[k], acc[4 * q4 + i][k]);
                }
            }
        };
#pragma unroll 1
        for (int j = 0; j < RCH / 2; j += 2) {
            const uint2 a0 = vn[0], b0 = vn[1], a1 = vn[2], b1 = vn[3];
            if (j + 2 < RCH / 2) {
#pragma unroll
                for (int c = 0; c < 4; ++c) vn[c] = load_v(2 * j + 4 + c);
            }
            pv_pair(j, a0, b0);
            pv_pair(j + 1, a1, b1);
        }
        r2_sync();
    }
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float l = r2_sum(lsum[h]);
        const float inv = l > 0.0f ? (1.0f / 1024.0f) / l : 0.0f;
        float4* dst = reinterpret_cast<float4*>(attn + h * HD + lane * 8);
        dst[0] = make_float4(acc[h][0] * inv, acc[h][1] * inv, acc[h][2] * inv, acc[h][3] * inv);
        dst[1] = make_float4(acc[h][4] * inv, acc[h][5] * inv, acc[h][6] * inv, acc[h][7] * inv);
    }
}
#endif
}  // namespace
#include "qsa_prompt_attn_decode_split_api.cuh"
#include "qsa_prompt_attn_api.cuh"
}  // namespace strata::kernels
