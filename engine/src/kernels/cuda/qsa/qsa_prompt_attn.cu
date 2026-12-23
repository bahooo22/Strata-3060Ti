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
}  // namespace
#include "qsa_prompt_attn_decode_split_api.cuh"
#include "qsa_prompt_attn_api.cuh"
}  // namespace strata::kernels
