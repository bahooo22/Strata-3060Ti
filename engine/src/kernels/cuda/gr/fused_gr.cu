// gr: see include/strata/kernels/fused_gr.hpp.
// src/kernels/cuda/fused_gr.cu - see include/strata/kernels/fused_gr.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/q4_opt.hpp"
#define STRATA_Q81_FASTMATH_DIV 1   // #3948: the q8_1 tails divide as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
#include "strata/kernels/q8_1_finite.hpp"   // #606: q8_1_ds
#include "strata/core/geometry.hpp"
#include "strata/core/bw_dense_defaults.hpp"
#include "strata/kernels/fused_gr.hpp"
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include "strata/core/sm120_fill_stats.hpp"
#include "strata/kernels/hc_read.hpp"   // STRATA_HC_FAST / STRATA_HC_WIDE: the read in one or two launches
#endif
#include "../../../backends/cuda/dense.hpp"
#include <stdexcept>
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/kqp_parallel.hpp"
#if __has_include("strata/core/kqp_cuda.hpp")
#include "strata/core/kqp_cuda.hpp"
#define STRATA_FUSED_GR_HAS_KQP_CUDA 1
#else
#define STRATA_FUSED_GR_HAS_KQP_CUDA 0
#endif
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "../common/s26_tsum.cuh"

#include <cuda_fp16.h>
#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif
#include <cuda_runtime.h>

#include <atomic>
#include <mutex>
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::kernels {
bool rdna_gr_enabled();
bool rdna_gr_q8_no_cnt();
void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                        unsigned long long* sb = nullptr, int si = 0);
void rdna_gr_init();
void rdna_gr_mark_bad(int dev);
}  // namespace strata::kernels

namespace strata::kernels {
namespace {
#include "gr_single.cuh"
#include "gr_multi.cuh"
#include "gr_v3_read.cuh"
#include "gr_split_staged.cuh"
// The multi read as `variant` (kHcPlain, kHcSplit or kHcStaged): the norm, the down projection in launches of as
// many tokens as fit the card, the up projection; the profile's stamps after the norm and after the down projection.
// kHcPlain is the default read exactly as before (never main's opt-in STRATA_GR_V3 path, which fused_gr_read_multi
// takes first).
#if STRATA_GR_FAST_BUILD
__global__ void __launch_bounds__(THREADS) gr_norm_fast_kernel(GrMulti m);   // below, with the AMD fast path
__global__ void __launch_bounds__(THREADS) gr_up_fast_kernel(GrMulti m);
}  // namespace
static bool gr_fast();
namespace {
#endif
#include "gr_env.cuh"
#include "gr_v70.cuh"
#include "gr_launch_multi.cuh"
#include "gr_fast_kernels.cuh"
#include "gr_q8.cuh"
#include "gr_q8_fast.cuh"
#include "gr_q8_sm70_v2.cuh"
#include "gr_q8_tc.cuh"
#include "gr_q8_q4.cuh"
#include "gr_soa128.cuh"
#include "gr_q8_launch.cuh"
}  // namespace

#if STRATA_GR_FAST_BUILD
int g_gr_fast = -1;   // fused_gr_set_fast (the bench); -1 = STRATA_GR_FAST, else the card's default
static bool gr_fast() {
    static const int env = [] { const char* v = std::getenv("STRATA_GR_FAST"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (g_gr_fast >= 0) return g_gr_fast != 0;
    if (env >= 0) return env != 0;
#if defined(__HIPCC__)
    return true;
#else
    { const char* v = std::getenv("STRATA_SM70_TABLE"); return cur_dev_volta() && v != nullptr && std::atoi(v) != 0; }   // PR 1401: opt-in   // CUDA: on Volta (V100-SXM2: 50.9 -> 46.7 us a read at T 1, bitwise); elsewhere opt-in
#endif
}
#else
int g_gr_fast = -1;
#endif
void fused_gr_set_fast(int on) { g_gr_fast = on; }

// STRATA_GR_V3: the stream-split hyper-connection read (gr_down_v3_kernel / gr_up_v3_kernel).  Another summation order than the default
// read (~1e-7; a greedy tie can flip, so the answers are not byte-identical to 0.2.6's).  0.2.7: ON by default on a compute capability 12.0
// card (RTX 50 / RTX PRO Blackwell: sm120_series.hpp, STRATA_SM120_PERF=0 turns the set off) with more than 13 GiB of memory, discrete;
// measured on the RTX PRO 5000 72 GB with every expert resident: code decode 245.1 -> 248.1 tok/s (+1.2%, identical tokens), a story prompt
// +6.4% (tokens changed, not a claim), held-out document prompt +4.3%, with STRATA_PROMPT_ATTN_IMMA=1 +1.5% decode / +1.6-1.8% prompt together,
// 5 pairs.  NOT a default elsewhere: it measured -3.0% / -5.9% on 2x RTX A4000 (sm_86) and +1.0% / -3.4% on an RTX 3060 (sm_86), and a 12 GB
// sm_120 card (RTX 5070: streams most experts, the read is a small share of its window) is unmeasured.  STRATA_GR_V3=0 / 1 forces it off / on
// on any card; never in a HIP build (gfx12 reports compute capability 12.0 too).  Decided per card, first asked in fused_gr_check (before any
// graph capture).
static bool gr_v3_default_on(int dev) {
#if defined(__HIPCC__)
    (void) dev;
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    if (dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::gr_v3_default(false, p.major, p.minor, p.integrated != 0, (double) p.totalGlobalMem, strata::qwen_defaults_026()) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}


// BW-DENSE STRATA_GR_V3_PF: the v3 read's load-ordering variants, bitwise the kernels without them (gr_v3_screen: 0 differing, T 1-8).
// Bits 0-1 gr_down (1 = the staging's loads of every token in flight together, 2 = weight prefetch), bits 2-3 gr_up (1 = partial sums and
// per-row inputs loaded before use, 2 = weight prefetch), bits 4-5 gr_down rows a warp 2 / 4 (T <= 4).  Measured on the RTX PRO 5000 (cold
// weights, 16 sets, read = down + up): 5 (= down 1, up 1) is 4-8% faster at T 1-8 (T4 26.45 -> 24.90 us); weight prefetch and 2 / 4 rows a
// warp are slower (2 = +17% at T4) and stay off.  Default: 5 on a compute capability 12.0 card, 0 elsewhere (unmeasured there);
// STRATA_GR_V3_PF=0 restores the plain kernels, any value forces that mask.
static int v3_pf_mask() {
    static const int env = [] { const char* e = std::getenv("STRATA_GR_V3_PF"); return e != nullptr ? std::atoi(e) : -1; }();
    if (env >= 0) return env;
#if defined(__HIPCC__)
    return 0;
#else
    static int per_dev[64];   // 0 unknown, else mask + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok ? strata::gr_v3_pf_default(ma, mi) : 0);
    }
    return per_dev[dev] - 1;
#endif
}
static int g_v3_pf_force = -1;   // fused_gr_v3_pf (tests, benchmarks): the mask for every read; -1 = STRATA_GR_V3_PF
// A kernel's dynamic shared memory opt-in (and its carveout) belongs to the DEVICE it is set on, not to the process: a layer split or a tensor-parallel run launches the
// same kernel on several cards, and a process-wide `static const bool once` set it on the first card that got there only.  The second card then launched past the
// 48 KB default and failed ("invalid argument", reported inside a graph capture as "operation failed due to a previous error during capture", 0 tokens).
// `done` is one flag per device; the first launch on each device sets the attributes (under a mutex: two cards' threads may arrive together).
template <class F>
static void set_attr_once_per_device(bool (&done)[64], F&& set) {
    static std::mutex mu;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); set(); return; }
    std::lock_guard<std::mutex> lk(mu);
    if (!done[dev]) {
        set();
        done[dev] = true;
    }
}
template <int K, int PF>
static void gr_down_pf_launch(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    static bool done[64] = {};
    set_attr_once_per_device(done, [] {
        cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, 1, PF>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
        cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, 1, PF>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
    gr_down_v3_kernel<1, K, true, 1, PF><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
}
template <int PF>
static bool gr_down_pf_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (n_tok) {
    case 1: gr_down_pf_launch<1, PF>(m, part, ssg, st); return true;
    case 2: gr_down_pf_launch<2, PF>(m, part, ssg, st); return true;
    case 3: gr_down_pf_launch<3, PF>(m, part, ssg, st); return true;
    case 4: gr_down_pf_launch<4, PF>(m, part, ssg, st); return true;
    case 5: gr_down_pf_launch<5, PF>(m, part, ssg, st); return true;
    case 6: gr_down_pf_launch<6, PF>(m, part, ssg, st); return true;
    case 7: if (kFusedGrMaxT >= 7) { gr_down_pf_launch<7, PF>(m, part, ssg, st); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_down_pf_launch<8, PF>(m, part, ssg, st); return true; } return false;
    default: return false;
    }
}
// the exact-T down kernels of 1..4 tokens with R2V rows a warp (2 or 4: half / a quarter of the blocks, each staging the stream's
// activations once for R2V times the rows; the same dots)
template <int K, int R2V>
static void gr_down_r2_launch(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    gr_down_v3_kernel<1, K, true, R2V><<<dim3(LR / (WARPS * R2V) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
}
// the same with the register-blocked dot phase (RB, STRATA_GR_V3_PF bit 7): its shared memory opt-in is set on first use
template <int K, int R2V>
static void gr_down_rb_launch(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    static bool done[64] = {};
    set_attr_once_per_device(done, [] {
        cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, R2V, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
        cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, R2V, 0, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
    gr_down_v3_kernel<1, K, true, R2V, 0, true><<<dim3(LR / (WARPS * R2V) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
}
template <int R2V>
static bool gr_down_rb_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (n_tok) {
    case 1: gr_down_rb_launch<1, R2V>(m, part, ssg, st); return true;
    case 2: gr_down_rb_launch<2, R2V>(m, part, ssg, st); return true;
    case 3: gr_down_rb_launch<3, R2V>(m, part, ssg, st); return true;
    case 4: gr_down_rb_launch<4, R2V>(m, part, ssg, st); return true;
    case 5: gr_down_rb_launch<5, R2V>(m, part, ssg, st); return true;
    case 6: gr_down_rb_launch<6, R2V>(m, part, ssg, st); return true;
    case 7: if (kFusedGrMaxT >= 7) { gr_down_rb_launch<7, R2V>(m, part, ssg, st); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_down_rb_launch<8, R2V>(m, part, ssg, st); return true; } return false;
    default: return false;
    }
}
template <int R2V>
static bool gr_down_r2_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (n_tok) {
    case 1: gr_down_r2_launch<1, R2V>(m, part, ssg, st); return true;
    case 2: gr_down_r2_launch<2, R2V>(m, part, ssg, st); return true;
    case 3: gr_down_r2_launch<3, R2V>(m, part, ssg, st); return true;
    case 4: gr_down_r2_launch<4, R2V>(m, part, ssg, st); return true;
    default: return false;
    }
}
static bool gr_down_pf_dispatch(int pf, int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (pf & 3) {
    case 1: return gr_down_pf_dispatch_k<1>(n_tok, m, part, ssg, st);
    case 2: return gr_down_pf_dispatch_k<2>(n_tok, m, part, ssg, st);
    case 3: return gr_down_pf_dispatch_k<3>(n_tok, m, part, ssg, st);
    default: return false;
    }
}
template <int PF>
static bool gr_up_pf_dispatch_k(int n_tok, const GrMulti& m, const float* part, const float* ssg, cudaStream_t st) {
#define GR_UP_PF(K) case K: gr_up_v3_kernel<1, K, true, PF><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); return true;
    switch (n_tok) {
    GR_UP_PF(1) GR_UP_PF(2) GR_UP_PF(3) GR_UP_PF(4) GR_UP_PF(5) GR_UP_PF(6)
    case 7: if (kFusedGrMaxT >= 7) { gr_up_v3_kernel<1, 7, true, PF><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_up_v3_kernel<1, 8, true, PF><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); return true; } return false;
    default: return false;
    }
#undef GR_UP_PF
}
static bool gr_up_pf_dispatch(int pf, int n_tok, const GrMulti& m, const float* part, const float* ssg, cudaStream_t st) {
    switch (pf & 3) {
    case 1: return gr_up_pf_dispatch_k<1>(n_tok, m, part, ssg, st);
    case 2: return gr_up_pf_dispatch_k<2>(n_tok, m, part, ssg, st);
    case 3: return gr_up_pf_dispatch_k<3>(n_tok, m, part, ssg, st);
    default: return false;
    }
}

// ================================ SM80+ Native BF16 Tensor Core Hyper-Connection Read v3 (STRATA_HC_BF16TC) ================
// Keeps 100% native BF16 weights (w_down, w_up, w_inject) with ZERO weight quantization while saturating sm_86 HBM:
//   1. gr_down_bf16_tc_native_kernel: fuses norm + down + inject with 64 rows/CTA -> (LR/64 + 1) x (D/512) = 5 x 16 = 80 CTAs
//      (97.6% 1-wave fit on 82-SM RTX 3090, cutting redundant R/w_norm reads 9x -> 5x) + software-pipelined 128-bit uint4 loads
//      into bank-conflict-free 36-dword-strided smem + mma.m16n8k16.
//   2. gr_part_reduce_bf16_kernel: T-block epilogue reducing part[] ONCE (eliminates 128x redundant 133 KB part reads).
//   3. gr_up_bf16_tc_native_kernel: 128 CTAs reading 4 KB lo_bf + software-pipelined 128-bit uint4 w_up -> mma.m16n8k16 +
//      fused R-apply + sigmoid + stream mean + gr_q8_tail (STRATA_QFUSE=1).
// Opt-in via STRATA_HC_BF16TC=1 (default off to preserve bitwise gr_parity).
constexpr int BF_KC = (N % 512 == 0) ? 512 : Q8_KC;
constexpr int BF_NB = BF_KC / 32;
constexpr int BF_CPS = N / BF_KC;
constexpr int BF_NKC = D / BF_KC;
constexpr int BF_RG64 = LR / 64;
constexpr int BF_SW_STRIDE = 36;   // 32 uint32s (64 BF16) + 4 pad -> 16B aligned & gcd(36,32)=4 => 0 bank conflicts

template <int T>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_native_kernel(GrMulti m, float* __restrict__ part,
                                                                         float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    __shared__ alignas(16) uint16_t xs_bf[8][BF_KC];
    __shared__ float red_b[8][BF_NB];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float p_acc[WARPS][8][16];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const FusedGrArgs& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) red_b[k][b] = ss_blk;
        const float xv = r * a.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < BF_NB; ++b) s += red_b[t][b];
        ssg[(size_t) t * BF_NKC + kc] = s;
    }

    if (inj) {
        if (m.a[0].w_inject == nullptr || warp >= HC) return;
        const int r = warp;
        const uint16_t* wr = m.a[0].w_inject + (size_t) r * D + (size_t) kc * BF_KC;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
        for (int b = 0; b < BF_NB; ++b) {
            const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                acc[k] = fmaf(wv, xv, acc[k]);
            }
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
        }
        return;
    }

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;   // 0..3
    const int ld_v = lane & 7;    // 0..7 (8 uint4 = 128 B = 64 BF16)
    constexpr int K_PER_WARP = BF_KC / WARPS;   // 64 BF16 per warp
    const int k_start = warp * K_PER_WARP;
    const uint16_t* w_kc = m.a[0].w_down + (size_t) kc * BF_KC + k_start;

    // Prologue: issue first 16-row tile uint4 loads
    uint4 pref[4];
    {
        const int r_base = rg * 64;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        const int r_base = rg * 64 + tile * 16;
        // Commit prefetched tile into bank-conflict-free s_w[warp]
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();

        // Software-pipeline next tile uint4 DRAM loads while MMA computes current tile
        if (tile < 3) {
            const int next_base = r_base + 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (next_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ko = 0; ko < K_PER_WARP; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
            const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 2 * tig]) : 0u;
            const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 8 + 2 * tig]) : 0u;
            gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
        if (t0 < T) { p_acc[warp][t0][g] = acc[0]; p_acc[warp][t0][8 + g] = acc[2]; }
        if (t1 < T) { p_acc[warp][t1][g] = acc[1]; p_acc[warp][t1][8 + g] = acc[3]; }
        __syncthreads();

        for (int idx = t; idx < T * 16; idx += THREADS) {
            const int tk = idx >> 4;
            const int lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += p_acc[w][tk][lr];
            part[((size_t) tk * BF_NKC + kc) * PR + r_base + lr] = sum;
        }
        if (tile < 3) __syncthreads();
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_part_reduce_bf16_kernel(GrMulti m, const float* __restrict__ part,
                                                                      const float* __restrict__ ssg) {
    const int k = blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float rs_s[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) ss += ssg[(size_t) k * BF_NKC + t * BF_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rs_s[t] = r;
        m.a[k].rs[t] = r;
    }
    __syncthreads();

    for (int r = t; r < PR; r += THREADS) {
        if (r >= LR && m.a[k].w_inject == nullptr) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float pv = 0.0f;
#pragma unroll
            for (int j = 0; j < BF_CPS; ++j) pv += part[((size_t) k * BF_NKC + c * BF_CPS + j) * PR + r];
            sum = fmaf(rs_s[c], pv, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_up_bf16_tc_native_kernel(GrMulti m) {
#if STRATA_GR_Q8_TC_SM80
    __shared__ alignas(16) uint16_t lo_bf[8][LR];
    __shared__ float rsS[T][HC];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float g_out[T][HC][UPM_COLS];
    __shared__ float p1[HC][8][UPM_COLS];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;

    const int c = warp & 3;
    const int kh = warp >> 2;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    const int r_base = c * N + d0;
    const int r0 = r_base + g;
    const int r1 = r0 + 8;

    constexpr int K_HALF = LR / 2;   // 128 BF16 per warp = two 64-BF16 stages
    const int k_warp = kh * K_HALF;

    // Issue stage-0 weight DRAM loads BEFORE loading lo_bf into smem so DRAM & L2 overlap!
    uint4 pref[4];
    {
        const uint16_t* w_stg0 = m.a[0].w_up + (size_t) r_base * LR + k_warp;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_stg0 + (size_t) (ri * 4 + ld_r) * LR);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

    if (t < T * HC) {
        const int k = t / HC, sc = t - k * HC;
        rsS[k][sc] = m.a[k].rs[sc];
    }
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
    }
    __syncthreads();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (stg + 64 < K_HALF) {
            const uint16_t* w_next = m.a[0].w_up + (size_t) r_base * LR + (k_warp + stg + 64);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_next + (size_t) (ri * 4 + ld_r) * LR);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
#pragma unroll
        for (int ko = 0; ko < 64; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const int k = k_warp + stg + ko;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
            const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 2 * tig]) : 0u;
            const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 8 + 2 * tig]) : 0u;
            gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
    }

    if (kh == 1) {
        if (t0 < T) { p1[c][t0][g] = acc[0]; p1[c][t0][8 + g] = acc[2]; }
        if (t1 < T) { p1[c][t1][g] = acc[1]; p1[c][t1][8 + g] = acc[3]; }
    }
    __syncthreads();

    if (kh == 0) {
        const int ts[2] = {t0, t1};
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int tk = ts[s];
            if (tk >= T) continue;
            const FusedGrArgs& a = m.a[tk];
            const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
            const float rs = rsS[tk][c];
            float rv0 = a.R[r0];
            if (a.apply) {
                rv0 = fmaf(a.bo_prev[d0 + g], gw, rv0);
                a.R_out[r0] = rv0;
            }
            g_out[tk][c][g] = (rv0 * a.w_norm[r0] * rs) * sigmoidf_(acc[s] + p1[c][tk][g]);

            float rv1 = a.R[r1];
            if (a.apply) {
                rv1 = fmaf(a.bo_prev[d0 + 8 + g], gw, rv1);
                a.R_out[r1] = rv1;
            }
            g_out[tk][c][8 + g] = (rv1 * a.w_norm[r1] * rs) * sigmoidf_(acc[2 + s] + p1[c][tk][8 + g]);
        }
    }
    __syncthreads();

    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[k][sc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
#else
    (void) m;
#endif
}

static bool hc_bf16tc_native_on() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_HC_BF16TC");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    if (!env_on) return false;
    if ((N % 512) != 0 || (LR % 128) != 0 || (BF_KC / WARPS) != 64) return false;
    if ((size_t) BF_NKC * (size_t) (PR + 1) > (size_t) D) return false;
    return hc_q8_sm80_fast();
#endif
}

// Opt-in 0-ULP PDL + coalesced R/R_out epilogue for BF16TC HC (STRATA_HC_BF16TC_PDL=1).
// Keeps exact v1 grids, exact 2-way K-split, and exact arithmetic order -> 0-ULP bitwise identical to STRATA_HC_BF16TC=1.
static bool hc_bf16tc_pdl_on() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_HC_BF16TC_PDL");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env_on && hc_bf16tc_native_on() && UPM_COLS == 16 && HC == 4;
#endif
}

// Opt-in single-pass NG=4 BF16TC wide HC read for T = 25..32 (STRATA_HC_BF16TC_NG4=1, requires STRATA_HC_BF16TC=1).
static bool hc_bf16tc_ng4_on() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_HC_BF16TC_NG4");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return env_on && hc_bf16tc_native_on();
#endif
}

// Opt-in 0-ULP D09 barrier removal for BF16TC HC (STRATA_HC_BF16TC_FUSE_RED=1, default 0, requires STRATA_HC_BF16TC=1):
// eliminates the separate gr_part_reduce_bf16* kernel launch (80 drain barriers/window) via a spin-free,
// deadlock-free per-rg atomic last-CTA epilogue reading L2-coherent partials (__ldcg) in exact stock order.
static bool hc_bf16tc_fuse_red_on() {
#if defined(__HIPCC__)
    return false;
#else
    const char* v = std::getenv("STRATA_HC_BF16TC_FUSE_RED");
    if (v == nullptr || v[0] != '1' || v[1] != '\0') return false;
    if (!hc_bf16tc_native_on()) return false;
    if ((size_t) BF_NKC * (size_t) (PR + BF_RG64 + 1) > (size_t) D) return false;
    if ((BF_RG64 + 1) > 32 || HC > BF_NB) return false;
    return true;
#endif
}

// Thread-local override for fused_gr_bf16tc_sm120_selftest (-1 = read STRATA_HC_BF16TC_SM120 env).
#if !defined(__HIPCC__)
static thread_local int g_bf16tc_sm120_override = -1;
#endif

// Opt-in 170-SM BF16TC Hyper-Connections (STRATA_HC_BF16TC_SM120, default 0):
// strictly 0-ULP bit-exact (memcmp == 0) to STRATA_HC_BF16TC=1 on q4_lite (N=2048, HC=4, LR=256).
//   =1: stock gr_down_bf16_tc_fuse_red_kernel / wide_fuse_red_kernel down + UP8_BLOCKS (256 CTAs + 4-CTA DSM cluster) up
//   =2: stock gr_down_bf16_tc_fuse_red_kernel / wide_fuse_red_kernel down + UP8_BLOCKS non-cluster 4-warp up fallback
static int hc_bf16tc_sm120_mode() {
#if defined(__HIPCC__)
    return 0;
#else
    if constexpr (N != 2048 || HC != 4 || LR != 256) return 0;
    int mode = g_bf16tc_sm120_override;
    if (mode < 0) {
        const char* v = std::getenv("STRATA_HC_BF16TC_SM120");
        if (v == nullptr || v[0] == '\0') return 0;
        mode = std::atoi(v);
    }
    if (mode < 1 || mode > 2) return 0;
    if (!hc_bf16tc_native_on()) return 0;
    if ((size_t) BF_NKC * (size_t) (PR + BF_RG64 + 1) > (size_t) D) return 0;
    if ((BF_RG64 + 1) > 32 || HC > BF_NB || (UP8_BLOCKS % 4) != 0) return 0;
    return mode;
#endif
}

static bool hc_bf16tc_sm120_on() { return hc_bf16tc_sm120_mode() > 0; }

#if !defined(__HIPCC__)
static std::atomic<unsigned long long> g_hc_bf16tc_sm120_hits{0};
static std::atomic<int> g_hc_bf16tc_sm120_last_mode{0};
static void record_hc_bf16tc_sm120_dispatch(int mode) noexcept {
    static std::atomic<bool> registered{false};
    if (!registered.exchange(true, std::memory_order_relaxed)) {
        std::atexit([]() {
            const unsigned long long h = g_hc_bf16tc_sm120_hits.load(std::memory_order_relaxed);
            if (h > 0) {
                std::fprintf(stderr, "[fused_gr] hc_bf16tc_sm120 dispatch summary: mode=%d hits=%llu\n",
                             g_hc_bf16tc_sm120_last_mode.load(std::memory_order_relaxed), h);
            }
        });
    }
    g_hc_bf16tc_sm120_last_mode.store(mode, std::memory_order_relaxed);
    g_hc_bf16tc_sm120_hits.fetch_add(1, std::memory_order_relaxed);
}
#endif

#if !defined(__HIPCC__)
static unsigned* hc_bf16tc_fuse_done_ptr(cudaStream_t st) {
    static std::mutex mu;
    static unsigned* g_cnt[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(mu);
    if (g_cnt[dev] != nullptr) return g_cnt[dev];
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return nullptr;
    }
    unsigned* p = nullptr;
    constexpr size_t kDoneCntWords = 1024u;   // 32 cache lines (stride 32), covers rg = 0..31
    if (cudaMalloc((void**) &p, kDoneCntWords * sizeof(unsigned)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (cudaMemset(p, 0, kDoneCntWords * sizeof(unsigned)) != cudaSuccess || cudaStreamSynchronize(0) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(p);
        return nullptr;
    }
    g_cnt[dev] = p;
    return p;
}
#endif

template <int T, bool PDL>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_fuse_red_kernel(
    GrMulti m_, float* part_, float* ssg_, unsigned* done_cnt_) {
#if STRATA_GR_Q8_TC_SM80
    __shared__ alignas(16) uint16_t xs_bf[8][BF_KC];
    __shared__ float red_b[8][BF_NB];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float p_acc[WARPS][8][16];
    __shared__ int s_is_last;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    constexpr int K_PER_WARP = BF_KC / WARPS;
    const int k_start = warp * K_PER_WARP;
    const uint16_t* __restrict__ w_kc = m_.a[0].w_down + (size_t) kc * BF_KC + k_start;

    uint4 pref[4];
    if constexpr (PDL) {
        if (!inj) {
            const int r_base = rg * 64;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
        pdl_wait();
    }

    const GrMulti m = m_;
    float* __restrict__ part = part_;
    float* __restrict__ ssg = ssg_;
    unsigned* __restrict__ done_cnt = done_cnt_;
    float* const ssg_rg = ssg + (size_t) rg * (size_t) T * (size_t) BF_NKC;

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const FusedGrArgs& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (lane == 0) red_b[k][b] = ss_blk;
        const float xv = r * a.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (t < T) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < BF_NB; ++b) s += red_b[t][b];
        ssg_rg[(size_t) t * BF_NKC + kc] = s;
    }

    if (inj) {
        if (m.a[0].w_inject == nullptr) {
            if constexpr (PDL) pdl_trigger();
            return;
        }
        if (warp < HC) {
            const int r = warp;
            const uint16_t* wr = m.a[0].w_inject + (size_t) r * D + (size_t) kc * BF_KC;
            float acc[T];
#pragma unroll
            for (int k = 0; k < T; ++k) acc[k] = 0.0f;
            for (int b = 0; b < BF_NB; ++b) {
                const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                    acc[k] = fmaf(wv, xv, acc[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float v = warp_sum(acc[k]);
                if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
            }
        }
    } else {
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int t0 = 2 * tig;
        const int t1 = t0 + 1;

        if constexpr (!PDL) {
            const int r_base = rg * 64;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }

#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int r_base = rg * 64 + tile * 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
            }
            __syncwarp();
            if (tile < 3) {
                const int next_base = r_base + 16;
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (next_base + ri * 4 + ld_r) * D);
                    pref[ri] = ldg_v4(src4 + ld_v);
                }
            }
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ko = 0; ko < K_PER_WARP; ko += 16) {
                const int u0 = (ko >> 1) + tig;
                const uint32_t a0 = s_w[warp][g][u0];
                const uint32_t a1 = s_w[warp][8 + g][u0];
                const uint32_t a2 = s_w[warp][g][u0 + 4];
                const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
                const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 2 * tig]) : 0u;
                const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
            }
            if (t0 < T) { p_acc[warp][t0][g] = acc[0]; p_acc[warp][t0][8 + g] = acc[2]; }
            if (t1 < T) { p_acc[warp][t1][g] = acc[1]; p_acc[warp][t1][8 + g] = acc[3]; }
            __syncthreads();
            for (int idx = t; idx < T * 16; idx += THREADS) {
                const int tk = idx >> 4;
                const int lr = idx & 15;
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) sum += p_acc[w][tk][lr];
                part[((size_t) tk * BF_NKC + kc) * PR + r_base + lr] = sum;
            }
            if (tile < 3) __syncthreads();
        }
    }

    // Flush every thread's global writes to L2 before atomic release; last CTA for this rg reduces in exact order.
    __threadfence();
    __syncthreads();
    if constexpr (PDL) pdl_trigger();
    if (t == 0) {
        const unsigned prev = atomicAdd(&done_cnt[rg * 32], 1u);
        if (prev == (unsigned) (BF_NKC - 1)) {
            atomicExch(&done_cnt[rg * 32], 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;
    __threadfence();

    for (int idx = t; idx < T * HC; idx += THREADS) {
        const int k = idx / HC;
        const int sc = idx - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) {
            ss += __ldcg(&ssg_rg[(size_t) k * BF_NKC + sc * BF_CPS + j]);
        }
        const float rv = rsqrtf(ss / (float) N + m.a[k].eps);
        red_b[k][sc] = rv;
        if (rg == 0) m.a[k].rs[sc] = rv;
    }
    __syncthreads();

    if (!inj) {
        const int r_base = rg * 64;
        for (int idx = t; idx < T * 64; idx += THREADS) {
            const int k = idx >> 6;
            const int lr = idx & 63;
            const int r = r_base + lr;
            float sum = 0.0f;
#pragma unroll
            for (int cs = 0; cs < HC; ++cs) {
                float pv = 0.0f;
#pragma unroll
                for (int j = 0; j < BF_CPS; ++j) {
                    pv += __ldcg(&part[((size_t) k * BF_NKC + cs * BF_CPS + j) * PR + r]);
                }
                sum = fmaf(red_b[k][cs], pv, sum);
            }
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        }
    } else {
        for (int idx = t; idx < T * HC; idx += THREADS) {
            const int k = idx / HC;
            const int ir = idx - k * HC;
            const int r = LR + ir;
            if (m.a[k].w_inject == nullptr) continue;
            float sum = 0.0f;
#pragma unroll
            for (int cs = 0; cs < HC; ++cs) {
                float pv = 0.0f;
#pragma unroll
                for (int j = 0; j < BF_CPS; ++j) {
                    pv += __ldcg(&part[((size_t) k * BF_NKC + cs * BF_CPS + j) * PR + r]);
                }
                sum = fmaf(red_b[k][cs], pv, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }
    }
#else
    (void) m_; (void) part_; (void) ssg_; (void) done_cnt_;
#endif
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_pdl_kernel(GrMulti m_, float* part_, float* ssg_) {
#if STRATA_GR_Q8_TC_SM80
    __shared__ alignas(16) uint16_t xs_bf[8][BF_KC];
    __shared__ float red_b[8][BF_NB];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float p_acc[WARPS][8][16];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    constexpr int K_PER_WARP = BF_KC / WARPS;
    const int k_start = warp * K_PER_WARP;
    const uint16_t* __restrict__ w_kc = m_.a[0].w_down + (size_t) kc * BF_KC + k_start;

    uint4 pref[4];
    if (!inj) {
        const int r_base = rg * 64;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

    pdl_wait();
    const GrMulti m = m_;
    float* __restrict__ part = part_;
    float* __restrict__ ssg = ssg_;

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const FusedGrArgs& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) red_b[k][b] = ss_blk;
        const float xv = r * a.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < BF_NB; ++b) s += red_b[t][b];
        ssg[(size_t) t * BF_NKC + kc] = s;
    }

    if (inj) {
        if (m.a[0].w_inject != nullptr && warp < HC) {
            const int r = warp;
            const uint16_t* wr = m.a[0].w_inject + (size_t) r * D + (size_t) kc * BF_KC;
            float acc[T];
#pragma unroll
            for (int k = 0; k < T; ++k) acc[k] = 0.0f;
            for (int b = 0; b < BF_NB; ++b) {
                const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                    acc[k] = fmaf(wv, xv, acc[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float v = warp_sum(acc[k]);
                if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
            }
        }
        pdl_trigger();
        return;
    }

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        const int r_base = rg * 64 + tile * 16;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (tile < 3) {
            const int next_base = r_base + 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (next_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ko = 0; ko < K_PER_WARP; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
            const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 2 * tig]) : 0u;
            const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 8 + 2 * tig]) : 0u;
            gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
        if (t0 < T) { p_acc[warp][t0][g] = acc[0]; p_acc[warp][t0][8 + g] = acc[2]; }
        if (t1 < T) { p_acc[warp][t1][g] = acc[1]; p_acc[warp][t1][8 + g] = acc[3]; }
        __syncthreads();
        for (int idx = t; idx < T * 16; idx += THREADS) {
            const int tk = idx >> 4;
            const int lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += p_acc[w][tk][lr];
            part[((size_t) tk * BF_NKC + kc) * PR + r_base + lr] = sum;
        }
        if (tile < 3) __syncthreads();
    }
    pdl_trigger();
#else
    (void) m_; (void) part_; (void) ssg_;
#endif
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_part_reduce_bf16_pdl_kernel(GrMulti m_, const float* part_,
                                                                          const float* ssg_) {
#if !defined(__HIPCC__)
    pdl_wait();
    const GrMulti m = m_;
    const float* STRATA_PDL_RESTRICT part = part_;
    const float* STRATA_PDL_RESTRICT ssg = ssg_;
    const int k = blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float rs_s[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) ss += ssg[(size_t) k * BF_NKC + t * BF_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rs_s[t] = r;
        m.a[k].rs[t] = r;
    }
    __syncthreads();
    for (int r = t; r < PR; r += THREADS) {
        if (r >= LR && m.a[k].w_inject == nullptr) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float pv = 0.0f;
#pragma unroll
            for (int j = 0; j < BF_CPS; ++j) pv += part[((size_t) k * BF_NKC + c * BF_CPS + j) * PR + r];
            sum = fmaf(rs_s[c], pv, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    pdl_trigger();
#else
    (void) m_; (void) part_; (void) ssg_;
#endif
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_up_bf16_tc_pdl_kernel(GrMulti m_) {
#if STRATA_GR_Q8_TC_SM80
    __shared__ alignas(16) uint16_t lo_bf[8][LR];
    __shared__ float rsS[T][HC];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float g_out[T][HC][UPM_COLS];
    __shared__ float p1[HC][8][UPM_COLS];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    const int c = warp & 3;
    const int kh = warp >> 2;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    const int r_base = c * N + d0;
    constexpr int K_HALF = LR / 2;
    const int k_warp = kh * K_HALF;

    uint4 pref[4];
    {
        const uint16_t* __restrict__ w_stg0 = m_.a[0].w_up + (size_t) r_base * LR + k_warp;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_stg0 + (size_t) (ri * 4 + ld_r) * LR);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

    pdl_wait();
    const GrMulti m = m_;

    if (t < T * HC) {
        const int k = t / HC, sc = t - k * HC;
        rsS[k][sc] = m.a[k].rs[sc];
    }
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
    }
    __syncthreads();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (stg + 64 < K_HALF) {
            const uint16_t* __restrict__ w_next = m.a[0].w_up + (size_t) r_base * LR + (k_warp + stg + 64);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_next + (size_t) (ri * 4 + ld_r) * LR);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
#pragma unroll
        for (int ko = 0; ko < 64; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const int k = k_warp + stg + ko;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
            const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 2 * tig]) : 0u;
            const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 8 + 2 * tig]) : 0u;
            gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
    }

    if (kh == 1) {
        if (t0 < T) { p1[c][t0][g] = acc[0]; p1[c][t0][8 + g] = acc[2]; }
        if (t1 < T) { p1[c][t1][g] = acc[1]; p1[c][t1][8 + g] = acc[3]; }
    }
    __syncthreads();

    // Stage exact up logit into g_out so all 256 threads can execute 100% coalesced 64B R/R_out/bo_prev/w_norm accesses.
    if (kh == 0) {
        if (t0 < T) {
            g_out[t0][c][g] = acc[0] + p1[c][t0][g];
            g_out[t0][c][8 + g] = acc[2] + p1[c][t0][8 + g];
        }
        if (t1 < T) {
            g_out[t1][c][g] = acc[1] + p1[c][t1][g];
            g_out[t1][c][8 + g] = acc[3] + p1[c][t1][8 + g];
        }
    }
    __syncthreads();

    for (int idx = t; idx < T * HC * UPM_COLS; idx += THREADS) {
        const int col = idx & 15;
        const int sc = (idx >> 4) & 3;
        const int tk = idx >> 6;
        const FusedGrArgs& a = m.a[tk];
        const int rr = sc * N + d0 + col;
        float rv = a.R[rr];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + col], gw, rv);
            a.R_out[rr] = rv;
        }
        g_out[tk][sc][col] = (rv * a.w_norm[rr] * rsS[tk][sc]) * sigmoidf_(g_out[tk][sc][col]);
    }
    __syncthreads();

    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[k][sc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);
    pdl_trigger();
#else
    (void) m_;
#endif
}

#if !defined(__HIPCC__)
// 170-SM BF16TC up kernel (STRATA_HC_BF16TC_SM120=1/2, T=1..8):
// Grid = UP8_BLOCKS = 256 CTAs (8 cols/CTA -> 1.51 waves on 170 SMs), Block = 128 threads (4 warps):
// 2 stream-pairs (c0=0,c1=1 and c0=2,c1=3 -> 16 rows/MMA) x 2 K-halves (128 BF16 each) -> exact 2-way K-split
// order (0-ULP bit-exact to gr_up_bf16_tc_native_kernel!), 8.5-12.1 KiB SMEM, 4-CTA DSM cluster Q8_1 epilogue.
template <int T, bool USE_CLUSTER, bool PDL>
__global__ void __launch_bounds__(128) gr_up_bf16_tc_sm120_kernel(GrMulti m_) {
#if STRATA_GR_Q8_TC_SM80
    if constexpr (N == 2048 && HC == 4 && LR == 256) {
        static_assert(!(N == 2048 && HC == 4 && LR == 256) || (UP8_COLS == 8 && UP8_BLOCKS == 256 && (UP8_BLOCKS % 4) == 0), "sm120 BF16TC up geometry");
        struct Ep {
            float p_kh[2][8][HC][UP8_COLS];    // 2,048 B
            float s_mix[T][UP8_COLS];          // <= 256 B
        };
        union alignas(16) UpSmem {
            alignas(16) uint32_t s_w[4][16][32];   // 8,192 B (4 warps x 16 rows x 64 BF16, XOR-swizzled)
            Ep ep;                                 // <= 2,304 B
        };
        static_assert(sizeof(Ep) <= sizeof(UpSmem::s_w), "sm120 up epilogue exceeds s_w");
        __shared__ alignas(16) uint16_t lo_bf[T][LR];
        __shared__ float rsS[T][HC];
        __shared__ UpSmem u;

        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int d0 = blockIdx.x * UP8_COLS;
        const int pair = warp & 1;
        const int kh = warp >> 1;
        const int c0 = pair * 2;
        const int c1 = c0 + 1;
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int t0 = 2 * tig;
        const int t1 = t0 + 1;
        const int ld_r = lane >> 3;
        const int ld_v = lane & 7;
        constexpr int K_HALF = LR / 2;   // 128 BF16 per warp (two 64-BF16 stages)
        const int k_warp = kh * K_HALF;

        const uint16_t* __restrict__ w_up0 = m_.a[0].w_up;
        const uint16_t* __restrict__ w_c0 = w_up0 + (size_t) (c0 * N + d0) * LR + k_warp;
        const uint16_t* __restrict__ w_c1 = w_up0 + (size_t) (c1 * N + d0) * LR + k_warp;

        // Prefetch stage-0 weights BEFORE pdl_wait() and lo_bf staging.
        uint4 pref[4];
        pref[0] = ldg_v4(reinterpret_cast<const uint4*>(w_c0 + (size_t) (0 + ld_r) * LR) + ld_v);
        pref[1] = ldg_v4(reinterpret_cast<const uint4*>(w_c0 + (size_t) (4 + ld_r) * LR) + ld_v);
        pref[2] = ldg_v4(reinterpret_cast<const uint4*>(w_c1 + (size_t) (0 + ld_r) * LR) + ld_v);
        pref[3] = ldg_v4(reinterpret_cast<const uint4*>(w_c1 + (size_t) (4 + ld_r) * LR) + ld_v);

        if constexpr (PDL) pdl_wait();
        const GrMulti& m = m_;

        if (t < T * HC) {
            const int k = t / HC, sc = t - k * HC;
            rsS[k][sc] = m.a[k].rs[sc];
        }
        for (int i = t; i < T * LR; i += 128) {
            const int k = i >> 8, r = i & 255;
            lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
        }
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int sr = ri * 4 + ld_r;
                const int sv = ld_v ^ (sr & 7);
                *reinterpret_cast<uint4*>(&u.s_w[warp][sr][sv * 4]) = pref[ri];
            }
            __syncwarp();
            if (stg + 64 < K_HALF) {
                const uint16_t* __restrict__ wn0 = w_c0 + (stg + 64);
                const uint16_t* __restrict__ wn1 = w_c1 + (stg + 64);
                pref[0] = ldg_v4(reinterpret_cast<const uint4*>(wn0 + (size_t) (0 + ld_r) * LR) + ld_v);
                pref[1] = ldg_v4(reinterpret_cast<const uint4*>(wn0 + (size_t) (4 + ld_r) * LR) + ld_v);
                pref[2] = ldg_v4(reinterpret_cast<const uint4*>(wn1 + (size_t) (0 + ld_r) * LR) + ld_v);
                pref[3] = ldg_v4(reinterpret_cast<const uint4*>(wn1 + (size_t) (4 + ld_r) * LR) + ld_v);
            }
#pragma unroll
            for (int ko = 0; ko < 64; ko += 16) {
                const int u_vec = ko >> 3;
                const int v0 = (u_vec ^ g) * 4 + tig;
                const int v1 = ((u_vec + 1) ^ g) * 4 + tig;
                const int k = k_warp + stg + ko;
                const uint32_t a0 = u.s_w[warp][g][v0];
                const uint32_t a1 = u.s_w[warp][8 + g][v0];
                const uint32_t a2 = u.s_w[warp][g][v1];
                const uint32_t a3 = u.s_w[warp][8 + g][v1];
                const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 2 * tig]) : 0u;
                const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
            }
            if (stg + 64 < K_HALF) __syncwarp();
        }
        __syncthreads();   // all 4 warps finished reading u.s_w before writing u.ep

        if (t0 < T) { u.ep.p_kh[kh][t0][c0][g] = acc[0]; u.ep.p_kh[kh][t0][c1][g] = acc[2]; }
        if (t1 < T) { u.ep.p_kh[kh][t1][c0][g] = acc[1]; u.ep.p_kh[kh][t1][c1][g] = acc[3]; }
        __syncthreads();

        // Coalesced 1-warp-per-token epilogue (4 streams x 8 cols = 32 lanes, warp-shuffle HC reduction).
        for (int tk = warp; tk < T; tk += 4) {
            const int sc = lane >> 3;
            const int dd = lane & 7;
            const int r_idx = sc * N + d0 + dd;
            const float dot = u.ep.p_kh[0][tk][sc][dd] + u.ep.p_kh[1][tk][sc][dd];
            const FusedGrArgs& a = m.a[tk];
            float rv = a.R[r_idx];
            if (a.apply) {
                const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
                rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
                a.R_out[r_idx] = rv;
            }
            const float g0 = (rv * a.w_norm[r_idx] * rsS[tk][sc]) * sigmoidf_(dot);
            const float g1 = __shfl_down_sync(0xffffffffu, g0, 8);
            const float g2 = __shfl_down_sync(0xffffffffu, g0, 16);
            const float g3 = __shfl_down_sync(0xffffffffu, g0, 24);
            if (sc == 0) {
                float sum = 0.0f;
                sum += g0; sum += g1; sum += g2; sum += g3;
                const float mv = sum / (float) HC;
                a.mixed[d0 + dd] = mv;
                if constexpr (USE_CLUSTER) u.ep.s_mix[tk][dd] = mv;
            }
        }

        if constexpr (PDL) pdl_trigger();
        if constexpr (USE_CLUSTER) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            gr_cl_arrive();
            gr_cl_wait();
            const unsigned rank = gr_cl_rank();
            float xi0 = 0.0f, xi1 = 0.0f;
            if (rank == 0u) {
                const unsigned sr = (unsigned) (lane >> 3);
                const int dd = lane & 7;
                if (warp < T) {
                    const float* pm = (sr == 0u) ? &u.ep.s_mix[warp][0] : gr_cl_map(&u.ep.s_mix[warp][0], sr);
                    xi0 = pm[dd];
                }
                if constexpr (T > 4) {
                    if (warp + 4 < T) {
                        const float* pm = (sr == 0u) ? &u.ep.s_mix[warp + 4][0] : gr_cl_map(&u.ep.s_mix[warp + 4][0], sr);
                        xi1 = pm[dd];
                    }
                }
            }
            gr_cl_arrive();
            gr_cl_wait();
            if (rank == 0u) {
                auto quant_store = [&](int tok_i, float xi) {
                    float amax = fabsf(xi), sum = xi;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    const float d = q8_1_finite(q81_div(amax, 127.0f));
                    const int8_t q = q8_1_quant(xi, d, amax);
                    GrQ81* y = reinterpret_cast<GrQ81*>(m.a[tok_i].q8_mixed) + (d0 / 32);
                    y->qs[lane] = q;
                    if (lane == 0) y->ds = q8_1_ds(d, sum);
                };
                if (warp < T) quant_store(warp, xi0);
                if constexpr (T > 4) {
                    if (warp + 4 < T) quant_store(warp + 4, xi1);
                }
            }
#else
            __trap();   // guarded on host by binaryVersion >= 90 && ptxVersion >= 90
#endif
        } else {
            if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n_4w<4>(m, d0);
        }
    } else {
        (void) m_;
    }
#else
    (void) m_;
#endif
}

template <int T, bool PDL>
static bool hc_bf16tc_sm120_up_cluster_ok() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        cudaLaunchConfig_t probe{};
        cudaLaunchAttribute pat[1];
        pat[0].id = cudaLaunchAttributeClusterDimension;
        pat[0].val.clusterDim.x = 4;
        pat[0].val.clusterDim.y = 1;
        pat[0].val.clusterDim.z = 1;
        probe.gridDim = dim3(UP8_BLOCKS, 1, 1);
        probe.blockDim = dim3(128, 1, 1);
        probe.dynamicSmemBytes = 0;
        probe.attrs = pat;
        probe.numAttrs = 1;
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, gr_up_bf16_tc_sm120_kernel<T, true, PDL>) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, gr_up_bf16_tc_sm120_kernel<T, true, PDL>,
                                                         &probe) == cudaSuccess &&
                          clusters >= 1;
        if (!good) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

template <int T, bool PDL>
static void launch_bf16tc_sm120_up(const GrMulti& m, cudaStream_t st, bool use_cluster) {
    if (use_cluster && m.a[0].q8_mixed != nullptr && (UP8_BLOCKS % 4 == 0) &&
        hc_bf16tc_sm120_up_cluster_ok<T, PDL>()) {
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute at[2];
        int n_attr = 0;
        at[n_attr].id = cudaLaunchAttributeClusterDimension;
        at[n_attr].val.clusterDim.x = 4;
        at[n_attr].val.clusterDim.y = 1;
        at[n_attr].val.clusterDim.z = 1;
        ++n_attr;
        if constexpr (PDL) {
            if (pdl_scope() && pdl_launch_ok((const void*) gr_up_bf16_tc_sm120_kernel<T, true, PDL>, st)) {
                at[n_attr].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                at[n_attr].val.programmaticStreamSerializationAllowed = 1;
                ++n_attr;
            }
        }
        cfg.gridDim = dim3(UP8_BLOCKS, 1, 1);
        cfg.blockDim = dim3(128, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = st;
        cfg.attrs = at;
        cfg.numAttrs = n_attr;
        if (cudaLaunchKernelEx(&cfg, gr_up_bf16_tc_sm120_kernel<T, true, PDL>, m) == cudaSuccess) {
            return;
        }
        (void) cudaGetLastError();
    }
    if constexpr (PDL) {
        launch_pdl(gr_up_bf16_tc_sm120_kernel<T, false, true>, dim3(UP8_BLOCKS), dim3(128), 0, st, m);
    } else {
        gr_up_bf16_tc_sm120_kernel<T, false, false><<<UP8_BLOCKS, 128, 0, st>>>(m);
    }
}
#endif

template <int T>
static void launch_bf16tc_native_t(const GrMulti& m, float* part, float* ssg, cudaStream_t st,
                                   unsigned long long* stamp_buf, int stamp_i0) {
    const bool pdl = hc_bf16tc_pdl_on();
#if !defined(__HIPCC__)
    const int sm120_mode = hc_bf16tc_sm120_mode();
    if (sm120_mode > 0) {
        if (unsigned* done_cnt = hc_bf16tc_fuse_done_ptr(st)) {
            record_hc_bf16tc_sm120_dispatch(sm120_mode);
            const bool use_cl = (sm120_mode == 1);
            const bool sm120_pdl = pdl || pdl_scope();
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            if (sm120_pdl) {
                launch_pdl(gr_down_bf16_tc_fuse_red_kernel<T, true>, dim3(BF_RG64 + 1, BF_NKC), dim3(THREADS),
                           0, st, m, part, ssg, done_cnt);
            } else {
                gr_down_bf16_tc_fuse_red_kernel<T, false><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, 0, st>>>(
                    m, part, ssg, done_cnt);
            }
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if (sm120_pdl) {
                launch_bf16tc_sm120_up<T, true>(m, st, use_cl);
            } else {
                launch_bf16tc_sm120_up<T, false>(m, st, use_cl);
            }
            return;
        }
    }
    if (hc_bf16tc_fuse_red_on()) {
        if (unsigned* done_cnt = hc_bf16tc_fuse_done_ptr(st)) {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            if (pdl) {
                launch_pdl(gr_down_bf16_tc_fuse_red_kernel<T, true>, dim3(BF_RG64 + 1, BF_NKC), dim3(THREADS), 0, st,
                           m, part, ssg, done_cnt);
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                launch_pdl(gr_up_bf16_tc_pdl_kernel<T>, dim3(UPM_BLOCKS), dim3(THREADS), 0, st, m);
            } else {
                gr_down_bf16_tc_fuse_red_kernel<T, false><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, 0, st>>>(
                    m, part, ssg, done_cnt);
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                gr_up_bf16_tc_native_kernel<T><<<UPM_BLOCKS, THREADS, 0, st>>>(m);
            }
            return;
        }
    }
#endif
    if (pdl) {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        launch_pdl(gr_down_bf16_tc_pdl_kernel<T>, dim3(BF_RG64 + 1, BF_NKC), dim3(THREADS), 0, st, m, part, ssg);
        launch_pdl(gr_part_reduce_bf16_pdl_kernel<T>, dim3(T), dim3(THREADS), 0, st, m, part, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        launch_pdl(gr_up_bf16_tc_pdl_kernel<T>, dim3(UPM_BLOCKS), dim3(THREADS), 0, st, m);
        return;
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    gr_down_bf16_tc_native_kernel<T><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, 0, st>>>(m, part, ssg);
    gr_part_reduce_bf16_kernel<T><<<T, THREADS, 0, st>>>(m, part, ssg);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    gr_up_bf16_tc_native_kernel<T><<<UPM_BLOCKS, THREADS, 0, st>>>(m);
}

static void launch_bf16tc_native(const GrMulti& m, float* xn_scratch, cudaStream_t st,
                                 unsigned long long* stamp_buf, int stamp_i0) {
    float* part = xn_scratch;
    float* ssg = xn_scratch + (size_t) m.T * BF_NKC * PR;
    strata::dispatch::kernel(strata::dispatch::kHc, 40, 0, N, LR, m.T);
    switch (m.T) {
        case 1: launch_bf16tc_native_t<1>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 2: launch_bf16tc_native_t<2>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 3: launch_bf16tc_native_t<3>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 4: launch_bf16tc_native_t<4>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 5: launch_bf16tc_native_t<5>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 6: launch_bf16tc_native_t<6>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 7: launch_bf16tc_native_t<7>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        default: launch_bf16tc_native_t<8>(m, part, ssg, st, stamp_buf, stamp_i0); break;
    }
}

#if !defined(__HIPCC__) && defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T >= 16
// Single-pass wide BF16 TC hyper-connection read for T = 9..24 (NG=2,3) and opt-in T = 25..32 (NG=4).
// Compact per-token struct keeps kernel params well under the 4 KiB CUDA launch limit (32 * 80 + 56 = 2616 B).
struct GrTokWide {
    const float* R;
    float* R_out;
    const float* bo_prev;
    const float* inj_prev;
    float* lo;
    float* rs;
    float* inject_out;
    float* mixed;
    uint8_t* q8_mixed;
    int apply;
};
struct GrMultiWide {
    GrTokWide a[32];
    const float* w_norm;
    const uint16_t* w_down;
    const uint16_t* w_up;
    const uint16_t* w_inject;
    unsigned* q8_cnt;
    float eps;
    int T;
};
static_assert(sizeof(GrMultiWide) <= 4096u, "GrMultiWide exceeds 4 KiB CUDA launch parameter limit");

template <int NG>
struct alignas(16) GrDownWideSmem {
    alignas(16) uint16_t xs_bf[NG * 8][BF_KC];
    alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    union {
        float red_b[NG * 8][BF_NB];
        float p_acc[WARPS][8][16];
    } scratch;
};
struct GrDownDummySmem {
    uint4 pad;
};

__device__ __forceinline__ void gr_q8_tail_wide(const GrMultiWide& m, int d0) {
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == 1u;
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c0 = (d0 / 32) * 32;
    for (int k = warp; k < m.T; k += WARPS) {
        const float xi = *reinterpret_cast<const volatile float*>(m.a[k].mixed + c0 + lane);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[k].q8_mixed) + c0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}

template <int NG>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_wide_kernel(GrMultiWide m, float* __restrict__ part,
                                                                       float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int MT = NG * 8;
    constexpr bool kUseDynSmem = sizeof(GrDownWideSmem<NG>) > 48u * 1024u;
    __shared__ typename std::conditional<kUseDynSmem, GrDownDummySmem, GrDownWideSmem<NG>>::type static_sm;
    extern __shared__ __align__(16) uint8_t dyn_sm_raw[];
    GrDownWideSmem<NG>* const sm = kUseDynSmem
        ? reinterpret_cast<GrDownWideSmem<NG>*>(dyn_sm_raw)
        : reinterpret_cast<GrDownWideSmem<NG>*>(&static_sm);
    auto& xs_bf = sm->xs_bf;
    auto& s_w = sm->s_w;
    auto& scratch = sm->scratch;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);
    const int T = m.T;

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const GrTokWide& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) scratch.red_b[k][b] = ss_blk;
        const float xv = r * m.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (rg == 0) {
        for (int k = t; k < T; k += THREADS) {
            float s = 0.0f;
#pragma unroll
            for (int b = 0; b < BF_NB; ++b) s += scratch.red_b[k][b];
            ssg[(size_t) k * BF_NKC + kc] = s;
        }
    }

    if (inj) {
        if (m.w_inject == nullptr || warp >= HC) return;
        const int r = warp;
        const uint16_t* wr = m.w_inject + (size_t) r * D + (size_t) kc * BF_KC;
        float acc[MT];
#pragma unroll
        for (int k = 0; k < MT; ++k) acc[k] = 0.0f;
        for (int b = 0; b < BF_NB; ++b) {
            const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
            for (int k = 0; k < MT; ++k) {
                if (k < T) {
                    const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                    acc[k] = fmaf(wv, xv, acc[k]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < MT; ++k) {
            if (k < T) {
                const float v = warp_sum(acc[k]);
                if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
            }
        }
        return;
    }

    __syncthreads();  // ensure scratch.red_b reads complete before aliasing to scratch.p_acc

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    constexpr int K_PER_WARP = BF_KC / WARPS;
    const int k_start = warp * K_PER_WARP;
    const uint16_t* w_kc = m.w_down + (size_t) kc * BF_KC + k_start;

    uint4 pref[4];
    {
        const int r_base = rg * 64;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        const int r_base = rg * 64 + tile * 16;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (tile < 3) {
            const int next_base = r_base + 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (next_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
        float acc[NG][4];
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
        }
#pragma unroll
        for (int ko = 0; ko < K_PER_WARP; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int tg = ng * 8 + g;
                const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 2 * tig]) : 0u;
                const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            const int base_t = ng * 8;
            if (base_t >= T) break;
            const int nt_g = min(8, T - base_t);
            if (t0 < nt_g) { scratch.p_acc[warp][t0][g] = acc[ng][0]; scratch.p_acc[warp][t0][8 + g] = acc[ng][2]; }
            if (t1 < nt_g) { scratch.p_acc[warp][t1][g] = acc[ng][1]; scratch.p_acc[warp][t1][8 + g] = acc[ng][3]; }
            __syncthreads();
            for (int idx = t; idx < nt_g * 16; idx += THREADS) {
                const int tk = idx >> 4;
                const int lr = idx & 15;
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) sum += scratch.p_acc[w][tk][lr];
                part[((size_t) (base_t + tk) * BF_NKC + kc) * PR + r_base + lr] = sum;
            }
            if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
        }
        if (tile < 3) __syncthreads();
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

__global__ void __launch_bounds__(THREADS) gr_part_reduce_bf16_wide_kernel(GrMultiWide m, const float* __restrict__ part,
                                                                           const float* __restrict__ ssg) {
    const int k = blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float rs_s[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) ss += ssg[(size_t) k * BF_NKC + t * BF_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.eps);
        rs_s[t] = r;
        m.a[k].rs[t] = r;
    }
    __syncthreads();
    for (int r = t; r < PR; r += THREADS) {
        if (r >= LR && m.w_inject == nullptr) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float pv = 0.0f;
#pragma unroll
            for (int j = 0; j < BF_CPS; ++j) pv += part[((size_t) k * BF_NKC + c * BF_CPS + j) * PR + r];
            sum = fmaf(rs_s[c], pv, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
}

template <int NG>
__global__ void __launch_bounds__(THREADS) gr_up_bf16_tc_wide_kernel(GrMultiWide m) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int MT = NG * 8;
    __shared__ alignas(16) uint16_t lo_bf[MT][LR];
    __shared__ float rsS[MT][HC];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float g_out[8][HC][UPM_COLS];
    __shared__ float p1[HC][8][UPM_COLS];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    const int c = warp & 3;
    const int kh = warp >> 2;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    const int r_base = c * N + d0;
    const int r0 = r_base + g;
    const int r1 = r0 + 8;
    const int T = m.T;

    constexpr int K_HALF = LR / 2;
    const int k_warp = kh * K_HALF;

    uint4 pref[4];
    {
        const uint16_t* w_stg0 = m.w_up + (size_t) r_base * LR + k_warp;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_stg0 + (size_t) (ri * 4 + ld_r) * LR);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }
    for (int i = t; i < T * HC; i += THREADS) {
        const int k = i / HC, sc = i - k * HC;
        rsS[k][sc] = m.a[k].rs[sc];
    }
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
    }
    __syncthreads();

    float acc[NG][4];
#pragma unroll
    for (int ng = 0; ng < NG; ++ng) {
        acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
    }

#pragma unroll
    for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (stg + 64 < K_HALF) {
            const uint16_t* w_next = m.w_up + (size_t) r_base * LR + (k_warp + stg + 64);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_next + (size_t) (ri * 4 + ld_r) * LR);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
#pragma unroll
        for (int ko = 0; ko < 64; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const int k = k_warp + stg + ko;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int tg = ng * 8 + g;
                const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 2 * tig]) : 0u;
                const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
            }
        }
    }

#pragma unroll
    for (int ng = 0; ng < NG; ++ng) {
        const int base_t = ng * 8;
        if (base_t >= T) break;
        const int nt_g = min(8, T - base_t);
        if (kh == 1) {
            if (t0 < nt_g) { p1[c][t0][g] = acc[ng][0]; p1[c][t0][8 + g] = acc[ng][2]; }
            if (t1 < nt_g) { p1[c][t1][g] = acc[ng][1]; p1[c][t1][8 + g] = acc[ng][3]; }
        }
        __syncthreads();
        if (kh == 0) {
            const int ts[2] = {t0, t1};
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int lk = ts[s];
                if (lk >= nt_g) continue;
                const int tk = base_t + lk;
                const GrTokWide& a = m.a[tk];
                const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
                const float rs = rsS[tk][c];
                float rv0 = a.R[r0];
                if (a.apply) {
                    rv0 = fmaf(a.bo_prev[d0 + g], gw, rv0);
                    a.R_out[r0] = rv0;
                }
                g_out[lk][c][g] = (rv0 * m.w_norm[r0] * rs) * sigmoidf_(acc[ng][s] + p1[c][lk][g]);

                float rv1 = a.R[r1];
                if (a.apply) {
                    rv1 = fmaf(a.bo_prev[d0 + 8 + g], gw, rv1);
                    a.R_out[r1] = rv1;
                }
                g_out[lk][c][8 + g] = (rv1 * m.w_norm[r1] * rs) * sigmoidf_(acc[ng][2 + s] + p1[c][lk][8 + g]);
            }
        }
        __syncthreads();
        for (int i = t; i < nt_g * UPM_COLS; i += THREADS) {
            const int lk = i / UPM_COLS, col = i - lk * UPM_COLS;
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) sum += g_out[lk][sc][col];
            m.a[base_t + lk].mixed[d0 + col] = sum / (float) HC;
        }
        if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_wide(m, d0);
#else
    (void) m;
#endif
}

template <int NG>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_wide_pdl_kernel(GrMultiWide m_, float* part_, float* ssg_) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int MT = NG * 8;
    constexpr bool kUseDynSmem = sizeof(GrDownWideSmem<NG>) > 48u * 1024u;
    __shared__ typename std::conditional<kUseDynSmem, GrDownDummySmem, GrDownWideSmem<NG>>::type static_sm;
    extern __shared__ __align__(16) uint8_t dyn_sm_raw[];
    GrDownWideSmem<NG>* const sm = kUseDynSmem
        ? reinterpret_cast<GrDownWideSmem<NG>*>(dyn_sm_raw)
        : reinterpret_cast<GrDownWideSmem<NG>*>(&static_sm);
    auto& xs_bf = sm->xs_bf;
    auto& s_w = sm->s_w;
    auto& scratch = sm->scratch;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    constexpr int K_PER_WARP = BF_KC / WARPS;
    const int k_start = warp * K_PER_WARP;
    const uint16_t* __restrict__ w_kc = m_.w_down + (size_t) kc * BF_KC + k_start;

    uint4 pref[4];
    if (!inj) {
        const int r_base = rg * 64;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

    pdl_wait();
    const GrMultiWide m = m_;
    float* __restrict__ part = part_;
    float* __restrict__ ssg = ssg_;
    const int T = m.T;

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const GrTokWide& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) scratch.red_b[k][b] = ss_blk;
        const float xv = r * m.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (rg == 0) {
        for (int k = t; k < T; k += THREADS) {
            float s = 0.0f;
#pragma unroll
            for (int b = 0; b < BF_NB; ++b) s += scratch.red_b[k][b];
            ssg[(size_t) k * BF_NKC + kc] = s;
        }
    }

    if (inj) {
        if (m.w_inject != nullptr && warp < HC) {
            const int r = warp;
            const uint16_t* wr = m.w_inject + (size_t) r * D + (size_t) kc * BF_KC;
            float acc[MT];
#pragma unroll
            for (int k = 0; k < MT; ++k) acc[k] = 0.0f;
            for (int b = 0; b < BF_NB; ++b) {
                const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
                for (int k = 0; k < MT; ++k) {
                    if (k < T) {
                        const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                        acc[k] = fmaf(wv, xv, acc[k]);
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < MT; ++k) {
                if (k < T) {
                    const float v = warp_sum(acc[k]);
                    if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
                }
            }
        }
        pdl_trigger();
        return;
    }

    __syncthreads();

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        const int r_base = rg * 64 + tile * 16;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (tile < 3) {
            const int next_base = r_base + 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (next_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
        float acc[NG][4];
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
        }
#pragma unroll
        for (int ko = 0; ko < K_PER_WARP; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int tg = ng * 8 + g;
                const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 2 * tig]) : 0u;
                const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            const int base_t = ng * 8;
            if (base_t >= T) break;
            const int nt_g = min(8, T - base_t);
            if (t0 < nt_g) { scratch.p_acc[warp][t0][g] = acc[ng][0]; scratch.p_acc[warp][t0][8 + g] = acc[ng][2]; }
            if (t1 < nt_g) { scratch.p_acc[warp][t1][g] = acc[ng][1]; scratch.p_acc[warp][t1][8 + g] = acc[ng][3]; }
            __syncthreads();
            for (int idx = t; idx < nt_g * 16; idx += THREADS) {
                const int tk = idx >> 4;
                const int lr = idx & 15;
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) sum += scratch.p_acc[w][tk][lr];
                part[((size_t) (base_t + tk) * BF_NKC + kc) * PR + r_base + lr] = sum;
            }
            if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
        }
        if (tile < 3) __syncthreads();
    }
    pdl_trigger();
#else
    (void) m_; (void) part_; (void) ssg_;
#endif
}

__global__ void __launch_bounds__(THREADS) gr_part_reduce_bf16_wide_pdl_kernel(GrMultiWide m_, const float* part_,
                                                                               const float* ssg_) {
#if !defined(__HIPCC__)
    pdl_wait();
    const GrMultiWide m = m_;
    const float* STRATA_PDL_RESTRICT part = part_;
    const float* STRATA_PDL_RESTRICT ssg = ssg_;
    const int k = blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float rs_s[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) ss += ssg[(size_t) k * BF_NKC + t * BF_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.eps);
        rs_s[t] = r;
        m.a[k].rs[t] = r;
    }
    __syncthreads();
    for (int r = t; r < PR; r += THREADS) {
        if (r >= LR && m.w_inject == nullptr) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float pv = 0.0f;
#pragma unroll
            for (int j = 0; j < BF_CPS; ++j) pv += part[((size_t) k * BF_NKC + c * BF_CPS + j) * PR + r];
            sum = fmaf(rs_s[c], pv, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    pdl_trigger();
#else
    (void) m_; (void) part_; (void) ssg_;
#endif
}

template <int NG>
__global__ void __launch_bounds__(THREADS) gr_up_bf16_tc_wide_pdl_kernel(GrMultiWide m_) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int MT = NG * 8;
    __shared__ alignas(16) uint16_t lo_bf[MT][LR];
    __shared__ float rsS[MT][HC];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float g_out[8][HC][UPM_COLS];
    __shared__ float p1[HC][8][UPM_COLS];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    const int c = warp & 3;
    const int kh = warp >> 2;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    const int r_base = c * N + d0;
    constexpr int K_HALF = LR / 2;
    const int k_warp = kh * K_HALF;

    uint4 pref[4];
    {
        const uint16_t* __restrict__ w_stg0 = m_.w_up + (size_t) r_base * LR + k_warp;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_stg0 + (size_t) (ri * 4 + ld_r) * LR);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

    pdl_wait();
    const GrMultiWide m = m_;
    const int T = m.T;

    for (int i = t; i < T * HC; i += THREADS) {
        const int k = i / HC, sc = i - k * HC;
        rsS[k][sc] = m.a[k].rs[sc];
    }
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
    }
    __syncthreads();

    float acc[NG][4];
#pragma unroll
    for (int ng = 0; ng < NG; ++ng) {
        acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
    }

#pragma unroll
    for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (stg + 64 < K_HALF) {
            const uint16_t* __restrict__ w_next = m_.w_up + (size_t) r_base * LR + (k_warp + stg + 64);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_next + (size_t) (ri * 4 + ld_r) * LR);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
#pragma unroll
        for (int ko = 0; ko < 64; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const int k = k_warp + stg + ko;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int tg = ng * 8 + g;
                const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 2 * tig]) : 0u;
                const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
            }
        }
    }

#pragma unroll
    for (int ng = 0; ng < NG; ++ng) {
        const int base_t = ng * 8;
        if (base_t >= T) break;
        const int nt_g = min(8, T - base_t);
        if (kh == 1) {
            if (t0 < nt_g) { p1[c][t0][g] = acc[ng][0]; p1[c][t0][8 + g] = acc[ng][2]; }
            if (t1 < nt_g) { p1[c][t1][g] = acc[ng][1]; p1[c][t1][8 + g] = acc[ng][3]; }
        }
        __syncthreads();
        if (kh == 0) {
            if (t0 < nt_g) {
                g_out[t0][c][g] = acc[ng][0] + p1[c][t0][g];
                g_out[t0][c][8 + g] = acc[ng][2] + p1[c][t0][8 + g];
            }
            if (t1 < nt_g) {
                g_out[t1][c][g] = acc[ng][1] + p1[c][t1][g];
                g_out[t1][c][8 + g] = acc[ng][3] + p1[c][t1][8 + g];
            }
        }
        __syncthreads();
        for (int idx = t; idx < nt_g * HC * UPM_COLS; idx += THREADS) {
            const int col = idx & 15;
            const int sc = (idx >> 4) & 3;
            const int lk = idx >> 6;
            const int tk = base_t + lk;
            const GrTokWide& a = m.a[tk];
            const int rr = sc * N + d0 + col;
            float rv = a.R[rr];
            if (a.apply) {
                const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
                rv = fmaf(a.bo_prev[d0 + col], gw, rv);
                a.R_out[rr] = rv;
            }
            g_out[lk][sc][col] = (rv * m.w_norm[rr] * rsS[tk][sc]) * sigmoidf_(g_out[lk][sc][col]);
        }
        __syncthreads();
        for (int i = t; i < nt_g * UPM_COLS; i += THREADS) {
            const int lk = i / UPM_COLS, col = i - lk * UPM_COLS;
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) sum += g_out[lk][sc][col];
            m.a[base_t + lk].mixed[d0 + col] = sum / (float) HC;
        }
        if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_wide(m, d0);
    pdl_trigger();
#else
    (void) m_;
#endif
}

template <int NG, bool PDL>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_wide_fuse_red_kernel(
    GrMultiWide m_, float* part_, float* ssg_, unsigned* done_cnt_) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int MT = NG * 8;
    constexpr bool kUseDynSmem = sizeof(GrDownWideSmem<NG>) > 48u * 1024u;
    __shared__ typename std::conditional<kUseDynSmem, GrDownDummySmem, GrDownWideSmem<NG>>::type static_sm;
    extern __shared__ __align__(16) uint8_t dyn_sm_raw[];
    GrDownWideSmem<NG>* const sm = kUseDynSmem
        ? reinterpret_cast<GrDownWideSmem<NG>*>(dyn_sm_raw)
        : reinterpret_cast<GrDownWideSmem<NG>*>(&static_sm);
    auto& xs_bf = sm->xs_bf;
    auto& s_w = sm->s_w;
    auto& scratch = sm->scratch;
    __shared__ int s_is_last;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    constexpr int K_PER_WARP = BF_KC / WARPS;
    const int k_start = warp * K_PER_WARP;
    const uint16_t* __restrict__ w_kc = m_.w_down + (size_t) kc * BF_KC + k_start;

    uint4 pref[4];
    if constexpr (PDL) {
        if (!inj) {
            const int r_base = rg * 64;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
        pdl_wait();
    }

    const GrMultiWide m = m_;
    float* __restrict__ part = part_;
    float* __restrict__ ssg = ssg_;
    unsigned* __restrict__ done_cnt = done_cnt_;
    const int T = m.T;
    float* const ssg_rg = ssg + (size_t) rg * (size_t) T * (size_t) BF_NKC;

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const GrTokWide& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (lane == 0) scratch.red_b[k][b] = ss_blk;
        const float xv = r * m.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    for (int k = t; k < T; k += THREADS) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < BF_NB; ++b) s += scratch.red_b[k][b];
        ssg_rg[(size_t) k * BF_NKC + kc] = s;
    }

    if (inj) {
        if (m.w_inject == nullptr) {
            if constexpr (PDL) pdl_trigger();
            return;
        }
        if (warp < HC) {
            const int r = warp;
            const uint16_t* wr = m.w_inject + (size_t) r * D + (size_t) kc * BF_KC;
            float acc[MT];
#pragma unroll
            for (int k = 0; k < MT; ++k) acc[k] = 0.0f;
            for (int b = 0; b < BF_NB; ++b) {
                const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
                for (int k = 0; k < MT; ++k) {
                    if (k < T) {
                        const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                        acc[k] = fmaf(wv, xv, acc[k]);
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < MT; ++k) {
                if (k < T) {
                    const float v = warp_sum(acc[k]);
                    if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
                }
            }
        }
    } else {
        __syncthreads();  // ensure scratch.red_b reads complete before aliasing to scratch.p_acc

        const int g = lane >> 2;
        const int tig = lane & 3;
        const int t0 = 2 * tig;
        const int t1 = t0 + 1;

        if constexpr (!PDL) {
            const int r_base = rg * 64;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }

#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int r_base = rg * 64 + tile * 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
            }
            __syncwarp();
            if (tile < 3) {
                const int next_base = r_base + 16;
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (next_base + ri * 4 + ld_r) * D);
                    pref[ri] = ldg_v4(src4 + ld_v);
                }
            }
            float acc[NG][4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
            }
#pragma unroll
            for (int ko = 0; ko < K_PER_WARP; ko += 16) {
                const int u0 = (ko >> 1) + tig;
                const uint32_t a0 = s_w[warp][g][u0];
                const uint32_t a1 = s_w[warp][8 + g][u0];
                const uint32_t a2 = s_w[warp][g][u0 + 4];
                const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
                for (int ng = 0; ng < NG; ++ng) {
                    const int tg = ng * 8 + g;
                    const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 2 * tig]) : 0u;
                    const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 8 + 2 * tig]) : 0u;
                    gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
                }
            }
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int base_t = ng * 8;
                if (base_t >= T) break;
                const int nt_g = min(8, T - base_t);
                if (t0 < nt_g) { scratch.p_acc[warp][t0][g] = acc[ng][0]; scratch.p_acc[warp][t0][8 + g] = acc[ng][2]; }
                if (t1 < nt_g) { scratch.p_acc[warp][t1][g] = acc[ng][1]; scratch.p_acc[warp][t1][8 + g] = acc[ng][3]; }
                __syncthreads();
                for (int idx = t; idx < nt_g * 16; idx += THREADS) {
                    const int tk = idx >> 4;
                    const int lr = idx & 15;
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < WARPS; ++w) sum += scratch.p_acc[w][tk][lr];
                    part[((size_t) (base_t + tk) * BF_NKC + kc) * PR + r_base + lr] = sum;
                }
                if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
            }
            if (tile < 3) __syncthreads();
        }
    }

    __threadfence();
    __syncthreads();
    if constexpr (PDL) pdl_trigger();
    if (t == 0) {
        const unsigned prev = atomicAdd(&done_cnt[rg * 32], 1u);
        if (prev == (unsigned) (BF_NKC - 1)) {
            atomicExch(&done_cnt[rg * 32], 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;
    __threadfence();

    for (int idx = t; idx < T * HC; idx += THREADS) {
        const int k = idx / HC;
        const int sc = idx - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) {
            ss += __ldcg(&ssg_rg[(size_t) k * BF_NKC + sc * BF_CPS + j]);
        }
        const float rv = rsqrtf(ss / (float) N + m.eps);
        scratch.red_b[k][sc] = rv;
        if (rg == 0) m.a[k].rs[sc] = rv;
    }
    __syncthreads();

    if (!inj) {
        const int r_base = rg * 64;
        for (int idx = t; idx < T * 64; idx += THREADS) {
            const int k = idx >> 6;
            const int lr = idx & 63;
            const int r = r_base + lr;
            float sum = 0.0f;
#pragma unroll
            for (int cs = 0; cs < HC; ++cs) {
                float pv = 0.0f;
#pragma unroll
                for (int j = 0; j < BF_CPS; ++j) {
                    pv += __ldcg(&part[((size_t) k * BF_NKC + cs * BF_CPS + j) * PR + r]);
                }
                sum = fmaf(scratch.red_b[k][cs], pv, sum);
            }
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        }
    } else {
        for (int idx = t; idx < T * HC; idx += THREADS) {
            const int k = idx / HC;
            const int ir = idx - k * HC;
            const int r = LR + ir;
            float sum = 0.0f;
#pragma unroll
            for (int cs = 0; cs < HC; ++cs) {
                float pv = 0.0f;
#pragma unroll
                for (int j = 0; j < BF_CPS; ++j) {
                    pv += __ldcg(&part[((size_t) k * BF_NKC + cs * BF_CPS + j) * PR + r]);
                }
                sum = fmaf(scratch.red_b[k][cs], pv, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }
    }
#else
    (void) m_; (void) part_; (void) ssg_; (void) done_cnt_;
#endif
}

template <int NG>
static bool ensure_bf16tc_wide_fuse_red_smem(int dev, bool pdl) {
    constexpr size_t sm_bytes = sizeof(GrDownWideSmem<NG>);
    if constexpr (sm_bytes <= 48u * 1024u) {
        (void) dev; (void) pdl;
        return true;
    } else {
        static std::mutex mu;
        static int ok_dev[64][2] = {};
        if (dev < 0 || dev >= 64) return false;
        const int idx = pdl ? 1 : 0;
        std::lock_guard<std::mutex> lk(mu);
        if (ok_dev[dev][idx] != 0) return ok_dev[dev][idx] > 0;
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int optin = 0;
        bool good = false;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
            optin >= (int) sm_bytes + 1024) {
            cudaError_t err = cudaSuccess;
            if (pdl) {
                err = cudaFuncSetAttribute(gr_down_bf16_tc_wide_fuse_red_kernel<NG, true>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm_bytes);
                if (err == cudaSuccess) {
                    (void) cudaFuncSetAttribute(gr_down_bf16_tc_wide_fuse_red_kernel<NG, true>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                }
            } else {
                err = cudaFuncSetAttribute(gr_down_bf16_tc_wide_fuse_red_kernel<NG, false>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm_bytes);
                if (err == cudaSuccess) {
                    (void) cudaFuncSetAttribute(gr_down_bf16_tc_wide_fuse_red_kernel<NG, false>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                }
            }
            good = (err == cudaSuccess);
        }
        if (!good) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        ok_dev[dev][idx] = good ? 1 : -1;
        return good;
    }
}

template <int NG>
static bool ensure_bf16tc_wide_down_smem(int dev, bool pdl) {
    constexpr size_t sm_bytes = sizeof(GrDownWideSmem<NG>);
    if constexpr (sm_bytes <= 48u * 1024u) {
        (void) dev; (void) pdl;
        return true;
    } else {
        static std::mutex mu;
        static int ok_dev[64][2] = {};   // 0=unknown, 1=ok, -1=fail
        if (dev < 0 || dev >= 64) return false;
        const int idx = pdl ? 1 : 0;
        std::lock_guard<std::mutex> lk(mu);
        if (ok_dev[dev][idx] != 0) return ok_dev[dev][idx] > 0;
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
            optin < (int) sm_bytes + 1024) {
            (void) cudaGetLastError();
            ok_dev[dev][idx] = -1;
            return false;
        }
        cudaError_t err = cudaSuccess;
        if (pdl) {
            err = cudaFuncSetAttribute(gr_down_bf16_tc_wide_pdl_kernel<NG>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm_bytes);
            if (err == cudaSuccess) {
                (void) cudaFuncSetAttribute(gr_down_bf16_tc_wide_pdl_kernel<NG>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
        } else {
            err = cudaFuncSetAttribute(gr_down_bf16_tc_wide_kernel<NG>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm_bytes);
            if (err == cudaSuccess) {
                (void) cudaFuncSetAttribute(gr_down_bf16_tc_wide_kernel<NG>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
        }
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            ok_dev[dev][idx] = -1;
            return false;
        }
        ok_dev[dev][idx] = 1;
        return true;
    }
}

template <int BLOCKS_PER_Q8>
__device__ __forceinline__ void gr_q8_tail_wide_n_4w(const GrMultiWide& m, int d0) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == (unsigned) (BLOCKS_PER_Q8 - 1);
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c0 = (d0 / 32) * 32;
    for (int k = warp; k < m.T; k += 4) {
        const float xi = *reinterpret_cast<const volatile float*>(m.a[k].mixed + c0 + lane);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[k].q8_mixed) + c0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}

// 170-SM BF16TC wide up kernel (STRATA_HC_BF16TC_SM120=1/2, T=9..32, NG=2..4):
// Grid = 256 CTAs (UP8_COLS=8), Block = 128 threads (4 warps), 16.3-24.5 KiB static SMEM (4-6 CTAs/SM!),
// exact 2-way K-split order (0-ULP bit-exact to gr_up_bf16_tc_wide_kernel), single-barrier 4-CTA DSM cluster Q8_1.
template <int NG, bool USE_CLUSTER, bool PDL>
__global__ void __launch_bounds__(128) gr_up_bf16_tc_sm120_wide_kernel(GrMultiWide m_) {
#if STRATA_GR_Q8_TC_SM80
    if constexpr (N == 2048 && HC == 4 && LR == 256) {
        static_assert(!(N == 2048 && HC == 4 && LR == 256) || (UP8_COLS == 8 && UP8_BLOCKS == 256 && (UP8_BLOCKS % 4) == 0), "sm120 BF16TC wide up geometry");
        constexpr int MT = NG * 8;
        struct Ep {
            float p_kh[2][8][HC][UP8_COLS];    // 2,048 B
            float s_mix[MT][UP8_COLS];         // <= 1,024 B (all T <= 32 tokens for single cluster sync)
        };
        union alignas(16) UpSmem {
            alignas(16) uint32_t s_w[4][16][32];   // 8,192 B (XOR-swizzled)
            Ep ep;                                 // <= 3,072 B
        };
        static_assert(sizeof(Ep) <= sizeof(UpSmem::s_w), "sm120 wide up epilogue exceeds s_w");
        __shared__ alignas(16) uint16_t lo_bf[MT][LR];
        __shared__ float rsS[MT][HC];
        __shared__ UpSmem u;

        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int d0 = blockIdx.x * UP8_COLS;
        const int pair = warp & 1;
        const int kh = warp >> 1;
        const int c0 = pair * 2;
        const int c1 = c0 + 1;
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int t0 = 2 * tig;
        const int t1 = t0 + 1;
        const int ld_r = lane >> 3;
        const int ld_v = lane & 7;
        constexpr int K_HALF = LR / 2;
        const int k_warp = kh * K_HALF;

        const uint16_t* __restrict__ w_up0 = m_.w_up;
        const uint16_t* __restrict__ w_c0 = w_up0 + (size_t) (c0 * N + d0) * LR + k_warp;
        const uint16_t* __restrict__ w_c1 = w_up0 + (size_t) (c1 * N + d0) * LR + k_warp;

        uint4 pref[4];
        pref[0] = ldg_v4(reinterpret_cast<const uint4*>(w_c0 + (size_t) (0 + ld_r) * LR) + ld_v);
        pref[1] = ldg_v4(reinterpret_cast<const uint4*>(w_c0 + (size_t) (4 + ld_r) * LR) + ld_v);
        pref[2] = ldg_v4(reinterpret_cast<const uint4*>(w_c1 + (size_t) (0 + ld_r) * LR) + ld_v);
        pref[3] = ldg_v4(reinterpret_cast<const uint4*>(w_c1 + (size_t) (4 + ld_r) * LR) + ld_v);

        if constexpr (PDL) pdl_wait();
        const GrMultiWide& m = m_;
        const int T = m.T;

        for (int i = t; i < T * HC; i += 128) {
            const int k = i / HC, sc = i - k * HC;
            rsS[k][sc] = m.a[k].rs[sc];
        }
        for (int i = t; i < T * LR; i += 128) {
            const int k = i >> 8, r = i & 255;
            lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
        }
        __syncthreads();

        float acc[NG][4];
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
        }

#pragma unroll
        for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int sr = ri * 4 + ld_r;
                const int sv = ld_v ^ (sr & 7);
                *reinterpret_cast<uint4*>(&u.s_w[warp][sr][sv * 4]) = pref[ri];
            }
            __syncwarp();
            if (stg + 64 < K_HALF) {
                const uint16_t* __restrict__ wn0 = w_c0 + (stg + 64);
                const uint16_t* __restrict__ wn1 = w_c1 + (stg + 64);
                pref[0] = ldg_v4(reinterpret_cast<const uint4*>(wn0 + (size_t) (0 + ld_r) * LR) + ld_v);
                pref[1] = ldg_v4(reinterpret_cast<const uint4*>(wn0 + (size_t) (4 + ld_r) * LR) + ld_v);
                pref[2] = ldg_v4(reinterpret_cast<const uint4*>(wn1 + (size_t) (0 + ld_r) * LR) + ld_v);
                pref[3] = ldg_v4(reinterpret_cast<const uint4*>(wn1 + (size_t) (4 + ld_r) * LR) + ld_v);
            }
#pragma unroll
            for (int ko = 0; ko < 64; ko += 16) {
                const int u_vec = ko >> 3;
                const int v0 = (u_vec ^ g) * 4 + tig;
                const int v1 = ((u_vec + 1) ^ g) * 4 + tig;
                const int k = k_warp + stg + ko;
                const uint32_t a0 = u.s_w[warp][g][v0];
                const uint32_t a1 = u.s_w[warp][8 + g][v0];
                const uint32_t a2 = u.s_w[warp][g][v1];
                const uint32_t a3 = u.s_w[warp][8 + g][v1];
#pragma unroll
                for (int ng = 0; ng < NG; ++ng) {
                    const int tg = ng * 8 + g;
                    const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 2 * tig]) : 0u;
                    const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 8 + 2 * tig]) : 0u;
                    gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
                }
            }
            if (stg + 64 < K_HALF) __syncwarp();
        }
        __syncthreads();   // all 4 warps finished reading u.s_w before writing u.ep

#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            const int base_t = ng * 8;
            if (base_t >= T) break;
            const int nt_g = min(8, T - base_t);
            if (t0 < nt_g) { u.ep.p_kh[kh][t0][c0][g] = acc[ng][0]; u.ep.p_kh[kh][t0][c1][g] = acc[ng][2]; }
            if (t1 < nt_g) { u.ep.p_kh[kh][t1][c0][g] = acc[ng][1]; u.ep.p_kh[kh][t1][c1][g] = acc[ng][3]; }
            __syncthreads();
            for (int lk = warp; lk < nt_g; lk += 4) {
                const int tk = base_t + lk;
                const int sc = lane >> 3;
                const int dd = lane & 7;
                const int r_idx = sc * N + d0 + dd;
                const float dot = u.ep.p_kh[0][lk][sc][dd] + u.ep.p_kh[1][lk][sc][dd];
                const GrTokWide& a = m.a[tk];
                float rv = a.R[r_idx];
                if (a.apply) {
                    const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
                    rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
                    a.R_out[r_idx] = rv;
                }
                const float g0 = (rv * m.w_norm[r_idx] * rsS[tk][sc]) * sigmoidf_(dot);
                const float g1 = __shfl_down_sync(0xffffffffu, g0, 8);
                const float g2 = __shfl_down_sync(0xffffffffu, g0, 16);
                const float g3 = __shfl_down_sync(0xffffffffu, g0, 24);
                if (sc == 0) {
                    float sum = 0.0f;
                    sum += g0; sum += g1; sum += g2; sum += g3;
                    const float mv = sum / (float) HC;
                    a.mixed[d0 + dd] = mv;
                    if constexpr (USE_CLUSTER) u.ep.s_mix[tk][dd] = mv;
                }
            }
            if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
        }

        if constexpr (PDL) pdl_trigger();
        if constexpr (USE_CLUSTER) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            gr_cl_arrive();
            gr_cl_wait();
            const unsigned rank = gr_cl_rank();
            float xi[NG * 2];
            if (rank == 0u) {
                const unsigned sr = (unsigned) (lane >> 3);
                const int dd = lane & 7;
#pragma unroll
                for (int ti = 0; ti < NG * 2; ++ti) {
                    const int tk = ti * 4 + warp;
                    if (tk < T) {
                        const float* pm = (sr == 0u) ? &u.ep.s_mix[tk][0] : gr_cl_map(&u.ep.s_mix[tk][0], sr);
                        xi[ti] = pm[dd];
                    }
                }
            }
            gr_cl_arrive();
            gr_cl_wait();
            if (rank == 0u) {
#pragma unroll
                for (int ti = 0; ti < NG * 2; ++ti) {
                    const int tk = ti * 4 + warp;
                    if (tk < T) {
                        const float v = xi[ti];
                        float amax = fabsf(v), sum = v;
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                        const float d = q8_1_finite(q81_div(amax, 127.0f));
                        const int8_t q = q8_1_quant(v, d, amax);
                        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[tk].q8_mixed) + (d0 / 32);
                        y->qs[lane] = q;
                        if (lane == 0) y->ds = q8_1_ds(d, sum);
                    }
                }
            }
#else
            __trap();
#endif
        } else {
            if (m.a[0].q8_mixed != nullptr) gr_q8_tail_wide_n_4w<4>(m, d0);
        }
    } else {
        (void) m_;
    }
#else
    (void) m_;
#endif
}

template <int NG, bool PDL>
static bool hc_bf16tc_sm120_wide_up_cluster_ok() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        cudaLaunchConfig_t probe{};
        cudaLaunchAttribute pat[1];
        pat[0].id = cudaLaunchAttributeClusterDimension;
        pat[0].val.clusterDim.x = 4;
        pat[0].val.clusterDim.y = 1;
        pat[0].val.clusterDim.z = 1;
        probe.gridDim = dim3(UP8_BLOCKS, 1, 1);
        probe.blockDim = dim3(128, 1, 1);
        probe.dynamicSmemBytes = 0;
        probe.attrs = pat;
        probe.numAttrs = 1;
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, gr_up_bf16_tc_sm120_wide_kernel<NG, true, PDL>) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, gr_up_bf16_tc_sm120_wide_kernel<NG, true, PDL>,
                                                         &probe) == cudaSuccess &&
                          clusters >= 1;
        if (!good) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

template <int NG, bool PDL>
static void launch_bf16tc_sm120_wide_up(const GrMultiWide& mw, cudaStream_t st, bool use_cluster) {
    if (use_cluster && mw.a[0].q8_mixed != nullptr && (UP8_BLOCKS % 4 == 0) &&
        hc_bf16tc_sm120_wide_up_cluster_ok<NG, PDL>()) {
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute at[2];
        int n_attr = 0;
        at[n_attr].id = cudaLaunchAttributeClusterDimension;
        at[n_attr].val.clusterDim.x = 4;
        at[n_attr].val.clusterDim.y = 1;
        at[n_attr].val.clusterDim.z = 1;
        ++n_attr;
        if constexpr (PDL) {
            if (pdl_scope() && pdl_launch_ok((const void*) gr_up_bf16_tc_sm120_wide_kernel<NG, true, PDL>, st)) {
                at[n_attr].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                at[n_attr].val.programmaticStreamSerializationAllowed = 1;
                ++n_attr;
            }
        }
        cfg.gridDim = dim3(UP8_BLOCKS, 1, 1);
        cfg.blockDim = dim3(128, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = st;
        cfg.attrs = at;
        cfg.numAttrs = n_attr;
        if (cudaLaunchKernelEx(&cfg, gr_up_bf16_tc_sm120_wide_kernel<NG, true, PDL>, mw) == cudaSuccess) {
            return;
        }
        (void) cudaGetLastError();
    }
    if constexpr (PDL) {
        launch_pdl(gr_up_bf16_tc_sm120_wide_kernel<NG, false, true>, dim3(UP8_BLOCKS), dim3(128), 0, st, mw);
    } else {
        gr_up_bf16_tc_sm120_wide_kernel<NG, false, false><<<UP8_BLOCKS, 128, 0, st>>>(mw);
    }
}

template <int NG>
static bool launch_bf16tc_wide_ng(const GrMultiWide& mw, float* part, float* ssg, cudaStream_t st,
                                  unsigned long long* stamp_buf, int stamp_i0, bool pdl) {
    constexpr size_t dyn_sm = (sizeof(GrDownWideSmem<NG>) > 48u * 1024u) ? sizeof(GrDownWideSmem<NG>) : 0u;
    const int sm120_mode = hc_bf16tc_sm120_mode();
    if (sm120_mode > 0) {
        if (unsigned* done_cnt = hc_bf16tc_fuse_done_ptr(st)) {
            const bool use_cl = (sm120_mode == 1);
            const bool sm120_pdl = pdl || pdl_scope();
            bool smem_ok = true;
            if constexpr (dyn_sm > 0u) {
                int dev = 0;
                if (cudaGetDevice(&dev) != cudaSuccess || !ensure_bf16tc_wide_fuse_red_smem<NG>(dev, sm120_pdl)) {
                    (void) cudaGetLastError();
                    smem_ok = false;
                }
            }
            if (smem_ok) {
                record_hc_bf16tc_sm120_dispatch(sm120_mode);
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
                if (sm120_pdl) {
                    launch_pdl(gr_down_bf16_tc_wide_fuse_red_kernel<NG, true>, dim3(BF_RG64 + 1, BF_NKC),
                               dim3(THREADS), dyn_sm, st, mw, part, ssg, done_cnt);
                } else {
                    gr_down_bf16_tc_wide_fuse_red_kernel<NG, false><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, dyn_sm, st>>>(
                        mw, part, ssg, done_cnt);
                }
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                if (sm120_pdl) {
                    launch_bf16tc_sm120_wide_up<NG, true>(mw, st, use_cl);
                } else {
                    launch_bf16tc_sm120_wide_up<NG, false>(mw, st, use_cl);
                }
                return cudaGetLastError() == cudaSuccess;
            }
        }
    }
    if (hc_bf16tc_fuse_red_on()) {
        if (unsigned* done_cnt = hc_bf16tc_fuse_done_ptr(st)) {
            bool smem_ok = true;
            if constexpr (dyn_sm > 0u) {
                int dev = 0;
                if (cudaGetDevice(&dev) != cudaSuccess || !ensure_bf16tc_wide_fuse_red_smem<NG>(dev, pdl)) {
                    (void) cudaGetLastError();
                    smem_ok = false;
                }
            }
            if (smem_ok) {
                if (pdl) {
                    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
                    launch_pdl(gr_down_bf16_tc_wide_fuse_red_kernel<NG, true>, dim3(BF_RG64 + 1, BF_NKC), dim3(THREADS),
                               dyn_sm, st, mw, part, ssg, done_cnt);
                    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                    launch_pdl(gr_up_bf16_tc_wide_pdl_kernel<NG>, dim3(UPM_BLOCKS), dim3(THREADS), 0, st, mw);
                } else {
                    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
                    gr_down_bf16_tc_wide_fuse_red_kernel<NG, false><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, dyn_sm, st>>>(
                        mw, part, ssg, done_cnt);
                    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                    gr_up_bf16_tc_wide_kernel<NG><<<UPM_BLOCKS, THREADS, 0, st>>>(mw);
                }
                return cudaGetLastError() == cudaSuccess;
            }
        }
    }
    if constexpr (dyn_sm > 0u) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || !ensure_bf16tc_wide_down_smem<NG>(dev, pdl)) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (pdl) {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        launch_pdl(gr_down_bf16_tc_wide_pdl_kernel<NG>, dim3(BF_RG64 + 1, BF_NKC), dim3(THREADS), dyn_sm, st, mw, part, ssg);
        launch_pdl(gr_part_reduce_bf16_wide_pdl_kernel, dim3(mw.T), dim3(THREADS), 0, st, mw, part, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        launch_pdl(gr_up_bf16_tc_wide_pdl_kernel<NG>, dim3(UPM_BLOCKS), dim3(THREADS), 0, st, mw);
    } else {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        gr_down_bf16_tc_wide_kernel<NG><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, dyn_sm, st>>>(mw, part, ssg);
        gr_part_reduce_bf16_wide_kernel<<<mw.T, THREADS, 0, st>>>(mw, part, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        gr_up_bf16_tc_wide_kernel<NG><<<UPM_BLOCKS, THREADS, 0, st>>>(mw);
    }
    return cudaGetLastError() == cudaSuccess;
}

static bool bf16tc_wide_args_ok(const FusedGrArgs* a, int n_tok, const float* xn_scratch) {
    if (n_tok <= kFusedGrMaxT || a == nullptr || xn_scratch == nullptr) return false;
    if (a[0].q8_down != nullptr || a[0].q8_up != nullptr ||
        a[0].s_down != nullptr || a[0].s_up != nullptr ||
        a[0].w_norm == nullptr || a[0].w_down == nullptr || a[0].w_up == nullptr) return false;
    if (a[0].q8_mixed != nullptr && a[0].q8_cnt == nullptr) return false;
    for (int k = 0; k < n_tok; ++k) {
        const FusedGrArgs& x = a[k];
        if (x.R == nullptr || x.lo == nullptr || x.rs == nullptr || x.mixed == nullptr ||
            (x.w_inject != nullptr && x.inject_out == nullptr) ||
            (x.apply && (x.bo_prev == nullptr || x.inj_prev == nullptr || x.R_out == nullptr))) {
            return false;
        }
        if (k > 0 && (x.w_norm != a[0].w_norm || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.eps != a[0].eps ||
            (x.q8_cnt != nullptr && x.q8_cnt != a[0].q8_cnt) ||
            (x.q8_mixed != nullptr) != (a[0].q8_mixed != nullptr))) {
            return false;
        }
    }
    return true;
}

static bool launch_bf16tc_wide(const FusedGrArgs* a, int n_tok, float* xn_scratch, cudaStream_t st,
                               unsigned long long* stamp_buf, int stamp_i0) {
    const int max_t = (STRATA_VERIFY_MAX_T >= 32 && (hc_bf16tc_ng4_on() || hc_bf16tc_sm120_on())) ? 32 : 24;
    if (n_tok > max_t || !bf16tc_wide_args_ok(a, n_tok, xn_scratch)) return false;
    GrMultiWide mw{};
    mw.w_norm = a[0].w_norm;
    mw.w_down = a[0].w_down;
    mw.w_up = a[0].w_up;
    mw.w_inject = a[0].w_inject;
    mw.q8_cnt = a[0].q8_cnt;
    mw.eps = a[0].eps;
    mw.T = n_tok;
    for (int k = 0; k < n_tok; ++k) {
        mw.a[k] = {a[k].R, a[k].R_out, a[k].bo_prev, a[k].inj_prev, a[k].lo, a[k].rs,
                   a[k].inject_out, a[k].mixed, a[k].q8_mixed, a[k].apply ? 1 : 0};
    }
    float* part = xn_scratch;
    float* ssg = xn_scratch + (size_t) n_tok * BF_NKC * PR;
    strata::dispatch::kernel(strata::dispatch::kHc, 40, 0, N, LR, n_tok);
    const bool pdl = hc_bf16tc_pdl_on();
    if (n_tok <= 16) return launch_bf16tc_wide_ng<2>(mw, part, ssg, st, stamp_buf, stamp_i0, pdl);
    if (n_tok <= 24) return launch_bf16tc_wide_ng<3>(mw, part, ssg, st, stamp_buf, stamp_i0, pdl);
#if STRATA_VERIFY_MAX_T >= 32
    return launch_bf16tc_wide_ng<4>(mw, part, ssg, st, stamp_buf, stamp_i0, pdl);
#else
    return false;
#endif
}
#endif

template <bool Pdl>
__global__ void gr_stamp_accum_down_kernel(unsigned long long* buf, int i0, unsigned long long* tmp) {
#if !defined(__HIPCC__)
    if constexpr (Pdl) {
        pdl_trigger();
        pdl_wait();
    }
#endif
    const unsigned long long t0 = tmp[0];
    const unsigned long long t1 = tmp[1];
    if (t0 != 0ull && t1 >= t0) {
        buf[i0 + 1] += (t1 - t0);
    }
    tmp[0] = 0ull;
    tmp[1] = 0ull;
}

static unsigned long long* gr_stamp_tmp_ptr(cudaStream_t st) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return nullptr;
    }
    static std::mutex mu;
    static unsigned long long* ptrs[64] = {};
    std::lock_guard<std::mutex> lk(mu);
    if (ptrs[dev] != nullptr) return ptrs[dev];
    if (st != nullptr) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return nullptr;
        }
    }
    unsigned long long* p = nullptr;
    if (cudaMalloc((void**) &p, 2 * sizeof(unsigned long long)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    (void) cudaMemsetAsync(p, 0, 2 * sizeof(unsigned long long), st);
    ptrs[dev] = p;
    return p;
}

static void gr_stamp_accum_down(unsigned long long* stamp_buf, int stamp_i0, unsigned long long* d_tmp,
                                cudaStream_t st) {
    if (stamp_buf == nullptr || d_tmp == nullptr) return;
#if !defined(__HIPCC__)
    if (pdl_scope()) {
        launch_pdl(gr_stamp_accum_down_kernel<true>, dim3(1), dim3(1), 0, st, stamp_buf, stamp_i0, d_tmp);
        return;
    }
#endif
    gr_stamp_accum_down_kernel<false><<<1, 1, 0, st>>>(stamp_buf, stamp_i0, d_tmp);
}

// One read of at most kFusedGrMaxT tokens: the kernels below are built for that many (the instantiations, the shared
// memory, the by-value launch argument), whatever the window is.
static bool fused_gr_read_multi_slice(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                      unsigned long long* stamp_buf, int stamp_i0) {
    if (n_tok < 1 || n_tok > kFusedGrMaxT || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments\n");
        std::exit(1);
    }
    GrMulti m;
    for (int t = 0; t < n_tok; ++t) {
        m.a[t] = a[t];
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !((x.w_down && x.w_up) || (x.q8_down && x.q8_up)) || !x.lo || !x.rs || !x.mixed || ((x.w_inject || x.q8_inject) && !x.inject_out) ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm || x.q8_down != a[0].q8_down ||
            x.q8_up != a[0].q8_up || x.q8_inject != a[0].q8_inject) {
            std::fprintf(stderr, "fused_gr_read_multi: invalid arguments for token %d\n", t);
            std::exit(1);
        }
    }
    // S26 STRATA_QFUSE: every token needs its q8_1 destination; gr_up_q32_kernel / gr_up_q8_q32_kernel own whole 32-col
    // groups and need no atomic counter buffer (q8_cnt is only used when STRATA_QFUSE_HC_LOCAL=0 or STRATA_HC_REQ8)
#if defined(STRATA_Q4_LITE)
    const bool rdna_q8_nocnt = a[0].q8_down != nullptr && a[0].q8_up != nullptr && rdna_gr_q8_no_cnt();
#if !STRATA_GR_FAST_BUILD
    const bool q32_no_cnt = qfuse_hc_local() &&
                            ((a[0].s_down == nullptr && !rdna_gr_enabled()) ||
                             (rdna_gr_enabled() && rdna_q8_nocnt));
#else
    const bool q32_no_cnt = false;
#endif
#else
#if !STRATA_GR_FAST_BUILD
    const bool q32_no_cnt = qfuse_hc_local() && a[0].s_down == nullptr &&
                            (!rdna_gr_enabled() || (a[0].q8_down != nullptr && a[0].q8_up != nullptr && rdna_gr_q8_no_cnt()));
#else
    const bool q32_no_cnt = false;
#endif
#endif
    bool q8 = a[0].q8_cnt != nullptr || q32_no_cnt;
    for (int t = 0; t < n_tok; ++t) q8 = q8 && a[t].q8_mixed != nullptr;
    if (!q8)
        for (int t = 0; t < n_tok; ++t) m.a[t].q8_mixed = nullptr;
    m.xn = xn_scratch;
    m.T = n_tok;
    cudaStream_t st = (cudaStream_t) stream;
#if !defined(STRATA_Q4_LITE)
    const bool rdna_q8_nocnt = a[0].q8_down != nullptr && a[0].q8_up != nullptr && rdna_gr_q8_no_cnt();
#endif
    if (rdna_gr_enabled() && (!(q8 && a[0].q8_cnt == nullptr) || rdna_q8_nocnt)) {
        rdna_gr_read_multi(m.a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
        const cudaError_t er = cudaGetLastError();
        if (er != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi rdna: %s\n", cudaGetErrorString(er));
            std::exit(1);
        }
        return q8;
    }
    if (a[0].q8_down != nullptr && a[0].q8_up != nullptr) {   // inject: Q8_0 copy, or the BF16 rows
        launch_q8(m, xn_scratch, st, stamp_buf, stamp_i0);   // S23 experiment: STRATA_HC_Q8=1
        const cudaError_t eq = cudaGetLastError();
        if (eq != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi q8: %s\n", cudaGetErrorString(eq));
            std::exit(1);
        }
        return q8;
    }
    if (a[0].s_down == nullptr && a[0].s_up == nullptr && hc_bf16tc_native_on()) {
        if (q8 && a[0].q8_cnt == nullptr) {
            q8 = false;
            for (int t = 0; t < n_tok; ++t) m.a[t].q8_mixed = nullptr;
        }
        launch_bf16tc_native(m, xn_scratch, st, stamp_buf, stamp_i0);
        const cudaError_t eb = cudaGetLastError();
        if (eb != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi bf16tc: %s\n", cudaGetErrorString(eb));
            std::exit(1);
        }
        return q8;
    }
    // the two-kernel read above (another summation order): STRATA_GR_V3=0 / 1, unset = gr_v3_default_on (a 12.0 card with > 13 GiB)
    static const int v3_env = [] { const char* v = std::getenv("STRATA_GR_V3"); return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    static int split3[64] = {};   // per device: 0 = not decided yet, 1 / 2 = column halves S, -1 = does not fit
    int dev3 = 0;
    cudaGetDevice(&dev3);
    const bool v3 = v3_env >= 0 ? v3_env == 1 : gr_v3_default_on(dev3);
    if (v3) {
        if (dev3 >= 0 && dev3 < 64 && split3[dev3] == 0) {
            int optin = 0;
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev3);
            const int limit = optin > 0 ? optin : 48 * 1024;
            const int need1 = (int) (kFusedGrMaxT * N * sizeof(float)), need6 = (int) (6 * N * sizeof(float)),
                      need5 = (int) (5 * N * sizeof(float)), need2 = need1 / 2;
            int split = -1;
            if (need1 <= limit &&
                cudaFuncSetAttribute(gr_down_v3_kernel<1, kFusedGrMaxT, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, need1) == cudaSuccess &&
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 6, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, need6) == cudaSuccess &&
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 5, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, need5) == cudaSuccess) {
                if (kFusedGrMaxT >= 8) {   // the exact 7- and 8-token instantiations (STRATA_GR_R2: rows per warp 1 / 2 / 4)
                    const int need7 = (int) (7 * N * sizeof(float)), need8 = (int) (8 * N * sizeof(float));
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 5, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need5);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 6, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need6);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 7, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 7, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 7, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 8, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 8, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 8, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8);
                }
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 1, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 3, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 5, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 6, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 4, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, kFusedGrMaxT, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                split = 1;
            } else if (need2 <= limit)
                // #375 (kenh0u): the S = 2 split (a 64 KB opt-in card: Turing) disagrees with itself in gr_parity
                // (graph replay vs direct call) - such a card keeps the default read until that split is fixed
                std::fprintf(stderr, "strata: STRATA_GR_V3=1 needs the two-half split on this card, which fails its "
                                     "checks (#375): the default read is used\n");
            cudaGetLastError();   // drop any error the attempts left behind
            split3[dev3] = split;
        }
    }
    const int split = v3 && dev3 >= 0 && dev3 < 64 && a[0].s_down == nullptr && a[0].s_up == nullptr ? split3[dev3] : -1;
    if (split > 0) {   // 2 kernels; scratch = partials + sums of squares
        float* part = xn_scratch;
        float* ssg = xn_scratch + (size_t) n_tok * HC * 2 * PR;   // room for S = 2
        strata::dispatch::kernel(strata::dispatch::kHc, 20 + split, 0, N, LR, n_tok);   // BW-MEASURE: the stream-split (v3) bf16 read; it declines Q8 weights (s_down set)
        const size_t sm = (size_t) n_tok * (N / split) * sizeof(float);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        const int pfm = g_v3_pf_force >= 0 ? g_v3_pf_force : v3_pf_mask();
        if (split == 2) gr_down_v3_kernel<2><<<dim3(LR / WARPS + 1, HC * 2), THREADS, sm, st>>>(m, part, ssg);
        else if ((pfm & 128) != 0 && n_tok >= 5 && gr_down_rb_dispatch_k<2>(n_tok, m, part, ssg, st)) {}
        else if ((pfm & 256) != 0 && gr_down_rb_dispatch_k<4>(n_tok, m, part, ssg, st)) {}
        else if (((pfm >> 4) & 3) == 1 && gr_down_r2_dispatch_k<2>(n_tok, m, part, ssg, st)) {}
        else if (((pfm >> 4) & 3) == 2 && gr_down_r2_dispatch_k<4>(n_tok, m, part, ssg, st)) {}
        else if ((pfm & 3) != 0 && gr_down_pf_dispatch(pfm & 3, n_tok, m, part, ssg, st)) {}
        else if (n_tok == 1) gr_down_v3_kernel<1, 1, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 2) gr_down_v3_kernel<1, 2, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 3) gr_down_v3_kernel<1, 3, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 4) gr_down_v3_kernel<1, 4, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 5 && gr_r2() == 2) gr_down_v3_kernel<1, 5, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 5) gr_down_v3_kernel<1, 5, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 6 && gr_r2() == 2) gr_down_v3_kernel<1, 6, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 6) gr_down_v3_kernel<1, 6, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 2) gr_down_v3_kernel<1, 7, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 4) gr_down_v3_kernel<1, 7, true, 4><<<dim3(LR / (WARPS * 4) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 1) gr_down_v3_kernel<1, 7, true, 1><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 2) gr_down_v3_kernel<1, 8, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 4) gr_down_v3_kernel<1, 8, true, 4><<<dim3(LR / (WARPS * 4) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 1) gr_down_v3_kernel<1, 8, true, 1><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else gr_down_v3_kernel<1, kFusedGrMaxT, false><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
        if (split == 2) gr_up_v3_kernel<2><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (((pfm >> 2) & 3) != 0 && gr_up_pf_dispatch((pfm >> 2) & 3, n_tok, m, part, ssg, st)) {}
        else if (n_tok == 1) gr_up_v3_kernel<1, 1, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 2) gr_up_v3_kernel<1, 2, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 3) gr_up_v3_kernel<1, 3, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 4) gr_up_v3_kernel<1, 4, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 5) gr_up_v3_kernel<1, 5, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 6) gr_up_v3_kernel<1, 6, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() > 0) gr_up_v3_kernel<1, 7, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() > 0) gr_up_v3_kernel<1, 8, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else gr_up_v3_kernel<1, kFusedGrMaxT, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        const cudaError_t e3 = cudaGetLastError();
        if (e3 != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi v3: %s\n", cudaGetErrorString(e3));
            std::exit(1);
        }
        return false;   // the v3 read: no q8_1 (the caller quantizes)
    }
#if defined(STRATA_HIP_GFX906)
    // gfx906, opt-in STRATA_GR_SPLIT=1: the latency-hidden norm/up (STRATA_GR_FAST) with the K-split down (~3% faster
    // per verify window).  Its fixed-order finish sums the K slices in another order than the single-token
    // fused_gr_read, so the multi-token read is then no longer bitwise equal to T single-token calls (gr_parity's
    // contract); off by default for that reason.
    static const bool split_on = std::getenv("STRATA_GR_SPLIT") && std::string(std::getenv("STRATA_GR_SPLIT")) == "1";
    if (split_on && a[0].s_down == nullptr) {   // its K-split down reads bf16 rows (not STRATA_HC_REQ8)
        const bool fast = gr_fast();
        if (fast) gr_norm_fast_kernel<<<n_tok, THREADS, 0, st>>>(m);
        else gr_norm_multi_kernel<<<n_tok, THREADS, 0, st>>>(m);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        gr_down_split_kernel<<<dim3(DOWN_BLOCKS + 1, GS_S), GS_WAVES * 64, (size_t) n_tok * GS_SL * sizeof(float), st>>>(
            m);
        gr_down_finish_kernel<<<(unsigned) ((n_tok * GS_ROWS + 255) / 256), 256, 0, st>>>(m);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
        if (fast) gr_up_fast_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(m);
        else gr_up_multi_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(m);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        return false;   // the gfx906 STRATA_GR_SPLIT read: no q8_1 (the caller quantizes), like the v3 path above
    }
#endif
    // the default read (STRATA_GR_V3 unset): v1, or the bitwise-equal v2 / v3 this card's check accepted
    launch_multi(m, fused_gr_variant(), st, stamp_buf, stamp_i0);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read_multi: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return q8;
}

// The multi read for a window of up to kFusedGrWideT tokens.  Up to kFusedGrMaxT tokens it is the read above untouched
// (the same kernels, the same bits).  A wider window (9..16 rows: the batch groups of a four-card split) is read in
// slices of at most kFusedGrMaxT tokens, in order on the stream.  Every token's outputs are strictly its own (no value
// crosses tokens), so the slices are bitwise the one wide read; the cost is the hyper-connection weights read once per
// slice.  The STRATA_QFUSE counters belong to token 0: each slice's first token carries them (the kernels zero them
// again for the next launch); the profile stamps are the first slice's.
void fused_gr_v3_pf(int mask) { g_v3_pf_force = mask; }
// The bench only: registers, spills, shared memory and resident blocks a multiprocessor of the v3 kernels (T = 4) on the current card, one line each.
void fused_gr_v3_print_resources() {
#if defined(__HIPCC__)
    std::printf("gr_v3 resources: not printed on HIP\n");
    return;
#else
    auto one = [](const char* name, const void* f, size_t dyn) {
        cudaFuncAttributes a;
        int blocks = 0;
        if (cudaFuncGetAttributes(&a, f) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, f, THREADS, dyn) == cudaSuccess)
            std::printf("gr_v3 %-22s regs %3d  local %4zu B  static smem %5zu B  dyn smem %6zu B  blocks/SM %d\n", name, a.numRegs, a.localSizeBytes,
                        a.sharedSizeBytes, dyn, blocks);
        else {
            cudaGetLastError();
            std::printf("gr_v3 %-22s (no attributes)\n", name);
        }
    };
    const size_t sm4 = (size_t) 4 * N * sizeof(float);
    one("down T4 plain", (const void*) gr_down_v3_kernel<1, 4, true, 1, 0>, sm4);
    one("down T4 pf1 (batched)", (const void*) gr_down_v3_kernel<1, 4, true, 1, 1>, sm4);
    one("down T4 pf2 (weights)", (const void*) gr_down_v3_kernel<1, 4, true, 1, 2>, sm4);
    one("down T4 pf3", (const void*) gr_down_v3_kernel<1, 4, true, 1, 3>, sm4);
    one("up T4 plain", (const void*) gr_up_v3_kernel<1, 4, true, 0>, 0);
    one("up T4 pf1 (batched)", (const void*) gr_up_v3_kernel<1, 4, true, 1>, 0);
    one("up T4 pf2 (weights)", (const void*) gr_up_v3_kernel<1, 4, true, 2>, 0);
    one("up T4 pf3", (const void*) gr_up_v3_kernel<1, 4, true, 3>, 0);
#endif
}

#include "gr_wide.cuh"
#include "gr_r97.cuh"
#include "gr_r97_wmma.cuh"


#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && CUDART_VERSION >= 13000
// Down and mid use separate z slices. Up stages one set of weights per pair of slices.
struct GrPair { GrMulti slice[2]; };
static_assert(sizeof(GrPair) + 16 <= 32764);
template <int T, int RPW, bool STREAM_W>
__global__ void __launch_bounds__(THREADS, 2)
gr_down_q8_nospill_kernel_pair16(const __grid_constant__ GrPair group, float* __restrict__ part, float* __restrict__ ssg) {
    static_assert(T == 8);
    const GrMulti& m = group.slice[blockIdx.z];
    part += (size_t) blockIdx.z * T * D;
    ssg += (size_t) blockIdx.z * T * D;
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    auto load_row_q8 = [&](int r_idx, uint32_t* qr, float* dqr) {
        const uint8_t* row = wb + (size_t) (row0 + r_idx) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const uint8_t* blk = row + (4 * s + bl) * Q8B;
            dqr[s] = q8_half(q8_ld16(blk));
            qr[s] = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
        }
    };

    [[maybe_unused]] uint32_t q_pf[STREAM_W ? 1 : Q8_SPB];
    [[maybe_unused]] float dq_pf[STREAM_W ? 1 : Q8_SPB];
    if constexpr (!STREAM_W) {
        static_assert(RPW == 1, "STREAM_W=false reserved for RPW=1 to guarantee STACK:0");
        if (nrows > 0 && !inj_bf16) load_row_q8(0, q_pf, dq_pf);
    }

    {
        float ssp[P];
#pragma unroll
        for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
        static_assert(Q8_KC / 4 <= THREADS, "one staging chunk a thread");
        if (t < Q8_KC / 4) {
            const int col = kc * Q8_KC + 4 * t;
            const float4 g = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
            for (int k0 = 0; k0 < T; k0 += 4) {
                constexpr int C_MAX = 4;
                float4 rr[C_MAX], bb[C_MAX];
                float gwk[C_MAX];
#pragma unroll
                for (int j = 0; j < C_MAX; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        const FusedGrArgs& a = m.a[k];
                        rr[j] = *reinterpret_cast<const float4*>(a.R + col);
                        gwk[j] = 0.0f;
                        if (a.apply) {
                            bb[j] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                            gwk[j] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < C_MAX; ++j) {
                    const int k = k0 + j;
                    if (k < T) {
                        float4 r = rr[j];
                        if (m.a[k].apply) {
                            const float4 b = bb[j];
                            r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                            r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                        }
                        if (rg == 0) ssp[k] = gr_ssp4_locked(r, GR_SSP_X_FIRST && T == 2);
                        *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                    }
                }
            }
        }
        if (rg == 0) {
            const float v = tsum<P>(ssp, lane);
            if (owner) red[warp][tk] = v;
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;

    auto compute_row = [&](int r_idx, const uint32_t* qr, const float* dqr) {
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(qr[s], dqr[s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r_idx;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    };

    if constexpr (!STREAM_W) {
        compute_row(0, q_pf, dq_pf);
    } else {
#pragma unroll 1
        for (int r = 0; r < RPW; ++r) {
            if (r >= nrows) break;
            uint32_t qs[Q8_SPB];
            float dqs[Q8_SPB];
            if (!inj_bf16) load_row_q8(r, qs, dqs);
            compute_row(r, qs, dqs);
        }
    }
}
template <int T>
__global__ void __launch_bounds__(THREADS) gr_mid_q8_tc_q4_fast_kernel_pair16(const __grid_constant__ GrPair group, const float* part, float* ssg) {
    static_assert(T == 8);
    const GrMulti& m = group.slice[blockIdx.z];
    part += (size_t) blockIdx.z * T * D;
    ssg += (size_t) blockIdx.z * T * D;
#if STRATA_GR_Q8_TC_SM80
    pdl_wait();
    pdl_trigger();   // REVIEW-NV S4: wait before trigger
    constexpr int NB_UP = LR / 32;
    __shared__ float rsS[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int k = blockIdx.x;
    float* mid_rs = ssg + (size_t) T * Q8_NKC;
    float* mid_lod = mid_rs + (size_t) T * HC;
    int8_t* mid_loq = reinterpret_cast<int8_t*>(mid_lod + (size_t) T * NB_UP);

    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + t * Q8_CPS + j];
        const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
        rsS[t] = r;
        m.a[k].rs[t] = r;
        mid_rs[k * HC + t] = r;
    }
    __syncthreads();

    if (warp < NB_UP) {
        const int b = warp;
        const int r = b * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[c], p, sum);
        }
        const float x = sum / (float) HC;
        const float xv = x / (1.0f + __expf(-x));
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        mid_loq[(size_t) k * LR + r] = (int8_t) qv;
        if (lane == 0) mid_lod[k * NB_UP + b] = dx;
    }
    if ((m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < HC) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + t];
            sum = fmaf(rsS[c], p, sum);
        }
        m.a[k].inject_out[t] = sum;
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}
template <int T, bool FROM_MID, bool CLUSTER_Q8>
__global__ void __launch_bounds__(2 * THREADS) gr_up_q8_tc_q4_fast_kernel_shared16(const __grid_constant__ GrPair group, const float* part, const float* ssg) {
    static_assert(T == 8 && FROM_MID && CLUSTER_Q8 && THREADS == 256);
    const unsigned z = threadIdx.y;
    const GrMulti& m = group.slice[z];
    part += (size_t) z * T * D;
    ssg += (size_t) z * T * D;
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;                       // 8
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B; // 2176
    constexpr int STREAM_U4 = STREAM_BYTES / 16;         // 136
    union SwMix {
        uint4 w[HC][STREAM_U4];
        float mix[2][T][UP8_COLS];
    };
    // Offset successive token rows by four banks for the four lanes of each MMA group.
    struct Slice {
        alignas(16) int8_t q[T][LR + 16];
        float d[T][NB_UP];
        float rs[T][HC];
        float acc[4][T][HC][UP8_COLS];
    };
    __shared__ Slice slices[2];
    auto& lo_q = slices[z].q;
    auto& lo_d = slices[z].d;
    auto& rsS = slices[z].rs;
    auto& p_acc = slices[z].acc;
    __shared__ alignas(16) SwMix sw;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;

    // 1. Issue async 16-byte GDDR7 weight DMA BEFORE pdl_wait() (hides gr_mid behind weight DMA!).
    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        const int u0 = z * 64 + lhalf * 32 + lane;
        cp_async16(&sw.w[lc][u0], src4 + u0);
        if (u0 + 128 < STREAM_U4) cp_async16(&sw.w[lc][u0 + 128], src4 + u0 + 128);
        cp_async_commit();
    }

    pdl_wait();

    // 2. Load mid_* (or compute for T<=2) in parallel with in-flight cp.async weight DMA.
    if constexpr (FROM_MID) {
        const float* mid_rs = ssg + (size_t) T * Q8_NKC;
        const float* mid_lod = mid_rs + (size_t) T * HC;
        const int8_t* mid_loq = reinterpret_cast<const int8_t*>(mid_lod + (size_t) T * NB_UP);
        if (t < T * HC) rsS[t / HC][t % HC] = mid_rs[t];
        if (t < T * NB_UP) lo_d[t / NB_UP][t % NB_UP] = mid_lod[t];
        for (int i = t; i < (T * LR) / 4; i += THREADS) {
            const int k = i / (LR / 4), r4 = i - k * (LR / 4);
            *reinterpret_cast<uint32_t*>(&lo_q[k][r4 * 4]) =
                *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) k * LR + r4 * 4);
        }
    } else {
        if (t < T * HC) {
            const int k = t / HC, c = t - k * HC;
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
            const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
            rsS[k][c] = r;
            if (blockIdx.x == 0) m.a[k].rs[c] = r;
        }
        __syncthreads();
        for (int kb = warp; kb < T * NB_UP; kb += WARPS) {
            const int k = kb / NB_UP;
            const int b = kb - k * NB_UP;
            const int r = b * 32 + lane;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
                sum = fmaf(rsS[k][c], p, sum);
            }
            const float x = sum / (float) HC;
            const float xv = x / (1.0f + __expf(-x));
            float amax = fabsf(xv);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dx = amax * (1.0f / 127.0f);
            const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
            int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
            qv = max(-127, min(127, qv));
            lo_q[k][r] = (int8_t) qv;
            if (lane == 0) lo_d[k][b] = dx;
        }
        if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
            const int k = t / HC, ir = t - k * HC;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + ir];
                sum = fmaf(rsS[k][c], p, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }
    }
    cp_async_wait0();
    __syncthreads();

    // 3. Unrolled (b_even, b_odd) 32-bit aligned SMEM loads + __funnelshift_r INT8 TC MMA.
    const int pair = warp & 1;
    const int kh = warp >> 1;
    const int c0 = pair * 2;
    const int c1 = c0 + 1;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(sw.w[c0]) + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(sw.w[c1]) + (size_t) g * NB_UP * Q8B;
    const int b0 = kh * 2;
    const int b1 = b0 + 1;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // b0 (even): (b0 * 34) % 4 == 0
    {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b0 * Q8B);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b0 * Q8B);
        const float dw0 = q8_half(p0[0] & 0xffffu);
        const float dw1 = q8_half(p1[0] & 0xffffu);
        const uint32_t a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
        const uint32_t a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
        const uint32_t a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
        const uint32_t a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
        const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b0 * 32 + tig * 4]) : 0u;
        const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b0 * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, bv0, bv1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b0];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b0];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }
    // b1 (odd): (b1 * 34 - 2) % 4 == 0 -> qs are naturally 32-bit aligned (zero funnelshift!)
    {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b1 * Q8B - 2);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b1 * Q8B - 2);
        const float dw0 = q8_half(p0[0] >> 16);
        const float dw1 = q8_half(p1[0] >> 16);
        const uint32_t a0 = p0[1 + tig];
        const uint32_t a2 = p0[5 + tig];
        const uint32_t a1 = p1[1 + tig];
        const uint32_t a3 = p1[5 + tig];
        const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b1 * 32 + tig * 4]) : 0u;
        const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b1 * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, bv0, bv1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b1];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b1];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }

    // A warp writes four pairs of tokens, then a warp reads all four streams for one token.
    p_acc[kh][t0][c0 ^ tig][g] = acc[0]; p_acc[kh][t0][c1 ^ tig][g] = acc[2];
    p_acc[kh][t1][c0 ^ tig][g] = acc[1]; p_acc[kh][t1][c1 ^ tig][g] = acc[3];
    __syncthreads();

    // 4. Epilogue (sw.w is now dead -> sw.mix reuses bytes 0..255 with 0 extra SMEM!)
    if (warp < T) {
        const int tk = warp;
        const int sc = lane >> 3;
        const int dd = lane & 7;
        const int r_idx = sc * N + d0 + dd;
        const int slot = sc ^ (tk >> 1);
        const float dot = (p_acc[0][tk][slot][dd] + p_acc[1][tk][slot][dd]) +
                          (p_acc[2][tk][slot][dd] + p_acc[3][tk][slot][dd]);
        const FusedGrArgs& a = m.a[tk];
        float rv = a.R[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
        const float wn = a.w_norm[r_idx];
        const float g0 = (rv * wn * rsS[tk][sc]) * sigmoidf_(dot);
        const float g1 = __shfl_down_sync(0xffffffffu, g0, 8);
        const float g2 = __shfl_down_sync(0xffffffffu, g0, 16);
        const float g3 = __shfl_down_sync(0xffffffffu, g0, 24);
        if (sc == 0) {
            float sum = 0.0f;
            sum += g0; sum += g1; sum += g2; sum += g3;
            const float mv = sum / (float) HC;
            a.mixed[d0 + dd] = mv;
            sw.mix[z][tk][dd] = mv;
        }
    }

    // 5. Q8_1 epilogue: 4-CTA DSM cluster (zero __threadfence, zero atomics, zero DRAM readback).
    // Trigger next kernel (router or dense proj) AFTER weight DMA + INT8 TC MMAs finish, overlapping
    // its launch + weight prefetch with our DSM cluster sync & Q8_1 store.
    pdl_trigger();
    if constexpr (CLUSTER_Q8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        gr_cl_arrive();
        gr_cl_wait();
        const unsigned rank = gr_cl_rank();
        float xi = 0.0f;
        if (rank == z && warp < T) {
            const unsigned sr = (unsigned) (lane >> 3);
            const int dd = lane & 7;
            const float* pm = (sr == rank) ? &sw.mix[z][warp][0] : gr_cl_map(&sw.mix[z][warp][0], sr);
            xi = pm[dd];
        }
        gr_cl_arrive();
        gr_cl_wait();
        if (rank == z && warp < T) {
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + (d0 / 32);
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
#else
        __trap();   // guarded on host by binaryVersion >= 90 && ptxVersion >= 90
#endif
    } else {
        if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<4>(m, d0);
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

static bool gr_pair16(const FusedGrArgs* a, float* scratch, cudaStream_t st) {
    if constexpr (N != 2048 || HC != 4 || LR != 256 || kFusedGrMaxT != 8) return false;
    constexpr int t = 8;
    if (!a[0].q8_down || !a[0].q8_up || !a[0].q8_cnt ||
        (reinterpret_cast<uintptr_t>(scratch) & 15u) ||
        (reinterpret_cast<uintptr_t>(a[0].q8_up) & 15u) ||
        hc_q8_tc_mode() != 1 || hc_q8_fast_mode() != 0 || fused_gr_hc_soa128_enabled() ||
        hc_q8_up_fast_mode() != 1 || !hc_q8_up_fast_sm80_ok() || !hc_q8_up_fast_cluster_ok<t, true>())
        return false;
    const char* ns = std::getenv("STRATA_GR_DOWN_NOSPILL");
    if (!ns || ns[0] != '1' || std::getenv("STRATA_GR_DOWN_RPW")) return false;
    GrPair args{};
    for (int z = 0; z < 2; ++z) {
        auto& m = args.slice[z];
        m.T = t; m.xn = scratch + (size_t) z * t * D;
        for (int k = 0; k < t; ++k) {
            auto& x = m.a[k];
            x = a[t * z + k];
            if (!x.R || !x.w_norm || !x.lo || !x.rs || !x.mixed || !x.q8_mixed ||
                (x.apply && (!x.R_out || !x.inj_prev || !x.bo_prev)) ||
                ((x.w_inject || x.q8_inject) && !x.inject_out) ||
                x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm ||
                x.q8_down != a[0].q8_down || x.q8_up != a[0].q8_up ||
                x.q8_inject != a[0].q8_inject || x.w_down != a[0].w_down || x.w_up != a[0].w_up) return false;
        }
        m.a[0].q8_cnt = a[0].q8_cnt;
    }
    float* ssg = scratch + (size_t) t * Q8_NKC * PR;
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute attrs[2]{};
    cfg.gridDim = dim3(UP8_BLOCKS);
    cfg.blockDim = dim3(THREADS, 2);
    cfg.stream = st;
    cfg.attrs = attrs;
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = 4;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    cfg.numAttrs = 1;
    auto up = gr_up_q8_tc_q4_fast_kernel_shared16<t, true, true>;
    if (pdl_scope() && pdl_launch_ok((const void*) up, st)) {
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        ++cfg.numAttrs;
    }
    gr_down_q8_nospill_kernel_pair16<t, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC, 2), THREADS, 0, st>>>(args, scratch, ssg);
    gr_mid_q8_tc_q4_fast_kernel_pair16<t><<<dim3(t, 1, 2), THREADS, 0, st>>>(args, scratch, ssg);
    if (cudaGetLastError() != cudaSuccess || cudaLaunchKernelEx(&cfg, up, args, scratch, ssg) != cudaSuccess)
        throw std::runtime_error("GR paired launch failed after residual update");
    return true;
}
#endif

bool gr_pair_image(int device) {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && CUDART_VERSION >= 13000
    int current=-1,cluster=0;
    if(cudaGetDevice(&current)!=cudaSuccess || device!=current ||
       cudaDeviceGetAttribute(&cluster,cudaDevAttrClusterLaunch,device)!=cudaSuccess || !cluster)return false;
    auto supports=[](auto kernel,int threads) {
        cudaFuncAttributes a{};
        if(cudaFuncGetAttributes(&a,kernel)!=cudaSuccess){(void)cudaGetLastError();return false;}
        return a.binaryVersion==120 && a.maxThreadsPerBlock>=threads;
    };
    return supports(gr_down_q8_nospill_kernel_pair16<8,2,true>,THREADS) &&
           supports(gr_mid_q8_tc_q4_fast_kernel_pair16<8>,THREADS) &&
           supports(gr_up_q8_tc_q4_fast_kernel_shared16<8,true,true>,2*THREADS);
#else
    (void)device;
    return false;
#endif
}

bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                         int stamp_i0) {
    return fused_gr_read_planned({},a,n_tok,xn_scratch,stream,stamp_buf,stamp_i0);
}

bool fused_gr_read_planned(cuda_provider::GrSchedule schedule,const FusedGrArgs* a,int n_tok,
                          float* xn_scratch,void* stream,unsigned long long* stamp_buf,int stamp_i0) {
    (void)schedule;
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    // the same bits in fewer launches (hc_read.cu); off unless STRATA_HC_FAST / STRATA_HC_WIDE is set, and not under the stage profiler
    if (stamp_buf == nullptr && a != nullptr) {
        bool q8_hc = false;
        if (a[0].q8_down != nullptr && hc_q8_tc_mode() == 1 && !fused_gr_hc_soa128_enabled() && hc_read_q8(a, n_tok, xn_scratch, stream, &q8_hc)) {
            strata::core::sm120_fill::hit(n_tok <= 8 ? strata::core::sm120_fill::kHcFast : strata::core::sm120_fill::kHcWide);
            return q8_hc;
        }
    }
#endif
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (n_tok >= strata::core::r9700_q4_dense_wmma_min_t() && n_tok <= kFusedGrWideT && a != nullptr && xn_scratch != nullptr &&
        (strata::core::r9700_q4_hc_wmma() || strata::core::r9700_q4_hc_fp16x2())) {
        if (n_tok <= 32) {
            bool q8_r97 = false;
            if (fused_gr_q8_r97_coop(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;
        } else {
            bool all_ok = true, all_q8 = true;
            for (int t0 = 0; t0 < n_tok && all_ok; t0 += 32) {
                const int nt = (n_tok - t0 > 32) ? 32 : (n_tok - t0);
                bool q8_s = false;
                all_ok = fused_gr_q8_r97_coop(a + t0, nt, xn_scratch + (size_t) t0 * HC * N, stream,
                                              (t0 == 0) ? stamp_buf : nullptr, stamp_i0, &q8_s);
                all_q8 = all_q8 && q8_s;
            }
            if (all_ok) return all_q8;
        }
        if (n_tok <= 16) {
            bool q8_r97 = false;
            if (fused_gr_q8_r97_wmma(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;
        } else {
            bool all_ok = true, all_q8 = true;
            for (int t0 = 0; t0 < n_tok && all_ok; t0 += 16) {
                const int nt = (n_tok - t0 > 16) ? 16 : (n_tok - t0);
                bool q8_s = false;
                all_ok = fused_gr_q8_r97_wmma(a + t0, nt, xn_scratch + (size_t) t0 * HC * N, stream,
                                              (t0 == 0) ? stamp_buf : nullptr, stamp_i0, &q8_s);
                all_q8 = all_q8 && q8_s;
            }
            if (all_ok) return all_q8;
        }
    }
    if (n_tok >= 1 && n_tok <= kFusedGrWideT && a != nullptr && (strata::core::r9700_q4_hc_r97() || strata::core::kqp_amd_dec())) {
        if (n_tok <= 32) {
            bool q8_r97 = false;
            if (fused_gr_q8_r97_coop_exact(a, n_tok, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;
        } else if (strata::core::kqp_r9700_active()) {
            bool all_ok = true, all_q8 = true;
            for (int t0 = 0; t0 < n_tok && all_ok; t0 += 32) {
                const int nt = (n_tok - t0 > 32) ? 32 : (n_tok - t0);
                bool q8_s = false;
                all_ok = fused_gr_q8_r97_coop_exact(a + t0, nt, stream, (t0 == 0) ? stamp_buf : nullptr, stamp_i0, &q8_s);
                all_q8 = all_q8 && q8_s;
            }
            if (all_ok) return all_q8;
        }
        if (n_tok <= 16) {
            bool q8_r97 = false;
            if (fused_gr_q8_r97_exact(a, n_tok, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;
        } else {
            bool q8_r97 = false;
            if (strata::core::kqp_amd_active() && fused_gr_q8_r97_exact_wide(a, n_tok, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;   // the wide launch is the KQP AMD switch's; off: the 16-token slices of 0.2.33
            bool all_ok = true, all_q8 = true;
            for (int t0 = 0; t0 < n_tok && all_ok; t0 += 16) {
                const int nt = (n_tok - t0 > 16) ? 16 : (n_tok - t0);
                bool q8_s = false;
                all_ok = fused_gr_q8_r97_exact(a + t0, nt, stream, (t0 == 0) ? stamp_buf : nullptr, stamp_i0, &q8_s);
                all_q8 = all_q8 && q8_s;
            }
            if (all_ok) return all_q8;
        }
    }
#endif
#if defined(__HIPCC__)
    if (n_tok >= strata::core::r9700_q4_hc_wide_min_t() && n_tok <= kFusedGrWideT &&
        a != nullptr && xn_scratch != nullptr && strata::core::r9700_q4_hc_wide()) {
        bool q8_r97 = false;
        if (fused_gr_q8_wide(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8_r97)) return q8_r97;
    }
#endif
    if (n_tok <= kFusedGrMaxT) return fused_gr_read_multi_slice(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    if (n_tok > kFusedGrWideT || a == nullptr || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments (%d tokens)\n", n_tok);
        std::exit(1);
    }
#if !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    // CUDA EXACT mode (STRATA_KQP_PARALLEL=1 exact or STRATA_KQP_CUDA=1 exact):
    // Use fused_gr_q8_wide_exact_cuda (0.000000 ULP vs T<=8 gr_down_q8_fast_kernel + gr_up_q8_tc_kernel,
    // loading q8_up once for all T=9..128 tokens) and fall back to exact 8-token slices if unsupported.
    const bool cuda_kqp_exact = strata::core::kqp_parallel_exact()
#if STRATA_FUSED_GR_HAS_KQP_CUDA
                                || strata::core::kqp_cuda_active()
#endif
        ;
    if (cuda_kqp_exact) {
        bool q8_ex = false;
        if (fused_gr_q8_wide_exact_cuda(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8_ex)) return q8_ex;
    }
#else
    const bool cuda_kqp_exact = false;
#endif
    bool q8 = false;
    if (!cuda_kqp_exact && n_tok <= 64) {
        if (fused_gr_q8_wide(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0, &q8)) return q8;
    } else if (!cuda_kqp_exact) {
        // Chunk >64 tokens safely: if c0=0 runs fused_gr_q8_wide(64) (which may apply residual in-place),
        // handle any remaining chunk (including a <= kFusedGrMaxT tail) without ever re-running c0=0.
        bool q8_0 = false;
        if (fused_gr_q8_wide(a, 64, xn_scratch, stream, stamp_buf, stamp_i0, &q8_0)) {
            bool all_q8 = q8_0;
            unsigned long long* const d_tmp = (stamp_buf != nullptr) ? gr_stamp_tmp_ptr((cudaStream_t) stream) : nullptr;
            for (int c0 = 64; c0 < n_tok; c0 += 64) {
                const int ct = n_tok - c0 < 64 ? n_tok - c0 : 64;
                bool q8_s = false;
                if (ct > kFusedGrMaxT && fused_gr_q8_wide(a + c0, ct, xn_scratch + (size_t) c0 * D, stream, d_tmp, 0, &q8_s)) {
                    if (d_tmp != nullptr) gr_stamp_accum_down(stamp_buf, stamp_i0, d_tmp, (cudaStream_t) stream);
                    all_q8 = all_q8 && q8_s;
                } else {
                    for (int k0 = 0; k0 < ct; k0 += kFusedGrMaxT) {
                        const int kt = ct - k0 < kFusedGrMaxT ? ct - k0 : kFusedGrMaxT;
                        FusedGrArgs s[kFusedGrMaxT];
                        for (int k = 0; k < kt; ++k) s[k] = a[c0 + k0 + k];
                        s[0].q8_cnt = a[0].q8_cnt;
                        all_q8 = fused_gr_read_multi_slice(s, kt, xn_scratch + (size_t) (c0 + k0) * D, stream, d_tmp, 0) && all_q8;
                        if (d_tmp != nullptr) gr_stamp_accum_down(stamp_buf, stamp_i0, d_tmp, (cudaStream_t) stream);
                    }
                }
            }
            return all_q8;
        }
    }
#if !defined(__HIPCC__) && defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T >= 16
    {
        const int max_bf16tc_t = (STRATA_VERIFY_MAX_T >= 32 && (hc_bf16tc_ng4_on() || hc_bf16tc_sm120_on())) ? 32 : 24;
        if (n_tok > kFusedGrMaxT && hc_bf16tc_native_on() && bf16tc_wide_args_ok(a, n_tok, xn_scratch)) {
            if (n_tok <= max_bf16tc_t) {
                if (launch_bf16tc_wide(a, n_tok, xn_scratch, (cudaStream_t) stream, stamp_buf, stamp_i0))
                    return a[0].q8_mixed != nullptr;
            } else {
                // Chunk n_tok > max_bf16tc_t (e.g., T=48 -> 32+16, T=64 -> 32+32) into wide slices of <= max_bf16tc_t
                // instead of falling through to 8-token slices (saves ~1,700 graph nodes at T=64, 0-ULP bit-exact).
                if (launch_bf16tc_wide(a, max_bf16tc_t, xn_scratch, (cudaStream_t) stream, stamp_buf, stamp_i0)) {
                    bool all_q8 = (a[0].q8_mixed != nullptr);
                    unsigned long long* const d_tmp = (stamp_buf != nullptr)
                        ? gr_stamp_tmp_ptr((cudaStream_t) stream)
                        : nullptr;
                    for (int c0 = max_bf16tc_t; c0 < n_tok; c0 += max_bf16tc_t) {
                        const int ct = (n_tok - c0 < max_bf16tc_t) ? (n_tok - c0) : max_bf16tc_t;
                        bool handled = false;
                        if (ct > kFusedGrMaxT) {
                            FusedGrArgs ws[32];
                            for (int k = 0; k < ct; ++k) {
                                ws[k] = a[c0 + k];
                                ws[k].q8_cnt = a[0].q8_cnt;
                            }
                            if (launch_bf16tc_wide(ws, ct, xn_scratch + (size_t) c0 * D, (cudaStream_t) stream,
                                                   d_tmp, 0)) {
                                if (d_tmp != nullptr) gr_stamp_accum_down(stamp_buf, stamp_i0, d_tmp, (cudaStream_t) stream);
                                all_q8 = all_q8 && (a[0].q8_mixed != nullptr);
                                handled = true;
                            }
                        }
                        if (!handled) {
                            for (int k0 = 0; k0 < ct; k0 += kFusedGrMaxT) {
                                const int kt = (ct - k0 < kFusedGrMaxT) ? (ct - k0) : kFusedGrMaxT;
                                FusedGrArgs s[kFusedGrMaxT];
                                for (int k = 0; k < kt; ++k) s[k] = a[c0 + k0 + k];
                                s[0].q8_cnt = a[0].q8_cnt;
                                all_q8 = fused_gr_read_multi_slice(s, kt, xn_scratch + (size_t) (c0 + k0) * D,
                                                                   stream, d_tmp, 0) && all_q8;
                                if (d_tmp != nullptr) gr_stamp_accum_down(stamp_buf, stamp_i0, d_tmp, (cudaStream_t) stream);
                            }
                        }
                    }
                    return all_q8;
                }
            }
        }
    }
#endif
    unsigned long long* const d_tmp = (stamp_buf != nullptr && n_tok > kFusedGrMaxT)
        ? gr_stamp_tmp_ptr((cudaStream_t) stream)
        : nullptr;
    for (int c0 = 0; c0 < n_tok; c0 += kFusedGrMaxT) {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && CUDART_VERSION >= 13000
        // Preserve the two ordered eight-row slices, sharing the up weights.
        // The verifier passes the same counter to each row. Other callers
        // with a token-zero-only counter stay on the slice fallback.
        if (schedule.pair(n_tok,stamp_buf!=nullptr) && n_tok-c0>=16 &&
            c0%16==0 && a[c0].q8_cnt==a[0].q8_cnt &&
            gr_pair16(a+c0,xn_scratch+(size_t)c0*D,(cudaStream_t)stream)) {
            c0 += 16-kFusedGrMaxT;
            q8 = true;
            continue;
        }
#endif
        const int ct = n_tok - c0 < kFusedGrMaxT ? n_tok - c0 : kFusedGrMaxT;
        FusedGrArgs s[kFusedGrMaxT];
        for (int k = 0; k < ct; ++k) s[k] = a[c0 + k];
        s[0].q8_cnt = a[0].q8_cnt;
        if (c0 == 0) {
            q8 = fused_gr_read_multi_slice(s, ct, xn_scratch + (size_t) c0 * D, stream, stamp_buf, stamp_i0);
        } else {
            q8 = fused_gr_read_multi_slice(s, ct, xn_scratch + (size_t) c0 * D, stream, d_tmp, 0);
            if (d_tmp != nullptr) gr_stamp_accum_down(stamp_buf, stamp_i0, d_tmp, (cudaStream_t) stream);
        }
    }
    return q8;
}

bool fused_gr_bf16tc_wide_active() noexcept {
#if !defined(__HIPCC__) && defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T >= 16
    return hc_bf16tc_native_on();
#else
    return false;
#endif
}

bool fused_gr_bf16tc_sm120_active() noexcept {
#if !defined(__HIPCC__)
    return hc_bf16tc_sm120_on();
#else
    return false;
#endif
}

int fused_gr_bf16tc_wide_cap() noexcept {
#if !defined(__HIPCC__) && defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T >= 16
    if (!hc_bf16tc_native_on()) return 0;
    const int cap = (STRATA_VERIFY_MAX_T >= 32 && (hc_bf16tc_ng4_on() || hc_bf16tc_sm120_on())) ? 32 : 24;
    return cap < STRATA_VERIFY_MAX_T ? cap : STRATA_VERIFY_MAX_T;
#else
    return 0;
#endif
}

void fused_gr_bf16tc_prewarm(void* stream) {
#if !defined(__HIPCC__)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return;
    }
    if (!hc_bf16tc_native_on()) return;
    cudaStream_t st = (cudaStream_t) stream;
    (void) hc_bf16tc_fuse_done_ptr(st);
#if defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T >= 32
    if (hc_bf16tc_ng4_on() || hc_bf16tc_sm120_on()) {
        (void) ensure_bf16tc_wide_down_smem<4>(dev, false);
        (void) ensure_bf16tc_wide_down_smem<4>(dev, true);
        (void) ensure_bf16tc_wide_fuse_red_smem<4>(dev, false);
        (void) ensure_bf16tc_wide_fuse_red_smem<4>(dev, true);
    }
#endif
#else
    (void) stream;
#endif
}

bool fused_gr_bf16tc_sm120_selftest(bool verbose) {
#if defined(__HIPCC__)
    (void) verbose;
    return true;
#else
    if constexpr (N != 2048 || HC != 4 || LR != 256) {
        (void) verbose;
        return true;
    } else {
    if (!hc_bf16tc_native_on()) return true;
    struct ScopedSm120Override {
        int prev = -1;
        ScopedSm120Override() : prev(g_bf16tc_sm120_override) {}
        ~ScopedSm120Override() { g_bf16tc_sm120_override = prev; }
    } ov_guard;

    g_bf16tc_sm120_override = 1;
    fused_gr_bf16tc_prewarm(nullptr);
    constexpr int MAX_T = kFusedGrWideT < 64 ? kFusedGrWideT : 64;
    constexpr size_t kQRowB = (size_t) (N / 32) * sizeof(GrQ81);
    std::mt19937 rng(20261223u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_r0((size_t) MAX_T * D), h_r1((size_t) MAX_T * D), h_r2((size_t) MAX_T * D);
    std::vector<float> h_bo((size_t) MAX_T * N), h_ip((size_t) MAX_T * HC), h_inj_sent((size_t) MAX_T * HC, -73.25f);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (size_t i = 0; i < h_r0.size(); ++i) {
        h_r0[i] = nd(rng);
        h_r1[i] = -0.7f * h_r0[i] + 0.11f;
        h_r2[i] = 0.45f * h_r0[i] - 0.19f;
    }
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 1.5f * nd(rng);

    uint16_t *d_down = nullptr, *d_up = nullptr, *d_inj = nullptr;
    float *d_norm = nullptr, *d_r = nullptr, *d_bo = nullptr, *d_ip = nullptr, *d_xn = nullptr;
    float *d_lo = nullptr, *d_rs = nullptr, *d_inj_out = nullptr, *d_mix = nullptr;
    uint8_t* d_q = nullptr;
    unsigned* d_cnt = nullptr;
    cudaStream_t st = nullptr;
    auto cleanup = [&] {
        if (st) { cudaStreamSynchronize(st); cudaStreamDestroy(st); }
        cudaFree(d_down); cudaFree(d_up); cudaFree(d_inj); cudaFree(d_norm);
        cudaFree(d_r); cudaFree(d_bo); cudaFree(d_ip); cudaFree(d_xn);
        cudaFree(d_lo); cudaFree(d_rs); cudaFree(d_inj_out); cudaFree(d_mix);
        cudaFree(d_q); cudaFree(d_cnt);
        (void) cudaGetLastError();
    };
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess ||
        cudaMalloc(&d_down, h_down.size() * 2) != cudaSuccess ||
        cudaMalloc(&d_up, h_up.size() * 2) != cudaSuccess ||
        cudaMalloc(&d_inj, h_inj.size() * 2) != cudaSuccess ||
        cudaMalloc(&d_norm, h_norm.size() * 4) != cudaSuccess ||
        cudaMalloc(&d_r, (size_t) MAX_T * D * 4) != cudaSuccess ||
        cudaMalloc(&d_bo, (size_t) MAX_T * N * 4) != cudaSuccess ||
        cudaMalloc(&d_ip, (size_t) MAX_T * HC * 4) != cudaSuccess ||
        cudaMalloc(&d_xn, (size_t) MAX_T * D * 4) != cudaSuccess ||
        cudaMalloc(&d_lo, (size_t) MAX_T * LR * 4) != cudaSuccess ||
        cudaMalloc(&d_rs, (size_t) MAX_T * HC * 4) != cudaSuccess ||
        cudaMalloc(&d_inj_out, (size_t) MAX_T * HC * 4) != cudaSuccess ||
        cudaMalloc(&d_mix, (size_t) MAX_T * N * 4) != cudaSuccess ||
        cudaMalloc(&d_q, (size_t) MAX_T * kQRowB) != cudaSuccess ||
        cudaMalloc(&d_cnt, (size_t) (N / 32) * sizeof(unsigned)) != cudaSuccess ||
        cudaMemcpy(d_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_up, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_ip, h_ip.data(), h_ip.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        cleanup();
        return false;
    }

    struct Snap {
        std::vector<float> r_out, rs, lo, inj, mix;
        std::vector<uint8_t> q8;
        bool wrote_q8 = false;
    };
    auto make_args = [&](int tt, bool apply, bool has_inj, bool want_q8) {
        std::vector<FusedGrArgs> fa((size_t) tt);
        for (int k = 0; k < tt; ++k) {
            fa[(size_t) k].R = d_r + (size_t) k * D;
            fa[(size_t) k].R_out = d_r + (size_t) k * D;
            fa[(size_t) k].apply = apply;
            fa[(size_t) k].bo_prev = d_bo + (size_t) k * N;
            fa[(size_t) k].inj_prev = d_ip + (size_t) k * HC;
            fa[(size_t) k].w_norm = d_norm;
            fa[(size_t) k].w_down = d_down;
            fa[(size_t) k].w_up = d_up;
            fa[(size_t) k].w_inject = has_inj ? d_inj : nullptr;
            fa[(size_t) k].eps = 1e-6f;
            fa[(size_t) k].lo = d_lo + (size_t) k * LR;
            fa[(size_t) k].rs = d_rs + (size_t) k * HC;
            fa[(size_t) k].inject_out = has_inj ? (d_inj_out + (size_t) k * HC) : nullptr;
            fa[(size_t) k].mixed = d_mix + (size_t) k * N;
            fa[(size_t) k].q8_mixed = want_q8 ? (d_q + (size_t) k * kQRowB) : nullptr;
            fa[(size_t) k].q8_cnt = d_cnt;
        }
        return fa;
    };
    auto read_snap = [&](int tt, bool wrote_q8) {
        Snap s;
        s.wrote_q8 = wrote_q8;
        s.r_out.resize((size_t) tt * D);
        s.rs.resize((size_t) tt * HC);
        s.lo.resize((size_t) tt * LR);
        s.inj.resize((size_t) tt * HC);
        s.mix.resize((size_t) tt * N);
        s.q8.resize((size_t) tt * kQRowB);
        cudaMemcpy(s.r_out.data(), d_r, s.r_out.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s.rs.data(), d_rs, s.rs.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s.lo.data(), d_lo, s.lo.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s.inj.data(), d_inj_out, s.inj.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s.mix.data(), d_mix, s.mix.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(s.q8.data(), d_q, s.q8.size(), cudaMemcpyDeviceToHost);
        return s;
    };
    auto run_mode = [&](int mode, int tt, const std::vector<float>& hr, bool apply, bool has_inj, bool want_q8, int poison) {
        g_bf16tc_sm120_override = mode;
        auto fa = make_args(tt, apply, has_inj, want_q8);
        cudaMemcpyAsync(d_r, hr.data(), (size_t) tt * D * 4, cudaMemcpyHostToDevice, st);
        cudaMemsetAsync(d_xn, poison, (size_t) tt * D * 4, st);
        cudaMemsetAsync(d_lo, poison, (size_t) tt * LR * 4, st);
        cudaMemsetAsync(d_rs, poison, (size_t) tt * HC * 4, st);
        if (!has_inj) {
            cudaMemcpyAsync(d_inj_out, h_inj_sent.data(), (size_t) tt * HC * 4, cudaMemcpyHostToDevice, st);
        } else {
            cudaMemsetAsync(d_inj_out, poison, (size_t) tt * HC * 4, st);
        }
        cudaMemsetAsync(d_mix, poison, (size_t) tt * N * 4, st);
        cudaMemsetAsync(d_q, poison, (size_t) tt * kQRowB, st);
        cudaMemsetAsync(d_cnt, 0, (size_t) (N / 32) * sizeof(unsigned), st);
        const bool wq = fused_gr_read_multi(fa.data(), tt, d_xn, st);
        cudaStreamSynchronize(st);
        return read_snap(tt, wq);
    };
    auto cmp_exact = [](const Snap& ref, const Snap& got, bool has_inj, bool want_q8, size_t* bit_diffs) {
        auto count_f = [](const std::vector<float>& a, const std::vector<float>& b) -> size_t {
            size_t d = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                uint32_t u1, u2;
                std::memcpy(&u1, &a[i], 4);
                std::memcpy(&u2, &b[i], 4);
                if (u1 != u2 || !std::isfinite(b[i])) ++d;
            }
            return d;
        };
        size_t d = count_f(ref.r_out, got.r_out) + count_f(ref.rs, got.rs) +
                   count_f(ref.lo, got.lo) + count_f(ref.mix, got.mix);
        if (has_inj) d += count_f(ref.inj, got.inj);
        if (want_q8 && std::memcmp(ref.q8.data(), got.q8.data(), ref.q8.size()) != 0) ++d;
        if (ref.wrote_q8 != got.wrote_q8) ++d;
        if (bit_diffs) *bit_diffs = d;
        return d == 0;
    };

    bool all_ok = true;
    const int test_ts[] = {1, 2, 4, 7, 8, 9, 12, 16, 24, 25, 32, 48, 64};
    for (int tt : test_ts) {
        if (tt > MAX_T) continue;
        const Snap ref = run_mode(0, tt, h_r0, true, true, true, 0x5a);
        for (int mode : {1, 2}) {
            const Snap got = run_mode(mode, tt, h_r0, true, true, true, 0xa5);
            size_t diffs = 0;
            const bool ok = ref.wrote_q8 && cmp_exact(ref, got, true, true, &diffs);
            if (!ok) all_ok = false;
            if (verbose) {
                std::fprintf(stderr, "strata hc: BF16TC_SM120=%d 0-ULP T=%2d: %s (bit_diff=%zu)\n",
                             mode, tt, ok ? "PASS" : "FAIL", diffs);
            }
        }
    }
    // Edge cases: apply=false, w_inject=nullptr, q8_mixed=nullptr at T=8 and max T across modes 1, 2.
    const int edge_ts[2] = {8, MAX_T};
    for (int ei = 0; ei < 2; ++ei) {
        const int et = edge_ts[ei];
        if (ei == 1 && et <= 8) continue;
        for (int ec = 0; ec < 3; ++ec) {
            const bool apply = (ec != 0);
            const bool has_inj = (ec != 1);
            const bool want_q8 = (ec != 2);
            const Snap ref = run_mode(0, et, h_r0, apply, has_inj, want_q8, 0x5a);
            for (int mode : {1, 2}) {
                const Snap got = run_mode(mode, et, h_r0, apply, has_inj, want_q8, 0xa5);
                size_t diffs = 0;
                bool ok = (got.wrote_q8 == want_q8) && cmp_exact(ref, got, has_inj, want_q8, &diffs);
                if (!apply && std::memcmp(got.r_out.data(), h_r0.data(), got.r_out.size() * 4) != 0) ok = false;
                if (!has_inj) {
                    for (float v : got.inj) if (v != -73.25f) { ok = false; break; }
                }
                if (!ok) all_ok = false;
                if (verbose) {
                    std::fprintf(stderr, "strata hc: BF16TC_SM120=%d edge T=%2d(apply=%d inj=%d q8=%d): %s (bit_diff=%zu)\n",
                                 mode, et, (int) apply, (int) has_inj, (int) want_q8, ok ? "PASS" : "FAIL", diffs);
                }
            }
        }
    }
    // CUDA Graph capture + 3x replay with PDL scope enabled and mutated inputs across modes 1, 2.
    {
        const bool prev_pdl = pdl_scope();
        pdl_scope() = true;
        const std::vector<float>* inputs[3] = {&h_r0, &h_r1, &h_r2};
        const int g_ts[] = {8, 16, 32, 64};
        for (int mode : {1, 2}) {
            for (int gt : g_ts) {
                if (gt > MAX_T) continue;
                g_bf16tc_sm120_override = mode;
                auto ga = make_args(gt, true, true, true);
                cudaGraph_t gg = nullptr;
                cudaGraphExec_t gx = nullptr;
                bool g_ok = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
                bool gw = false;
                if (g_ok) {
                    gw = fused_gr_read_multi(ga.data(), gt, d_xn, st);
                    g_ok = gw && cudaStreamEndCapture(st, &gg) == cudaSuccess &&
                           cudaGraphInstantiate(&gx, gg, nullptr, nullptr, 0) == cudaSuccess;
                }
                Snap prev_g;
                for (int rep = 0; rep < 3 && g_ok; ++rep) {
                    const auto& in_r = *inputs[rep];
                    cudaMemcpyAsync(d_r, in_r.data(), (size_t) gt * D * 4, cudaMemcpyHostToDevice, st);
                    cudaMemsetAsync(d_xn, 0x5a + rep, (size_t) gt * D * 4, st);
                    cudaMemsetAsync(d_lo, 0x5a + rep, (size_t) gt * LR * 4, st);
                    cudaMemsetAsync(d_rs, 0x5a + rep, (size_t) gt * HC * 4, st);
                    cudaMemsetAsync(d_inj_out, 0x5a + rep, (size_t) gt * HC * 4, st);
                    cudaMemsetAsync(d_mix, 0x5a + rep, (size_t) gt * N * 4, st);
                    cudaMemsetAsync(d_q, 0x5a + rep, (size_t) gt * kQRowB, st);
                    cudaMemsetAsync(d_cnt, 0, (size_t) (N / 32) * sizeof(unsigned), st);
                    g_ok = cudaGraphLaunch(gx, st) == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
                    const Snap got = read_snap(gt, gw);
                    const Snap ref = run_mode(0, gt, in_r, true, true, true, 0xa5);
                    size_t diffs = 0;
                    g_ok = g_ok && cmp_exact(ref, got, true, true, &diffs);
                    if (rep > 0 && std::memcmp(prev_g.mix.data(), got.mix.data(), got.mix.size() * 4) == 0) g_ok = false;
                    prev_g = got;
                }
                if (gx) cudaGraphExecDestroy(gx);
                if (gg) cudaGraphDestroy(gg);
                if (!g_ok) all_ok = false;
                if (verbose) {
                    std::fprintf(stderr, "strata hc: BF16TC_SM120=%d graph+PDL 3x replay 0-ULP T=%2d: %s\n",
                                 mode, gt, g_ok ? "PASS" : "FAIL");
                }
            }
        }
        pdl_scope() = prev_pdl;
    }

    cleanup();
    return all_ok;
    }
#endif
}

// STRATA_HC_Q8 on a bf16 pack: one warp a Q8_0 block, ggml's reference rounding (d = amax / 127 as fp16, q = round(x * (1 / d)))
__global__ void __launch_bounds__(256) gr_quantize_q8_0_kernel(const uint16_t* __restrict__ w, uint8_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const float v = __uint_as_float((uint32_t) w[b * 32 + lane] << 16);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t* o = out + b * 34;
    if (lane == 0) {
        // Avoid nvcc/ptxas lowering __half_as_ushort(__float2half_rn(d)) + u8 byte store to F2I.U8.F16.TRUNC (see f16_bits.hpp).
        const uint16_t h = strata::kernels::f16_from_f32(d);
        o[0] = (uint8_t) (h & 255u);
        o[1] = (uint8_t) (h >> 8);
    }
    o[2 + lane] = (uint8_t) (int8_t) lrintf(roundf(v * id));
}

__global__ void __launch_bounds__(256) gr_dequant_q8_0_kernel(const uint8_t* __restrict__ q8, uint16_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = q8 + b * 34;
    const float d = __half2float(__ushort_as_half((unsigned short) (p[0] | (p[1] << 8))));
    out[b * 32 + lane] = bf16_from_f32(d * (float) (int8_t) p[2 + lane]);
}

static bool hc_soa128_sm75_enabled() {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if constexpr (N != 2048 || HC != 4 || LR != 256) return false;
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_SOA128_SM75");
        return (v != nullptr && v[0] == '1' && v[1] == '\0') ? 1 : 0;
    }();
    if (!env) return false;
    if (kFusedGrWideT > kFusedGrMaxT && hc_wide_enabled()) return false;
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        int ma = 0, mi = 0;
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                          ma == 7 && mi >= 5;
        if (!good) (void) cudaGetLastError();
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
#else
    return false;
#endif
}

bool fused_gr_hc_soa128_enabled() {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if (hc_soa128_sm75_enabled()) return true;
    const char* v = std::getenv("STRATA_HC_SOA128");
    if (v == nullptr || v[0] != '1' || v[1] != '\0') return false;
    // Wide down quantizes normalized activations to Q8_1; SoA slices use FP32.
    // Keep AoS at load time whenever a later window can take the wide path.
    if (kFusedGrWideT > kFusedGrMaxT && hc_wide_enabled()) return false;
    // Require tc_mode == 1 so STRATA_HC_Q8_TC=0|2 never repacks in-place and then falls through to AoS kernels.
    return hc_q8_tc_mode() == 1 && hc_soa128_device_ok();
#else
    return false;
#endif
}

bool fused_gr_hc_soa128_repack_inplace(uint8_t* q8_dev, int64_t ne0, int64_t ne1, bool is_up, void* stream) {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if (!q8_dev || ((reinterpret_cast<uintptr_t>(q8_dev) & 15u) != 0) || !fused_gr_hc_soa128_enabled()) return false;
    if constexpr (N != 2048 || HC != 4 || LR != 256) return false;
    if (!is_up && (ne0 != D || ne1 != LR)) return false;
    if (is_up && (ne0 != LR || ne1 != D)) return false;
    const bool sm75 = hc_soa128_sm75_enabled();
    const size_t bytes = (size_t) (ne0 / 32) * (size_t) Q8B * (size_t) ne1;
    uint8_t* tmp = nullptr;
    if (cudaMalloc(&tmp, bytes) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    cudaStream_t st = (cudaStream_t) stream;
    if (!is_up) {
        const unsigned blocks = (unsigned) ((LR * Q8_NKC * 32 + 255) / 256);
        gr_repack_hc_down_soa128_kernel<<<blocks, 256, 0, st>>>(q8_dev, tmp);
    } else if (sm75) {
        gr_repack_hc_up_fp32_soa128_kernel<<<(unsigned) UP_SOA_BLOCKS, UP_SOA_THREADS, 0, st>>>(q8_dev, tmp);
    } else {
        gr_repack_hc_up4_soa128_kernel<<<(unsigned) (N / 4), 128, 0, st>>>(q8_dev, tmp);
    }
    const bool ok = (cudaGetLastError() == cudaSuccess) &&
                    (cudaMemcpyAsync(q8_dev, tmp, bytes, cudaMemcpyDeviceToDevice, st) == cudaSuccess) &&
                    (cudaStreamSynchronize(st) == cudaSuccess);
    cudaFree(tmp);
    if (!ok) { (void) cudaGetLastError(); return false; }
    {
        static bool logged_sm75 = false;
        if (sm75 && !logged_sm75) {
            logged_sm75 = true;
            std::fprintf(stderr, "strata hc: STRATA_HC_SOA128_SM75=1 repacking HC Q8_0 weights to coalesced SoA128 (FP32-exact, +0 MiB)\n");
        }
        std::lock_guard<std::mutex> lk(hc_soa128_mu());
        hc_soa128_map()[q8_dev] = is_up ? (sm75 ? 3 : 2) : 1;
    }
    return true;
#else
    (void) q8_dev; (void) ne0; (void) ne1; (void) is_up; (void) stream;
    return false;
#endif
}

void fused_gr_hc_soa128_unregister(const void* q8_dev) {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if (!q8_dev) return;
    std::lock_guard<std::mutex> lk(hc_soa128_mu());
    hc_soa128_map().erase(q8_dev);
#else
    (void) q8_dev;
#endif
}

void fused_gr_dequant_q8_0(const uint8_t* q8, uint16_t* bf16, int64_t n_blocks, void* stream) {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    const int kind = hc_soa128_lookup(q8);
    if (kind == 1) {
        gr_dequant_hc_soa_down_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
        return;
    }
    if (kind == 2) {
        gr_dequant_hc_soa_up4_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
        return;
    }
    if (kind == 3) {
        gr_dequant_hc_soa_up_fp32_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
        return;
    }
#endif
    gr_dequant_q8_0_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
}

void fused_gr_quantize_q8_0(const uint16_t* bf16, uint8_t* out, int64_t n_blocks, void* stream) {
    gr_quantize_q8_0_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(bf16, out, n_blocks);
}

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return n_embd == N && hc == HC && hc_lr == LR;
}

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    if (!a.R || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs || !a.mixed ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev || !a.R_out)) ||
        (a.apply && a.inj_prev == a.inject_out)) {
        std::fprintf(stderr, "fused_gr_read: invalid arguments\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    constexpr size_t down_smem = kDownDynXn ? (size_t) D * 4 : 0;
    if (kDownDynXn) {
        static bool done[64] = {};   // the attribute belongs to each device, not the process (a layer split runs this on several cards)
        set_attr_once_per_device(done, [] {
            cudaFuncSetAttribute(gr_down_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) down_smem);
            cudaFuncSetAttribute(gr_down_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) down_smem);
        });
    }
    if (a.s_down != nullptr) {   // STRATA_HC_REQ8
        gr_down_kernel<true><<<DOWN_BLOCKS + 1, THREADS, down_smem, st>>>(a);
        gr_up_kernel<true><<<UP_BLOCKS, THREADS, 0, st>>>(a);
    } else {
        gr_down_kernel<<<DOWN_BLOCKS + 1, THREADS, down_smem, st>>>(a);
        gr_up_kernel<<<UP_BLOCKS, THREADS, 0, st>>>(a);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}


#include "gr_selftest.cuh"

#include "gr_rdna_check.cuh"

int fused_gr_variant() {
    int dev = 0;
    cudaGetDevice(&dev);
    const int v = dev >= 0 && dev < 64 ? g_variant[dev].load() : 0;
    if (v > 0) return v;
    // not checked on this card: the plain read, unless STRATA_HC_SPLIT names a variant (a test such as gr_parity)
    const char* e = std::getenv("STRATA_HC_SPLIT");
    return e != nullptr && (e[0] == '1' || e[0] == '2') ? env_variant() : kHcPlain;
}

#if !defined(__HIPCC__) && defined(STRATA_Q4_OPT)
// A6 (#11591): verify Q8_0 hyper-connection read parity across window widths T=1 vs T=2..max_t on this GPU.
static void fused_gr_q8_width_selftest(int dev) {
    const int max_t = std::min(16, std::max((int) kFusedGrMaxT, (int) kFusedGrWideT));
    if (max_t < 2) return;
    std::mt19937 rng(20261225u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_R((size_t) max_t * D), h_bo((size_t) max_t * N), h_ip((size_t) max_t * HC);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (auto& x : h_R) x = nd(rng);
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 2.0f * nd(rng);

    const size_t q8_down_b = (size_t) LR * (D / 32) * 34;
    const size_t q8_up_b = (size_t) D * (LR / 32) * 34;
    const size_t q8_inj_b = (size_t) HC * (D / 32) * 34;
    const size_t bf_b = (h_down.size() + h_up.size() + h_inj.size()) * 2;
    const size_t f_b = (h_norm.size() + h_R.size() + h_bo.size() + h_ip.size() +
                        (size_t) max_t * (D + D + LR + HC + HC + N)) * 4;
    const size_t total = bf_b + q8_down_b + q8_up_b + q8_inj_b + f_b + 32 * 256;
    uint8_t* base = nullptr;
    if (cudaMalloc((void**) &base, total) != cudaSuccess) { cudaGetLastError(); return; }
    size_t off = 0;
    auto take = [&](size_t b) { void* p = base + off; off += (b + 255) / 256 * 256; return p; };
    uint16_t* d_bf_down = (uint16_t*) take(h_down.size() * 2);
    uint16_t* d_bf_up = (uint16_t*) take(h_up.size() * 2);
    uint16_t* d_bf_inj = (uint16_t*) take(h_inj.size() * 2);
    uint8_t* d_q8_down = (uint8_t*) take(q8_down_b);
    uint8_t* d_q8_up = (uint8_t*) take(q8_up_b);
    uint8_t* d_q8_inj = (uint8_t*) take(q8_inj_b);
    float* d_norm = (float*) take(h_norm.size() * 4);
    float* d_R_in = (float*) take(h_R.size() * 4);
    float* d_bo = (float*) take(h_bo.size() * 4);
    float* d_ip = (float*) take(h_ip.size() * 4);
    float* d_R_out = (float*) take((size_t) max_t * D * 4);
    float* d_xn = (float*) take((size_t) max_t * D * 4);
    float* d_lo = (float*) take((size_t) max_t * LR * 4);
    float* d_rs = (float*) take((size_t) max_t * HC * 4);
    float* d_inj_out = (float*) take((size_t) max_t * HC * 4);
    float* d_mixed = (float*) take((size_t) max_t * N * 4);
    cudaStream_t st = nullptr;
    bool ok = off <= total && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
              cudaMemcpyAsync(d_bf_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_bf_up, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_bf_inj, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_R_in, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_ip, h_ip.data(), h_ip.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess;
    if (ok) {
        fused_gr_quantize_q8_0(d_bf_down, d_q8_down, (int64_t) LR * (D / 32), st);
        fused_gr_quantize_q8_0(d_bf_up, d_q8_up, (int64_t) D * (LR / 32), st);
        fused_gr_quantize_q8_0(d_bf_inj, d_q8_inj, (int64_t) HC * (D / 32), st);
        ok = cudaStreamSynchronize(st) == cudaSuccess;
    }
    int fail_t = 0;
    std::vector<uint32_t> ref_mix(N), ref_rs(HC), ref_inj(HC), cur_mix(N), cur_rs(HC), cur_inj(HC);
    for (int T = 1; T <= max_t && ok; ++T) {
        std::vector<FusedGrArgs> a((size_t) T);
        for (int k = 0; k < T; ++k) {
            a[(size_t) k].R = d_R_in + (size_t) k * D;
            a[(size_t) k].R_out = d_R_out + (size_t) k * D;
            a[(size_t) k].apply = true;
            a[(size_t) k].bo_prev = d_bo + (size_t) k * N;
            a[(size_t) k].inj_prev = d_ip + (size_t) k * HC;
            a[(size_t) k].w_norm = d_norm;
            a[(size_t) k].q8_down = d_q8_down;
            a[(size_t) k].q8_up = d_q8_up;
            a[(size_t) k].q8_inject = d_q8_inj;
            a[(size_t) k].eps = 1e-6f;
            a[(size_t) k].lo = d_lo + (size_t) k * LR;
            a[(size_t) k].rs = d_rs + (size_t) k * HC;
            a[(size_t) k].inject_out = d_inj_out + (size_t) k * HC;
            a[(size_t) k].mixed = d_mixed + (size_t) k * N;
        }
        fused_gr_read_multi(a.data(), T, d_xn, st);
        if (cudaMemcpyAsync(cur_mix.data(), d_mixed, N * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(cur_rs.data(), d_rs, HC * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(cur_inj.data(), d_inj_out, HC * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            ok = false;
            break;
        }
        if (T == 1) {
            ref_mix = cur_mix; ref_rs = cur_rs; ref_inj = cur_inj;
        } else if (cur_mix != ref_mix || cur_rs != ref_rs || cur_inj != ref_inj) {
            fail_t = T;
            break;
        }
    }
    if (st != nullptr) cudaStreamDestroy(st);
    cudaFree(base);
    cudaGetLastError();
    if (ok) {
        if (fail_t == 0)
            std::fprintf(stderr, "strata hc: CUDA%d: Q8_0 read T=1..%d checked bit for bit on this card\n", dev, max_t);
        else
            std::fprintf(stderr, "strata hc: CUDA%d: WARNING: Q8_0 read T=%d differs from T=1 on this card\n", dev, fail_t);
    }
}
#endif

void fused_gr_check() {
    if (kFusedGrWideT > kFusedGrMaxT && ((dense_i8_tc_supported() && dense_i8_tc_type_ok(8)) ||
                                         strata::core::r9700_q4_hc_r97() || strata::core::kqp_amd_dec() ||
                                         strata::core::kqp_parallel_exact()
#if STRATA_FUSED_GR_HAS_KQP_CUDA
                                         || strata::core::kqp_cuda_active()
#endif
        )) {
        int _d = 0;
        if (cudaGetDevice(&_d) == cudaSuccess) wide_gr_ensure_scratch(_d);
    }
    int dev = 0;
    cudaGetDevice(&dev);
    (void) gr_v3_default_on(dev);   // decided here, before any graph capture asks
    rdna_gr_init();                 // HIP, STRATA_GR_FUSED=1: the fused read's barrier word, allocated outside any capture (#6730 / #6760)
    if (dev >= 0 && dev < 64 && rdna_gr_enabled()) {   // the rdna read (STRATA_GR_RDNA / STRATA_HIP_FAST_DEC on gfx11+)
        std::string why;
        const int r = rdna_gr_check(dev, &why);
        if (r == 0) {
            rdna_gr_mark_bad(dev);
            std::fprintf(stderr, "strata hc: CUDA%d: the rdna read differs from the plain read on this card - not used: %s\n",
                         dev, why.c_str());
        } else if (r == 1) {
            std::fprintf(stderr, "strata hc: CUDA%d: the check of the rdna read could not run\n", dev);
        }
    }
#if defined(STRATA_HIP_GFX906)
    if (g906::enabled()) {
        std::string why;
        const int r = g906::check(dev, &why);
        if (r == 0) {
            g906::mark_bad();
            std::fprintf(stderr, "strata hc: CUDA%d: the gfx906 read differs from the plain read on this card - not used: %s\n",
                         dev, why.c_str());
        } else if (r == 1) {
            std::fprintf(stderr, "strata hc: CUDA%d: the check of the gfx906 read could not run\n", dev);
        }
    }
#endif
#if !defined(__HIPCC__)
    {
        static bool q8_carve_done[64] = {};
        if (dev >= 0 && dev < 64 && !q8_carve_done[dev]) {
            configure_q8_sm70_carveout();
            q8_carve_done[dev] = true;
        }
    }
    fused_gr_bf16tc_prewarm(nullptr);
    if (dev >= 0 && dev < 64) {
        const char* chk = std::getenv("STRATA_HC_BF16TC_SM120_CHECK");
        if (chk != nullptr && chk[0] == '1' && chk[1] == '\0') {
            const bool ok = fused_gr_bf16tc_sm120_selftest(true);
            std::fprintf(stderr, "strata hc: CUDA%d: BF16TC_SM120 0-ULP selftest: %s\n", dev, ok ? "PASS" : "FAIL");
        }
    }
#endif
    if (std::getenv("STRATA_VERIFY_PROFILE") != nullptr) {
        (void) gr_stamp_tmp_ptr(nullptr);
    }
    if (dev < 0 || dev >= 64 || g_variant[dev].load() > 0) return;
    const int want = env_variant();
    int v70 = 0;
    std::string why70;
#if !defined(__HIPCC__)
    // STRATA_GR_V70=1: used on this card only once it matched the default read bit for bit at 1-8 tokens
    auto v70_verdict = [&] {
        if (v70 == 0) return;
        g_v70_ok[dev].store(v70);
        if (v70 == 2)
            std::fprintf(stderr, "strata hc: CUDA%d: STRATA_GR_V70=1: the token-split down and up reads (a warp per row "
                                 "and token); checked bit for bit against the default read at 1-%d tokens\n",
                         dev, kFusedGrMaxT);
        else
            std::fprintf(stderr, "strata hc: CUDA%d: STRATA_GR_V70=1 is off here: the token-split read differs from the "
                                 "default read: %s\n", dev, why70.c_str());
    };
#else
    auto v70_verdict = [] {};
#endif
    if (want == kHcPlain) {
        g_variant[dev].store(kHcPlain);
        std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as the plain one (STRATA_HC_SPLIT=0)\n",
                     dev);
#if !defined(__HIPCC__)
        if (gr_v70_wanted()) {   // the variants are not checked here, the token-split read still is
            bool okv[4];
            std::string why[4];
            (void) fused_gr_selftest(okv, why, &v70, &why70);
            v70_verdict();
        }
#endif
        return;
    }
    bool okv[4];
    std::string why[4];
    const bool ran = fused_gr_selftest(okv, why, &v70, &why70);
    int use = kHcPlain;
    if (want >= kHcStaged && okv[kHcStaged]) use = kHcStaged;
    else if (okv[kHcSplit]) use = kHcSplit;
    g_variant[dev].store(use);
    if (!ran)
        std::fprintf(stderr, "strata hc: CUDA%d: the check of split/staged could not run (%s)\n", dev, why[0].c_str());
    static const char* const name[4] = {"", "plain", "split", "staged"};
    for (int v = kHcStaged; v >= kHcSplit; --v)
        if (v <= want && !okv[v] && ran)
            std::fprintf(stderr, "strata hc: CUDA%d: the %s read differs from the plain read on this card - not used: "
                                 "%s\n", dev, name[v], why[v].c_str());
    static const char* const what[4] = {
        "", "the plain read (the norm per token, the down projection on 41 blocks)",
        "split (the norm per token and stream, then the plain read's down projection)",
        "staged (the norm per token and stream, the down projection's activations staged ahead by cp.async)"};
    std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as %s%s\n", dev, what[use],
                 use >= kHcSplit ? "; checked bit for bit against the plain read on this card (STRATA_HC_SPLIT=1 or 0 "
                                   "for the earlier ones)" : "");
    v70_verdict();
#if !defined(__HIPCC__) && defined(STRATA_Q4_OPT)
    fused_gr_q8_width_selftest(dev);
#endif
}


namespace {
__global__ void hc_q8_bf16_kernel(const int8_t* __restrict__ q, const float* __restrict__ sc, uint16_t* __restrict__ out,
                                  long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = sc[i / 32] * (float) q[i];
    uint32_t b = __float_as_uint(v);
    b += 0x7fffu + ((b >> 16) & 1u);                  // round to nearest even (the values are finite)
    out[i] = (uint16_t) (b >> 16);
}
}  // namespace

void hc_q8_to_bf16(const void* codes, const float* scales, uint16_t* out, long long n, void* stream) {
    hc_q8_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>((const int8_t*) codes, scales, out, n);
}

#include "gr_persist.cuh"

}  // namespace strata::kernels



