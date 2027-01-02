// gr: fused_gr_rdna_gr_read.cuh - rdna_gr_read_multi and rdna_gr_init

#pragma once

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
