// src/kernels/cuda/dense_i8_tc.cu - Clean-room MIT INT8 Tensor Core dense GEMM (sm_75+: Turing..Blackwell).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Derived strictly from NVIDIA PTX ISA mma.sync.aligned.m16n8k32 / m16n8k16 (sm_80+) and m8n8k16 (sm_75)
// (.s32.s8.s8.s32) and standard GGUF block layouts (Q8_0=8, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14,
// IQ3_XXS=18, IQ4_NL=20, IQ3_S=21, IQ4_XS=23).
//   - Decode / verify (`dense_i8_tc_mmvq`): K-chunked shared-memory activation caching (K_CHUNK=256 -> only ~5 KB smem
//     per CTA for T <= 16, high occupancy across all K = 256..10240) + warp-level INT8 Tensor Core accumulation.
//   - Prompt prefill (`dense_i8_tc_prefill`): quantizes FP16 activations -> block_q8_1 into caller's scratch, then runs
//     64-row x 64-token INT8 Tensor Core tiles reading quantized GGUF weight blocks directly (no global FP16 weight
//     dequantization round-trip).
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/kqp_cuda.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/r9700_q4.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ2_K = 10;
constexpr int kTypeQ3_K = 11;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;
constexpr int kTypeIQ3_XXS = 18;
constexpr int kTypeIQ4_NL = 20;
constexpr int kTypeIQ3_S = 21;
constexpr int kTypeIQ4_XS = 23;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750)
#define STRATA_DENSE_I8_SM80 1
#else
#define STRATA_DENSE_I8_SM80 0
#endif

// Standard IQ4_NL / IQ4_XS non-linear int8 codebook packed as 4 little-endian uint32 immediates:
//   {-127, -104, -83, -65}, {-49, -35, -22, -10}, {1, 13, 25, 38}, {53, 69, 89, 113}
constexpr uint32_t kIq4NlW0 = 0xBFAD9881u;
constexpr uint32_t kIq4NlW1 = 0xF6EADDCFu;
constexpr uint32_t kIq4NlW2 = 0x26190D01u;
constexpr uint32_t kIq4NlW3 = 0x71594535u;

// Unaligned-safe 32-bit load from 2-byte-aligned GGUF blocks (Q8_0=34B, Q3_K=110B, Q6_K=210B, IQ3_XXS=98B, IQ4_NL=18B, IQ3_S=110B, IQ4_XS=136B).
__device__ __forceinline__ uint32_t ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) __ldg(p16) | ((uint32_t) __ldg(p16 + 1) << 16);
}

__device__ __forceinline__ float ld_fp16_b2(const uint8_t* p) {
    const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(p));
    return __half2float(__ushort_as_half(bits));
}

// Fast 16-entry signed int8 LUT: maps 4 low nibbles -> .x and 4 high nibbles -> .y.
#if defined(__HIPCC__)
__device__ __forceinline__ uint2 iq4nl_lut8(uint32_t q4_bytes) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Fast 6-inst AMDGPU v_perm_b32 16-entry LUT (bit-identical to native_mmvq.cu:480).
    const uint32_t q_even = q4_bytes;
    const uint32_t q_odd  = q4_bytes >> 4;
    const uint32_t el = __builtin_amdgcn_perm(kIq4NlW1, kIq4NlW0, q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(kIq4NlW1, kIq4NlW0, q_odd  & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(kIq4NlW3, kIq4NlW2, q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(kIq4NlW3, kIq4NlW2, q_odd  & 0x07070707u);
    return make_uint2(
        __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1)),
        __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd  & 0x08080808u) >> 1)));
#else
    static constexpr int8_t kTab[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    uint32_t lo = 0u, hi = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (q4_bytes >> (8 * i)) & 0xFFu;
        lo |= (static_cast<uint32_t>(static_cast<uint8_t>(kTab[b & 0xFu])) << (8 * i));
        hi |= (static_cast<uint32_t>(static_cast<uint8_t>(kTab[b >> 4])) << (8 * i));
    }
    return make_uint2(lo, hi);
#endif
}
#else
__device__ __forceinline__ uint2 iq4nl_lut8(uint32_t q4_bytes) {
    const uint32_t sel = 0x32103210u | ((q4_bytes & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(kIq4NlW0, kIq4NlW1, q4_bytes);
    const uint32_t hi0 = __byte_perm(kIq4NlW2, kIq4NlW3, q4_bytes);
    const uint32_t t0 = __byte_perm(lo0, hi0, sel);
    const uint32_t lo1 = __byte_perm(kIq4NlW0, kIq4NlW1, q4_bytes >> 16);
    const uint32_t hi1 = __byte_perm(kIq4NlW2, kIq4NlW3, q4_bytes >> 16);
    const uint32_t t1 = __byte_perm(lo1, hi1, sel >> 16);
    return make_uint2(__byte_perm(t0, t1, 0x6420), __byte_perm(t0, t1, 0x7531));
}
#endif

// Expand 4 sign bits (low nibble of n) into per-byte 0x00 / 0xFF mask, then negate masked positive grid bytes.
__device__ __forceinline__ uint32_t apply_sign_nib4(uint32_t g, uint32_t n) {
    const uint32_t b = ((n & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (g ^ m) + b;
}

// Decode Q3_K signed 6-bit scale (us - 32) at sub-block index is in 0..15.
__device__ __forceinline__ int decode_q3k_scale(const uint8_t* scales, int is) {
    const int us = is < 4  ? ((scales[is] & 0xF) | (((scales[is + 8] >> 0) & 3) << 4)) :
                   is < 8  ? ((scales[is] & 0xF) | (((scales[is + 4] >> 2) & 3) << 4)) :
                   is < 12 ? ((scales[is - 8] >> 4) | (((scales[is] >> 4) & 3) << 4)) :
                             ((scales[is - 8] >> 4) | (((scales[is - 4] >> 6) & 3) << 4));
    return us - 32;
}

// Decode Q4_K / Q5_K 6-bit scale and min for sub-block sb in 0..7.
__device__ __forceinline__ void decode_k4_scale_min(const uint8_t* scales, int sb, float& sc, float& mn) {
    uint8_t s, m;
    if (sb < 4) {
        s = scales[sb] & 63u;
        m = scales[sb + 4] & 63u;
    } else {
        s = (scales[sb + 4] & 0x0Fu) | ((scales[sb - 4] >> 6) << 4);
        m = (scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4);
    }
    sc = (float) s;
    mn = (float) m;
}

#if STRATA_DENSE_I8_SM80
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b0), "r"(a2), "r"(b1));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%4}, {%5}, {%0, %1};\n"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a1), "r"(b0), "r"(a3), "r"(b1));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void mma_s8_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a0), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d[2]), "+r"(d[3])
        : "r"(a1), "r"(b0));
#else
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
#endif
}
#endif

#include "dense_i8_tc_quant.cuh"
#include "dense_i8_tc_core.cuh"

int current_cc() {
#if defined(__HIPCC__)
    return 0;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void) cudaGetLastError(); return 0; }
    int mj = 0, mn = 0;
    if (cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return strata::cc_of(mj, mn);
#endif
}

#include "dense_i8_tc_decode.cuh"
#include "dense_i8_tc_prefill.cuh"
#include "dense_i8_tc_l2act.cuh"

}  // namespace

#include "dense_i8_tc_r97.cuh"

bool dense_i8_tc_supported() {
#if defined(__HIPCC__)
    if (!strata::core::r9700_q4_dense_wmma()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) (void) r97_dense::ensure_split_part(dev, nullptr);
    else (void) cudaGetLastError();
    return true;
#else
    return current_cc() >= 75;
#endif
}

bool dense_i8_tc_type_ok(int ggml_type) noexcept {
#if defined(__HIPCC__)
    return ggml_type == kTypeQ8_0 || ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K ||
           ggml_type == kTypeQ6_K || ggml_type == kTypeIQ4_XS;
#else
    return ggml_type == kTypeQ8_0 || ggml_type == kTypeQ2_K || ggml_type == kTypeQ3_K ||
           ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K || ggml_type == kTypeQ6_K ||
           ggml_type == kTypeIQ3_XXS || ggml_type == kTypeIQ4_NL || ggml_type == kTypeIQ3_S ||
           ggml_type == kTypeIQ4_XS;
#endif
}

bool dense_i8_tc_decode_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_DENSE_I8_TC");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    return dense_i8_tc_supported();
}

bool dense_i8_tc_prefill_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_PREFILL_DENSE_I8_TC");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    return dense_i8_tc_supported();
#endif
}


static int dense_i8_tc_cpasync_mode(const void* w, const void* xq, int n_in) {
#if !defined(__HIPCC__)
    static const int env_mode = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_TC_CPASYNC");
        if (e == nullptr || e[0] == '\0') return -1;
        const int m = std::atoi(e);
        return m <= 0 ? 0 : m;
    }();
    if (env_mode == 0 || (n_in % 256) != 0 || (((uintptr_t) w & 15u) != 0) || (((uintptr_t) xq & 15u) != 0)) {
        return 0;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    // Cached per-device capability: -1 = unsupported (<sm_80), 1 = cp.async, 2 = desktop sm_120 PDL default.
    static std::atomic<int> ready[64];
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaFuncAttributes fa{};
        bool ok = cudaFuncGetAttributes(&fa, dense_i8_tc_q8_cpasync_kernel<8, 1, 1, false>) == cudaSuccess &&
                  fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
#if STRATA_VERIFY_MAX_T > 8
        if (ok) {
            cudaFuncAttributes fa2{};
            ok = cudaFuncGetAttributes(&fa2, dense_i8_tc_q8_swiz_cpasync_kernel<2, 2, 2, 4, 2, 2, false, false>) == cudaSuccess &&
                 fa2.binaryVersion >= 80 && fa2.ptxVersion >= 80;
        }
#endif
        if (!ok) {
            (void) cudaGetLastError();
            v = -1;
        } else {
            int ma = 0, mi = 0;
            const bool cc_ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                               cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
            if (!cc_ok) (void) cudaGetLastError();
            const bool sm120_pdl = cc_ok && strata::sm120_default(ma, mi) && !strata::qwen_defaults_026() && pdl_supported() && strata::nv8211_device(dev);
            v = sm120_pdl ? 2 : 1;
        }
        ready[dev].store(v, std::memory_order_release);
    }
    if (v < 0) return 0;
    return env_mode > 0 ? env_mode : v;
#else
    (void) w; (void) xq; (void) n_in;
    return 0;
#endif
}

#if !defined(__HIPCC__)
// 512-col double-buffered coalesced cp.async.cg Q8_0 INT8 TC kernel for T <= 8 (n_in % 512 == 0, 16B-aligned w & xq).
// Eliminates tid<16 stride-rbytes scattered tail loads, uses 4x fewer barriers than k256, and unrolls (b_even, b_odd)
// with 32-bit aligned SMEM + __funnelshift_r (hits 1,528 GB/s = 96% of RTX 5090 GDDR7 peak!).
__device__ __forceinline__ void dense_i8_tc_q8_k512_body(const uint8_t* __restrict__ weights,
                                                         const uint8_t* __restrict__ x_bytes,
                                                         float* __restrict__ y,
                                                         int n_in, int n_out, int T, int m0) {
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int chunks = n_in >> 9;   // n_in / 512 >= 1
    const size_t rbytes = (size_t) (n_in >> 5) * 34u;
    const size_t x_rbytes = (size_t) (n_in >> 5) * 36u;

    __shared__ alignas(16) uint8_t sw[2][16][544];   // 17,408 B
    __shared__ union {
        alignas(16) uint8_t sx[2][8][576];           //  9,216 B
        float red[8 * 8 * 16];                       //  4,096 B
    } u;

    auto stage = [&](int chunk, int slot) {
        const size_t wcoff = (size_t) chunk * 544u;
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int i = tid + p * 256;
            if (i < 544) {
                const int r = i / 34;
                const int seg = i - r * 34;
                const bool ok = (m0 + r) < n_out;
                const uint8_t* src = ok ? (weights + (size_t) (m0 + r) * rbytes + wcoff + (size_t) seg * 16u) : weights;
                const unsigned sm = (unsigned) __cvta_generic_to_shared(&sw[slot][r][seg * 16]);
                const int z = ok ? 16 : 0;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(z) : "memory");
            }
        }
        const size_t xcoff = (size_t) chunk * 576u;
        const int xend = T * 36;
        for (int i = tid; i < xend; i += 256) {
            const int tk = i / 36;
            const int seg = i - tk * 36;
            const unsigned sm = (unsigned) __cvta_generic_to_shared(&u.sx[slot][tk][seg * 16]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm),
                         "l"(x_bytes + (size_t) tk * x_rbytes + xcoff + (size_t) seg * 16u) : "memory");
        }
    };

    stage(0, 0);
    asm volatile("cp.async.commit_group;" ::: "memory");

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // Process blocks (warp, warp + 8) per 512-col chunk so each warp accumulates blocks warp + 8*k in the
    // exact same FP32 summation order as dense_i8_tc_q8_smem_kernel<8, 1, 1> (0-ULP bitwise identical!).
    const int b0 = warp;
    const int b1 = warp + 8;
    const bool even_w = (warp & 1) == 0;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const bool v0 = (m0 + g) < n_out;
    const bool v1 = (m0 + g + 8) < n_out;

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = chunk & 1;
        if (chunk + 1 < chunks) {
            stage(chunk + 1, cur ^ 1);
            asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const int bs[2] = {b0, b1};
        if (even_w) {
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int b = bs[bi];
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(sw[cur][g] + b * 34);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(sw[cur][g + 8] + b * 34);
                const float dw0 = v0 ? __half2float(__ushort_as_half((uint16_t) (p0[0] & 0xffffu))) : 0.0f;
                const float dw1 = v1 ? __half2float(__ushort_as_half((uint16_t) (p1[0] & 0xffffu))) : 0.0f;
                const uint32_t a0 = v0 ? __funnelshift_r(p0[tig], p0[tig + 1], 16) : 0u;
                const uint32_t a2 = v0 ? __funnelshift_r(p0[4 + tig], p0[5 + tig], 16) : 0u;
                const uint32_t a1 = v1 ? __funnelshift_r(p1[tig], p1[tig + 1], 16) : 0u;
                const uint32_t a3 = v1 ? __funnelshift_r(p1[4 + tig], p1[5 + tig], 16) : 0u;
                const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(u.sx[cur][g] + b * 36 + 4 + tig * 4) : 0u;
                const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(u.sx[cur][g] + b * 36 + 20 + tig * 4) : 0u;
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, bv0, bv1);
                if (t0 < T) {
                    const float dx0 = smem_ld_fp16_b2(u.sx[cur][t0] + b * 36);
                    acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                    acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
                }
                if (t1 < T) {
                    const float dx1 = smem_ld_fp16_b2(u.sx[cur][t1] + b * 36);
                    acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                    acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
                }
            }
        } else {
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int b = bs[bi];
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(sw[cur][g] + b * 34 - 2);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(sw[cur][g + 8] + b * 34 - 2);
                const float dw0 = v0 ? __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16))) : 0.0f;
                const float dw1 = v1 ? __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16))) : 0.0f;
                const uint32_t a0 = v0 ? p0[1 + tig] : 0u;
                const uint32_t a2 = v0 ? p0[5 + tig] : 0u;
                const uint32_t a1 = v1 ? p1[1 + tig] : 0u;
                const uint32_t a3 = v1 ? p1[5 + tig] : 0u;
                const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(u.sx[cur][g] + b * 36 + 4 + tig * 4) : 0u;
                const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(u.sx[cur][g] + b * 36 + 20 + tig * 4) : 0u;
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m16n8k32(d, a0, a1, a2, a3, bv0, bv1);
                if (t0 < T) {
                    const float dx0 = smem_ld_fp16_b2(u.sx[cur][t0] + b * 36);
                    acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                    acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
                }
                if (t1 < T) {
                    const float dx1 = smem_ld_fp16_b2(u.sx[cur][t1] + b * 36);
                    acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                    acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
                }
            }
        }
        __syncthreads();
    }

    u.red[(warp * 8 + t0) * 16 + g] = acc[0];
    u.red[(warp * 8 + t1) * 16 + g] = acc[1];
    u.red[(warp * 8 + t0) * 16 + 8 + g] = acc[2];
    u.red[(warp * 8 + t1) * 16 + 8 + g] = acc[3];
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int row = m0 + lr;
        if (row < n_out) {
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) s += u.red[(k * 8 + tk) * 16 + lr];
            y[(size_t) tk * n_out + row] = s;
        }
    }
#else
    (void) weights; (void) x_bytes; (void) y; (void) n_in; (void) n_out; (void) T; (void) m0;
#endif
}

__global__ void __launch_bounds__(256, 2)
dense_i8_tc_q8_k512_kernel(const uint8_t* __restrict__ weights, const uint8_t* __restrict__ x_bytes,
                           float* __restrict__ y, int n_in, int n_out, int T) {
    dense_i8_tc_q8_k512_body(weights, x_bytes, y, n_in, n_out, T, (int) blockIdx.x * 16);
}

struct DenseI8TcQ8MultiArgs {
    const uint8_t* w0;
    const uint8_t* w1;
    const uint8_t* w2;
    float* y0;
    float* y1;
    float* y2;
    int n_out0;
    int n_out1;
    int n_out2;
    int g_end0;
    int g_end1;
    int n_outs;
};

__global__ void __launch_bounds__(256, 2)
dense_i8_tc_q8_multi_k512_kernel(DenseI8TcQ8MultiArgs args, const uint8_t* __restrict__ x_bytes, int n_in, int T) {
    const int bid = (int) blockIdx.x;
    const uint8_t* w;
    float* y;
    int n_out;
    int local_bid;
    if (bid < args.g_end0) {
        w = args.w0; y = args.y0; n_out = args.n_out0; local_bid = bid;
    } else if (args.n_outs <= 2 || bid < args.g_end1) {
        w = args.w1; y = args.y1; n_out = args.n_out1; local_bid = bid - args.g_end0;
    } else {
        w = args.w2; y = args.y2; n_out = args.n_out2; local_bid = bid - args.g_end1;
    }
    dense_i8_tc_q8_k512_body(w, x_bytes, y, n_in, n_out, T, local_bid * 16);
}

static bool dense_i8_tc_k512_hw_ok(int& out_dev) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    out_dev = dev;
    static std::atomic<int> ready[64]{};
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, dense_i8_tc_q8_k512_kernel) == cudaSuccess &&
                        fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

static int dense_i8_tc_k512_mode() {
    static const int env_mode = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_TC_K512");
        if (e == nullptr || e[0] == '\0') return -1;
        return e[0] == '0' ? 0 : 1;
    }();
    return env_mode;
}

static int dense_i8_tc_fuse_mode() {
    static const int mode = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_TC_FUSE");
        if (e == nullptr || e[0] == '\0') return -1;
        return e[0] == '0' ? 0 : 1;
    }();
    return mode;
}

bool dense_i8_tc_q8_small_fuse_enabled() {
    const int mode = dense_i8_tc_fuse_mode();
    return dense_i8_tc_k512_mode() != 0 && (mode == 1 || (mode < 0 && strata::nv8211_current()));
}

// A separate packed copy leaves the original GGUF blocks intact. In-place packing
// replaces them with codes followed by scales, which neither fused kernel reads.
static bool q8_inplace_weights(const void* weights) {
    const int8_t* qs = nullptr;
    return native_q8_0_packed_lookup(weights, &qs, nullptr, nullptr, nullptr) && qs == weights;
}

static bool dense_i8_tc_k512_ok() {
    const int env_mode = dense_i8_tc_k512_mode();
    if (env_mode == 0) return false;
    int dev = 0;
    if (!dense_i8_tc_k512_hw_ok(dev)) return false;
    if (env_mode < 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        const bool on = strata::nv8211_device(dev);
        if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        if (!on) return false;
    }
    return true;
}
// ---- CUDA sm_80+ 0.000000-ULP Exact Single-Weight-Pass Q6_K LM Head Kernel (K=2048, T=1..128) ----
// Exact bit-for-bit match to native_q6_k_mmvq (Q6KTraits):
//   - i2f_small (full-rate FMA pipe) + sub32_bytes (2 ops vs 8) eliminates quarter-rate I2F stalls.
//   - T<=16: stages all 16 rows x 1,680 B via 128-bit cp.async.cg.
//   - T=17..128: streams 2 superblocks (w, w+4) per step in sw[ROWS][2][224] + 0-bank-conflict permuted
//     s_xq[BN][2][64] + s_dx[BN][2][8] (41 KiB static SMEM @ BM=16 BN=64, 1 HBM weight read for T<=64!).
__device__ __forceinline__ float q6k_i2f_small(int p) {
    return __int_as_float(p + 0x4B400000) - 12582912.0f;
}
__device__ __forceinline__ int q6k_sub32_bytes(int x) {
    return (x + 0x60606060) ^ 0x80808080;
}

template <int RW, int TW, int RPW, int NT>
__global__ void __launch_bounds__(RW * TW * 32, (RW * TW <= 8 && RPW * NT <= 16) ? 3 : (RW * TW <= 8 ? 2 : 1)) dense_i8_tc_q6k_exact_k2048_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ y, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kThreads = RW * TW * 32;
    constexpr int ROWS = RW * RPW;
    constexpr size_t kRowBytes = 8u * 210u;   // 1,680 B
    constexpr int kSlabBytes = 1696;          // 106 x 16 B covers any 2-byte aligned 1,680 B row

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int iqs = tid & 31;
    const int rw = (TW == 1) ? warp : (warp / TW);
    const int tw = (TW == 1) ? 0 : (warp % TW);
    const int tok_base = (int) blockIdx.y * (TW * NT) + tw * NT;

    const int m0 = (int) blockIdx.x * ROWS;

    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + (size_t) n_out * kRowBytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    __shared__ alignas(16) uint8_t sw[ROWS][kSlabBytes];

    const bool tile_has_edge = ((m0 == 0) && ((w_lo & 15u) != 0u)) || (m0 + ROWS >= n_out);
    for (int idx = tid; idx < ROWS * 106; idx += kThreads) {
        const int sr = idx / 106;
        const int seg = idx - sr * 106;
        const int gr = m0 + sr;
        const bool ok = gr < n_out;
        const uintptr_t raw = w_lo + (size_t) (ok ? gr : 0) * kRowBytes;
        const uintptr_t base16 = raw & ~uintptr_t(15);
        const uintptr_t addr = base16 + (size_t) seg * 16u;
        const bool full16 = ok && (addr >= w_lo) && (addr + 16u <= w_hi);
        const uintptr_t src = full16 ? addr : safe16;
        const int z = full16 ? 16 : 0;
        const unsigned sm = (unsigned) __cvta_generic_to_shared(&sw[sr][seg * 16]);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(z) : "memory");
    }
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    if (__builtin_expect(tile_has_edge, 0)) {
        for (int idx = tid; idx < ROWS * 106; idx += kThreads) {
            const int sr = idx / 106;
            const int seg = idx - sr * 106;
            const int gr = m0 + sr;
            if (gr < n_out) {
                const uintptr_t raw = w_lo + (size_t) gr * kRowBytes;
                const uintptr_t base16 = raw & ~uintptr_t(15);
                const uintptr_t addr = base16 + (size_t) seg * 16u;
                if ((addr < w_lo) || (addr + 16u > w_hi)) {
                    const uintptr_t lo = addr > raw ? addr : raw;
                    const uintptr_t hi = (addr + 16u) < (raw + kRowBytes) ? (addr + 16u) : (raw + kRowBytes);
                    for (uintptr_t p = lo; p < hi; ++p) {
                        sw[sr][(int) (p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                    }
                }
            }
        }
    }
    __syncthreads();

    if (tok_base >= T) return;

    const int wr_base = rw * RPW;
    const uint8_t* row_p[RPW];
    bool row_ok[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int sr = wr_base + r;
        const int gr = m0 + sr;
        row_ok[r] = gr < n_out;
        const int off = (int) ((w_lo + (size_t) (row_ok[r] ? gr : 0) * kRowBytes) & 15u);
        row_p[r] = &sw[sr][off];
    }

    const int n = iqs >> 4;
    const int rem = iqs & 15;
    const int qhalf = rem >> 3;
    const int w8 = iqs & 7;
    const int b0 = 4 * n + qhalf;
    const int b1 = b0 + 2;
    const int scale_off = 8 * n + (rem >> 2);
    const int vh_shift = 2 * qhalf;
    const int qh_word = 8 * n + w8;

    float acc[RPW][NT];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int lt = 0; lt < NT; ++lt) acc[r][lt] = 0.0f;
    }

#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        const int kb0 = w;
        const int kb1 = w + 4;
        int w0a[RPW], w1a[RPW], w0b[RPW], w1b[RPW];
        float d0[RPW], d1[RPW];
        int sc0a[RPW], sc1a[RPW], sc0b[RPW], sc1b[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (row_ok[r]) {
                const uint8_t* blk0 = row_p[r] + kb0 * 210;
                const uint8_t* blk1 = row_p[r] + kb1 * 210;
                d0[r] = smem_ld_fp16_b2(blk0 + 208);
                d1[r] = smem_ld_fp16_b2(blk1 + 208);
                const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192 + scale_off);
                const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192 + scale_off);
                sc0a[r] = (int) sc0_p[0];
                sc1a[r] = (int) sc0_p[4];
                sc0b[r] = (int) sc1_p[0];
                sc1b[r] = (int) sc1_p[4];
                const uint32_t vl0 = smem_ld32_b2(blk0 + 4 * iqs);
                const uint32_t vh0 = smem_ld32_b2(blk0 + 128 + 4 * qh_word) >> vh_shift;
                w0a[r] = q6k_sub32_bytes((int) ((vl0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x30303030u)));
                w1a[r] = q6k_sub32_bytes((int) (((vl0 >> 4) & 0x0F0F0F0Fu) | (vh0 & 0x30303030u)));
                const uint32_t vl1 = smem_ld32_b2(blk1 + 4 * iqs);
                const uint32_t vh1 = smem_ld32_b2(blk1 + 128 + 4 * qh_word) >> vh_shift;
                w0b[r] = q6k_sub32_bytes((int) ((vl1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x30303030u)));
                w1b[r] = q6k_sub32_bytes((int) (((vl1 >> 4) & 0x0F0F0F0Fu) | (vh1 & 0x30303030u)));
            } else {
                d0[r] = 0.0f; d1[r] = 0.0f;
                sc0a[r] = 0; sc1a[r] = 0; sc0b[r] = 0; sc1b[r] = 0;
                w0a[r] = 0; w1a[r] = 0; w0b[r] = 0; w1b[r] = 0;
            }
        }

        const int xa0 = kb0 * 8 + b0;
        const int xa1 = kb0 * 8 + b1;
        const int xb0 = kb1 * 8 + b0;
        const int xb1 = kb1 * 8 + b1;
#pragma unroll
        for (int lt = 0; lt < NT; ++lt) {
            const int t = tok_base + lt;
            if (t < T) {
                const Q81Block* xt = xq + (size_t) t * 64u;
                const int x0a = __ldg(reinterpret_cast<const int*>(xt[xa0].qs) + w8);
                const int x1a = __ldg(reinterpret_cast<const int*>(xt[xa1].qs) + w8);
                const float dx0a = __low2float(__ldg(&xt[xa0].ds));
                const float dx1a = __low2float(__ldg(&xt[xa1].ds));
                const int x0b = __ldg(reinterpret_cast<const int*>(xt[xb0].qs) + w8);
                const int x1b = __ldg(reinterpret_cast<const int*>(xt[xb1].qs) + w8);
                const float dx0b = __low2float(__ldg(&xt[xb0].ds));
                const float dx1b = __low2float(__ldg(&xt[xb1].ds));
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    float s0 = 0.0f;
                    s0 += dx0a * q6k_i2f_small(__dp4a(w0a[r], x0a, 0) * sc0a[r]);
                    s0 += dx1a * q6k_i2f_small(__dp4a(w1a[r], x1a, 0) * sc1a[r]);
                    float s1 = 0.0f;
                    s1 += dx0b * q6k_i2f_small(__dp4a(w0b[r], x0b, 0) * sc0b[r]);
                    s1 += dx1b * q6k_i2f_small(__dp4a(w1b[r], x1b, 0) * sc1b[r]);
                    float sw_v = 0.0f;
                    sw_v += d0[r] * s0;
                    sw_v += d1[r] * s1;
                    acc[r][lt] = (w == 0) ? sw_v : __fadd_rn(acc[r][lt], sw_v);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (row_ok[r]) {
            const int gr = m0 + wr_base + r;
#pragma unroll
            for (int lt = 0; lt < NT; ++lt) {
                const int t = tok_base + lt;
                if (t < T) {
                    float v = acc[r][lt];
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                    if (iqs == 0) y[(size_t) t * (size_t) n_out + (size_t) gr] = v;
                }
            }
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_out; (void) T;
#endif
}

// High-throughput 0.000000-ULP exact Q6_K K=2048 kernel for T=33..128 (e.g. LM head 248,320 x 2,048):
//   - 512 threads = 16 warps (RW=4 row-pairs x TW=4 token-quarters of 16 tokens) -> 8 rows/CTA, BN=64 in 1 weight pass!
//   - acc[2][16] = 32 floats with compile-time #pragma unroll NT=16 -> 0 bytes local stack spill!
//   - Stages 2 super-blocks (kb0=w, kb1=w+4) of 8 rows (3.5 KiB) via cp.async.cg overlapped with 64-tok xq staging
//     into 0-bank-conflict SMEM sx_q[64][16][8] + sx_d[64][16] (34.8 KiB -> 38.4 KiB total < 48 KiB static SMEM).
//   - Exact same per-lane s0/s1/sw_v/__fadd_rn/xor-reduction arithmetic as native_q6_k_mmvq (0.000000 ULP!).
__global__ void __launch_bounds__(512, 1) dense_i8_tc_q6k_exact_k2048_wide_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ y, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kThreads = 512;
    constexpr int ROWS = 8;
    constexpr int RPW = 2;
    constexpr int NT = 16;
    constexpr int BN = 64;
    constexpr size_t kRowBytes = 8u * 210u;

    const int blk_t0 = (int) blockIdx.y * BN;
    if (blk_t0 >= T) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..15
    const int iqs = tid & 31;    // 0..31
    const int rw = warp >> 2;    // 0..3 (each handles 2 rows -> 8 rows/CTA)
    const int tw = warp & 3;     // 0..3 (each handles 16 tokens -> 64 tokens/CTA)
    const int m0 = (int) blockIdx.x * ROWS;
    const int tok_base = blk_t0 + tw * NT;

    // Static SMEM = 3,584 + 32,768 + 2,048 = 38,400 B (37.5 KiB < 48 KiB).
    __shared__ alignas(16) uint8_t sw[ROWS][2][224];
    __shared__ alignas(16) int sx_q[BN][16][8];
    __shared__ alignas(16) __half sx_d[BN][16];

    const uintptr_t w_lo = reinterpret_cast<uintptr_t>(weights);
    const uintptr_t w_hi = w_lo + (size_t) n_out * kRowBytes;
    const uintptr_t safe16 = (w_lo + 15u) & ~uintptr_t(15);

    const int wr_base = rw * RPW;
    bool row_ok[RPW];
    int row_gr[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        row_gr[r] = m0 + wr_base + r;
        row_ok[r] = row_gr[r] < n_out;
    }

    const int n = iqs >> 4;
    const int rem = iqs & 15;
    const int qhalf = rem >> 3;
    const int w8 = iqs & 7;
    // Swizzled slot = (b & 1) | (((b >> 2) & 1) << 1) | (((b >> 1) & 1) << 2) | (b & 8):
    // maps b0={0,1,4,5} -> slots {0,1,2,3} and b1={2,3,6,7} -> slots {4,5,6,7} -> 0-way SMEM bank conflicts!
    const int s0a = 2 * n + qhalf;       // 0..3 (for kb0 b0)
    const int s1a = s0a + 4;             // 4..7 (for kb0 b1)
    const int s0b = s0a + 8;             // 8..11 (for kb1 b0)
    const int s1b = s1a + 8;             // 12..15 (for kb1 b1)
    const int scale_off = 8 * n + (rem >> 2);
    const int vh_shift = 2 * qhalf;
    const int qh_word = 8 * n + w8;

    float acc[RPW][NT];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int lt = 0; lt < NT; ++lt) acc[r][lt] = 0.0f;
    }

#pragma unroll 1
    for (int w = 0; w < 4; ++w) {
        const int kb0 = w;
        const int kb1 = w + 4;

        // 1. Async-stage kb0 and kb1 for all 8 rows (8 * 2 * 14 = 224 16B segments < 512 threads -> 1 seg/thread!).
        if (tid < ROWS * 2 * 14) {
            const int sr = tid / 28;
            const int rem28 = tid - sr * 28;
            const int which = rem28 / 14;
            const int seg = rem28 - which * 14;
            const int gr = m0 + sr;
            const bool ok = gr < n_out;
            const int kb = which == 0 ? kb0 : kb1;
            const uintptr_t raw = w_lo + (size_t) (ok ? gr : 0) * kRowBytes + (size_t) kb * 210u;
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + (size_t) seg * 16u;
            const bool full16 = ok && (addr >= w_lo) && (addr + 16u <= w_hi);
            const uintptr_t src = full16 ? addr : safe16;
            const unsigned sm = (unsigned) __cvta_generic_to_shared(&sw[sr][which][seg * 16]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(full16 ? 16 : 0) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");

        // 2. Stage 64 tokens x 16 Q8_1 blocks (1,024 blocks = 2 blocks/thread) overlapped with sw cp.async.cg!
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * kThreads + tid;
            const int lt = idx >> 4;     // 0..63
            const int b = idx & 15;      // 0..15 (0..7 -> kb0, 8..15 -> kb1)
            const int slot = (b & 1) | (((b >> 2) & 1) << 1) | (((b >> 1) & 1) << 2) | (b & 8);
            const int t_glob = blk_t0 + lt;
            if (t_glob < T) {
                const int xb = ((b < 8) ? (kb0 * 8 + b) : (kb1 * 8 + (b - 8)));
                const Q81Block& blk = xq[(size_t) t_glob * 64u + (size_t) xb];
                sx_d[lt][slot] = __low2half(blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                *reinterpret_cast<uint4*>(&sx_q[lt][slot][0]) = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                *reinterpret_cast<uint4*>(&sx_q[lt][slot][4]) = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                sx_d[lt][slot] = __ushort_as_half(0u);
                *reinterpret_cast<uint4*>(&sx_q[lt][slot][0]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sx_q[lt][slot][4]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        asm volatile("cp.async.wait_group 0;" ::: "memory");
        // Rare unaligned head/tail edge repair (first or last row of tensor only).
        if (__builtin_expect((m0 == 0 && (w_lo & 15u) != 0u) || (m0 + ROWS >= n_out && (w_hi & 15u) != 0u), 0)) {
            if (tid < ROWS * 2 * 14) {
                const int sr = tid / 28;
                const int rem28 = tid - sr * 28;
                const int which = rem28 / 14;
                const int seg = rem28 - which * 14;
                const int gr = m0 + sr;
                if (gr < n_out) {
                    const int kb = which == 0 ? kb0 : kb1;
                    const uintptr_t raw = w_lo + (size_t) gr * kRowBytes + (size_t) kb * 210u;
                    const uintptr_t base16 = raw & ~uintptr_t(15);
                    const uintptr_t addr = base16 + (size_t) seg * 16u;
                    if ((addr < w_lo) || (addr + 16u > w_hi)) {
                        const uintptr_t lo = addr > raw ? addr : raw;
                        const uintptr_t hi = (addr + 16u) < (raw + 210u) ? (addr + 16u) : (raw + 210u);
                        for (uintptr_t p = lo; p < hi; ++p) {
                            sw[sr][which][(int) (p - base16)] = *reinterpret_cast<const uint8_t*>(p);
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (tok_base < T) {
            int w0a[RPW], w1a[RPW], w0b[RPW], w1b[RPW];
            float d0[RPW], d1[RPW];
            int sc0a[RPW], sc1a[RPW], sc0b[RPW], sc1b[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (row_ok[r]) {
                    const int sr = wr_base + r;
                    const int off0 = (int) ((w_lo + (size_t) row_gr[r] * kRowBytes + (size_t) kb0 * 210u) & 15u);
                    const int off1 = (int) ((w_lo + (size_t) row_gr[r] * kRowBytes + (size_t) kb1 * 210u) & 15u);
                    const uint8_t* blk0 = &sw[sr][0][off0];
                    const uint8_t* blk1 = &sw[sr][1][off1];
                    d0[r] = smem_ld_fp16_b2(blk0 + 208);
                    d1[r] = smem_ld_fp16_b2(blk1 + 208);
                    const int8_t* sc0_p = reinterpret_cast<const int8_t*>(blk0 + 192 + scale_off);
                    const int8_t* sc1_p = reinterpret_cast<const int8_t*>(blk1 + 192 + scale_off);
                    sc0a[r] = (int) sc0_p[0];
                    sc1a[r] = (int) sc0_p[4];
                    sc0b[r] = (int) sc1_p[0];
                    sc1b[r] = (int) sc1_p[4];
                    const uint32_t vl0 = smem_ld32_b2(blk0 + 4 * iqs);
                    const uint32_t vh0 = smem_ld32_b2(blk0 + 128 + 4 * qh_word) >> vh_shift;
                    w0a[r] = q6k_sub32_bytes((int) ((vl0 & 0x0F0F0F0Fu) | ((vh0 << 4) & 0x30303030u)));
                    w1a[r] = q6k_sub32_bytes((int) (((vl0 >> 4) & 0x0F0F0F0Fu) | (vh0 & 0x30303030u)));
                    const uint32_t vl1 = smem_ld32_b2(blk1 + 4 * iqs);
                    const uint32_t vh1 = smem_ld32_b2(blk1 + 128 + 4 * qh_word) >> vh_shift;
                    w0b[r] = q6k_sub32_bytes((int) ((vl1 & 0x0F0F0F0Fu) | ((vh1 << 4) & 0x30303030u)));
                    w1b[r] = q6k_sub32_bytes((int) (((vl1 >> 4) & 0x0F0F0F0Fu) | (vh1 & 0x30303030u)));
                } else {
                    d0[r] = 0.0f; d1[r] = 0.0f;
                    sc0a[r] = 0; sc1a[r] = 0; sc0b[r] = 0; sc1b[r] = 0;
                    w0a[r] = 0; w1a[r] = 0; w0b[r] = 0; w1b[r] = 0;
                }
            }

            const int lt_off = tw * NT;
#pragma unroll
            for (int lt = 0; lt < NT; ++lt) {
                const int s_lt = lt_off + lt;
                const int x0a = sx_q[s_lt][s0a][w8];
                const int x1a = sx_q[s_lt][s1a][w8];
                const float dx0a = __half2float(sx_d[s_lt][s0a]);
                const float dx1a = __half2float(sx_d[s_lt][s1a]);
                const int x0b = sx_q[s_lt][s0b][w8];
                const int x1b = sx_q[s_lt][s1b][w8];
                const float dx0b = __half2float(sx_d[s_lt][s0b]);
                const float dx1b = __half2float(sx_d[s_lt][s1b]);
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    float s0 = 0.0f;
                    s0 += dx0a * q6k_i2f_small(__dp4a(w0a[r], x0a, 0) * sc0a[r]);
                    s0 += dx1a * q6k_i2f_small(__dp4a(w1a[r], x1a, 0) * sc1a[r]);
                    float s1 = 0.0f;
                    s1 += dx0b * q6k_i2f_small(__dp4a(w0b[r], x0b, 0) * sc0b[r]);
                    s1 += dx1b * q6k_i2f_small(__dp4a(w1b[r], x1b, 0) * sc1b[r]);
                    float sw_v = 0.0f;
                    sw_v += d0[r] * s0;
                    sw_v += d1[r] * s1;
                    acc[r][lt] = (w == 0) ? sw_v : __fadd_rn(acc[r][lt], sw_v);
                }
            }
        }
        __syncthreads();
    }

    if (tok_base < T) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (row_ok[r]) {
                const int gr = row_gr[r];
#pragma unroll
                for (int lt = 0; lt < NT; ++lt) {
                    const int t = tok_base + lt;
                    if (t < T) {
                        float v = acc[r][lt];
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                        if (iqs == 0) y[(size_t) t * (size_t) n_out + (size_t) gr] = v;
                    }
                }
            }
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_out; (void) T;
#endif
}

// ---- CUDA sm_80+ 0.000000-ULP High-Bandwidth Swizzled INT8 TC Q8_0 Dense Kernel (n_in % 256 == 0, T=1..128) ----
// Matches SmallTraits<Q80Block, 8> (native_q8_0_mmvq) bit-for-bit at full HBM bandwidth:
//   - TW token warp groups x 8 b8 warps (256t for TW=1 BN<=32, 512t for TW=2 BN=64 -> 1 weight pass @ T=64!).
//   - 128-bit cp.async.cg weights + 0-bank-conflict XOR-swizzled xq4 + transposed half2 dx[b8][t0].
//   - Aligned 32-bit SMEM weight loads (direct LDS.32 for odd b8, __funnelshift_r for even b8: zero smem_ld32_b2!).
//   - KMODE=1 (chunks<=4, K=512): zero sw_w overhead.
//   - KMODE=2 (chunks==8, K=2048): stages both (w, w+4) chunks at once and loops q4 outside it=0..1 so
//     sw_w is only [NTILES][4] (16 floats -> 80 floats total -> zero register spills even at 512t BN=64!).
//   - KMODE=0 (general chunks>4, e.g. K=4096): double-buffered sw[2] + xq4[1], BN<=32 (256t).
template <int TW, int NTILES, int KMODE>
__global__ void __launch_bounds__(TW * 256, (TW == 1 && NTILES <= 2) ? 2 : 1) dense_i8_tc_q8_exact_swiz_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ y, int n_in, int n_out, int T) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kThreads = TW * 256;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;
    constexpr int XBUFS = (KMODE == 2) ? 2 : 1;

    const int blk_t0 = (int) blockIdx.y * BN;
    if (blk_t0 >= T) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int b8 = warp & 7;      // 0..7
    const int tw = warp >> 3;     // 0..TW-1
    const int lane = tid & 31;
    const int g = lane >> 2;      // 0..7
    const int tig = lane & 3;     // 0..3
    const int lt_base = tw * BN_W;
    const int tok_base = blk_t0 + lt_base;

    const int m0 = (int) blockIdx.x * 16;
    const int r0 = m0 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const int chunks = n_in >> 8;
    const int nb32 = n_in >> 5;
    const size_t rbytes = (size_t) chunks * 272u;
    const int nw_act = (chunks < 4) ? chunks : 4;

    constexpr int kRedChunk = (BN_W < 16) ? BN_W : 16;
    __shared__ union {
        struct {
            alignas(16) uint8_t sw[2][16][272];
            alignas(16) uint4 xq4[XBUFS][BN * 16];
            alignas(16) __half dx[XBUFS][8][BN];
        } k;
        struct {
            float red[8][kRedChunk][16];
            float sq4[4][kRedChunk][16];
        } r;
    } u;

    auto stage_w = [&](int chunk, int slot) {
        const size_t coff = (size_t) chunk * 272u;
        if (tid < 256) {
            const int w_row = tid >> 4;
            const int w_seg = tid & 15;
            const bool ok = (m0 + w_row) < n_out;
            const uint8_t* src = weights + (size_t) (ok ? (m0 + w_row) : 0) * rbytes + coff + (size_t) w_seg * 16u;
            const unsigned sm = (unsigned) __cvta_generic_to_shared(&u.k.sw[slot][w_row][w_seg * 16]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(ok ? 16 : 0) : "memory");
        } else if (tid < 272) {
            const int lr = tid - 256;
            const bool ok = (m0 + lr) < n_out;
            const uint8_t* src = weights + (size_t) (ok ? (m0 + lr) : 0) * rbytes + coff + 256u;
            const unsigned sm = (unsigned) __cvta_generic_to_shared(&u.k.sw[slot][lr][256]);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(ok ? 16 : 0) : "memory");
        }
        if constexpr (kThreads == 256) {
            if (tid < 16) {
                const bool ok = (m0 + tid) < n_out;
                const uint8_t* src = weights + (size_t) (ok ? (m0 + tid) : 0) * rbytes + coff + 256u;
                const unsigned sm = (unsigned) __cvta_generic_to_shared(&u.k.sw[slot][tid][256]);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(ok ? 16 : 0) : "memory");
            }
        }
    };

    auto stage_x = [&](int chunk, int xslot) {
        const int kb0 = chunk << 3;
        for (int idx = tid; idx < BN * 8; idx += kThreads) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            const int bs = b ^ (tk & 7);
            const int t_glob = blk_t0 + tk;
            if (t_glob < T) {
                const Q81Block& blk = xq[(size_t) t_glob * (size_t) nb32 + (size_t) (kb0 + b)];
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
                u.k.dx[xslot][b][tk] = __low2half(blk.ds);
                u.k.xq4[xslot][tk * 16 + bs] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                u.k.xq4[xslot][tk * 16 + 8 + bs] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.k.dx[xslot][b][tk] = __ushort_as_half(0u);
                u.k.xq4[xslot][tk * 16 + bs] = make_uint4(0u, 0u, 0u, 0u);
                u.k.xq4[xslot][tk * 16 + 8 + bs] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto load_a_q4 = [&](const uint8_t* blk0, const uint8_t* blk1, int q4, uint32_t& a0, uint32_t& a1) {
        a0 = 0u;
        a1 = 0u;
        if (tig < 2) {
            const int widx = q4 * 2 + tig;
            if (b8 & 1) {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0 + 2);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1 + 2);
                a0 = v0 ? p0[widx] : 0u;
                a1 = v1 ? p1[widx] : 0u;
            } else {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(blk0);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(blk1);
                a0 = v0 ? __funnelshift_r(p0[widx], p0[widx + 1], 16) : 0u;
                a1 = v1 ? __funnelshift_r(p1[widx], p1[widx + 1], 16) : 0u;
            }
        }
    };

    float acc[4][NTILES][4];
#pragma unroll
    for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[q4][nt][0] = 0.f; acc[q4][nt][1] = 0.f; acc[q4][nt][2] = 0.f; acc[q4][nt][3] = 0.f;
        }

    const int bs = b8 ^ g;

    if constexpr (KMODE == 1) {
        // chunks <= 4 (e.g. K=512): each w has 1 chunk -> zero sw_w array!
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
        for (int w = 0; w < nw_act; ++w) {
            const int cur = w & 1;
            stage_x(w, 0);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (w + 1 < nw_act) {
                stage_w(w + 1, cur ^ 1);
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
            if (tok_base < T) {
                const uint8_t* blk0 = u.k.sw[cur][g] + b8 * 34;
                const uint8_t* blk1 = u.k.sw[cur][g + 8] + b8 * 34;
                const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(u.k.xq4[0]);
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    uint32_t a0, a1;
                    load_a_q4(blk0, blk1, q4, a0, a1);
                    const int q4_hi = (q4 >> 1) * 8;
                    const int q4_lo = (q4 & 1) * 2 + tig;
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = lt_base + nt * 8 + g;
                        const uint32_t bv = (tig < 2) ? s_xq32[(tg * 16 + q4_hi + bs) * 4 + q4_lo] : 0u;
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, bv);
                        const int t0 = lt_base + nt * 8 + 2 * tig;
                        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[0][b8][t0]));
                        const float v00 = (dw0 * dx01.x) * (float) d[0];
                        const float v01 = (dw0 * dx01.y) * (float) d[1];
                        const float v10 = (dw1 * dx01.x) * (float) d[2];
                        const float v11 = (dw1 * dx01.y) * (float) d[3];
                        acc[q4][nt][0] = (w == 0) ? v00 : __fadd_rn(acc[q4][nt][0], v00);
                        acc[q4][nt][1] = (w == 0) ? v01 : __fadd_rn(acc[q4][nt][1], v01);
                        acc[q4][nt][2] = (w == 0) ? v10 : __fadd_rn(acc[q4][nt][2], v10);
                        acc[q4][nt][3] = (w == 0) ? v11 : __fadd_rn(acc[q4][nt][3], v11);
                    }
                }
            }
            __syncthreads();
        }
    } else if constexpr (KMODE == 2) {
        // chunks == 8 (K=2048): stage both (w, w+4) at once, loop q4 outside it=0..1 -> sw_w is scalar!
#pragma unroll 1
        for (int w = 0; w < 4; ++w) {
            stage_w(w, 0);
            stage_w(w + 4, 1);
            asm volatile("cp.async.commit_group;" ::: "memory");
            stage_x(w, 0);
            stage_x(w + 4, 1);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();

            if (tok_base < T) {
                const uint8_t* blk0_a = u.k.sw[0][g] + b8 * 34;
                const uint8_t* blk1_a = u.k.sw[0][g + 8] + b8 * 34;
                const uint8_t* blk0_b = u.k.sw[1][g] + b8 * 34;
                const uint8_t* blk1_b = u.k.sw[1][g + 8] + b8 * 34;
                const float dw0_a = v0 ? smem_ld_fp16_b2(blk0_a) : 0.0f;
                const float dw1_a = v1 ? smem_ld_fp16_b2(blk1_a) : 0.0f;
                const float dw0_b = v0 ? smem_ld_fp16_b2(blk0_b) : 0.0f;
                const float dw1_b = v1 ? smem_ld_fp16_b2(blk1_b) : 0.0f;
                const uint32_t* const s_xq32_a = reinterpret_cast<const uint32_t*>(u.k.xq4[0]);
                const uint32_t* const s_xq32_b = reinterpret_cast<const uint32_t*>(u.k.xq4[1]);
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    const int q4_hi = (q4 >> 1) * 8;
                    const int q4_lo = (q4 & 1) * 2 + tig;
                    uint32_t a0_a, a1_a, a0_b, a1_b;
                    load_a_q4(blk0_a, blk1_a, q4, a0_a, a1_a);
                    load_a_q4(blk0_b, blk1_b, q4, a0_b, a1_b);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = lt_base + nt * 8 + g;
                        const int xoff = (tg * 16 + q4_hi + bs) * 4 + q4_lo;
                        const int t0 = lt_base + nt * 8 + 2 * tig;
                        const uint32_t bv_a = (tig < 2) ? s_xq32_a[xoff] : 0u;
                        const uint32_t bv_b = (tig < 2) ? s_xq32_b[xoff] : 0u;
                        int32_t da[4] = {0, 0, 0, 0};
                        int32_t db[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(da, a0_a, a1_a, bv_a);
                        mma_s8_m16n8k16(db, a0_b, a1_b, bv_b);
                        const float2 dxa = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[0][b8][t0]));
                        const float2 dxb = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[1][b8][t0]));
                        float sw0 = 0.0f, sw1 = 0.0f, sw2 = 0.0f, sw3 = 0.0f;
                        sw0 += (dw0_a * dxa.x) * (float) da[0];
                        sw1 += (dw0_a * dxa.y) * (float) da[1];
                        sw2 += (dw1_a * dxa.x) * (float) da[2];
                        sw3 += (dw1_a * dxa.y) * (float) da[3];
                        sw0 += (dw0_b * dxb.x) * (float) db[0];
                        sw1 += (dw0_b * dxb.y) * (float) db[1];
                        sw2 += (dw1_b * dxb.x) * (float) db[2];
                        sw3 += (dw1_b * dxb.y) * (float) db[3];
                        acc[q4][nt][0] = (w == 0) ? sw0 : __fadd_rn(acc[q4][nt][0], sw0);
                        acc[q4][nt][1] = (w == 0) ? sw1 : __fadd_rn(acc[q4][nt][1], sw1);
                        acc[q4][nt][2] = (w == 0) ? sw2 : __fadd_rn(acc[q4][nt][2], sw2);
                        acc[q4][nt][3] = (w == 0) ? sw3 : __fadd_rn(acc[q4][nt][3], sw3);
                    }
                }
            }
            __syncthreads();
        }
    } else {
        // General chunks > 4 (e.g. K=4096): double-buffered sw[2] + xq4[1], TW=1 (256t).
        stage_w(0, 0);
        asm volatile("cp.async.commit_group;" ::: "memory");
        int slot = 0;
        for (int w = 0; w < nw_act; ++w) {
            float sw_w[4][NTILES][4];
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    sw_w[q4][nt][0] = 0.f; sw_w[q4][nt][1] = 0.f; sw_w[q4][nt][2] = 0.f; sw_w[q4][nt][3] = 0.f;
                }
            for (int chunk = w; chunk < chunks; chunk += 4) {
                const int cur = slot;
                stage_x(chunk, 0);
                asm volatile("cp.async.wait_group 0;" ::: "memory");
                __syncthreads();
                const int next_chunk = (chunk + 4 < chunks) ? (chunk + 4) : ((w + 1 < nw_act) ? (w + 1) : -1);
                if (next_chunk >= 0) {
                    stage_w(next_chunk, cur ^ 1);
                    asm volatile("cp.async.commit_group;" ::: "memory");
                }
                if (tok_base < T) {
                    const uint8_t* blk0 = u.k.sw[cur][g] + b8 * 34;
                    const uint8_t* blk1 = u.k.sw[cur][g + 8] + b8 * 34;
                    const float dw0 = v0 ? smem_ld_fp16_b2(blk0) : 0.0f;
                    const float dw1 = v1 ? smem_ld_fp16_b2(blk1) : 0.0f;
                    const uint32_t* const s_xq32 = reinterpret_cast<const uint32_t*>(u.k.xq4[0]);
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4) {
                        uint32_t a0, a1;
                        load_a_q4(blk0, blk1, q4, a0, a1);
                        const int q4_hi = (q4 >> 1) * 8;
                        const int q4_lo = (q4 & 1) * 2 + tig;
#pragma unroll
                        for (int nt = 0; nt < NTILES; ++nt) {
                            const int tg = lt_base + nt * 8 + g;
                            const uint32_t bv = (tig < 2) ? s_xq32[(tg * 16 + q4_hi + bs) * 4 + q4_lo] : 0u;
                            int32_t d[4] = {0, 0, 0, 0};
                            mma_s8_m16n8k16(d, a0, a1, bv);
                            const int t0 = lt_base + nt * 8 + 2 * tig;
                            const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&u.k.dx[0][b8][t0]));
                            sw_w[q4][nt][0] += (dw0 * dx01.x) * (float) d[0];
                            sw_w[q4][nt][1] += (dw0 * dx01.y) * (float) d[1];
                            sw_w[q4][nt][2] += (dw1 * dx01.x) * (float) d[2];
                            sw_w[q4][nt][3] += (dw1 * dx01.y) * (float) d[3];
                        }
                    }
                }
                slot ^= 1;
                __syncthreads();
            }
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        acc[q4][nt][k] = (w == 0) ? sw_w[q4][nt][k] : __fadd_rn(acc[q4][nt][k], sw_w[q4][nt][k]);
        }
    }

    // Exact xor-16,8,4 (over b8=0..7) then xor-2,1 (over q4=0..3) reduction in compact 16-tok chunks (12 KiB union!).
    constexpr int kRedTiles = kRedChunk >> 3;
#pragma unroll
    for (int tw_i = 0; tw_i < TW; ++tw_i) {
#pragma unroll
        for (int nt_base = 0; nt_base < NTILES; nt_base += kRedTiles) {
            const int g_t0 = blk_t0 + tw_i * BN_W + nt_base * 8;
            const int g_tcnt = (g_t0 < T) ? ((T - g_t0 < kRedChunk) ? (T - g_t0) : kRedChunk) : 0;
            if (g_tcnt > 0) {
#pragma unroll
                for (int q4 = 0; q4 < 4; ++q4) {
                    if (tw == tw_i) {
#pragma unroll
                        for (int nti = 0; nti < kRedTiles; ++nti) {
                            const int nt = nt_base + nti;
                            const int lt0 = nti * 8 + 2 * tig;
                            const int lt1 = lt0 + 1;
                            u.r.red[b8][lt0][g] = acc[q4][nt][0];
                            u.r.red[b8][lt1][g] = acc[q4][nt][1];
                            u.r.red[b8][lt0][8 + g] = acc[q4][nt][2];
                            u.r.red[b8][lt1][8 + g] = acc[q4][nt][3];
                        }
                    }
                    __syncthreads();
                    for (int idx = tid; idx < g_tcnt * 16; idx += kThreads) {
                        const int lt = idx >> 4;
                        const int lr = idx & 15;
                        const float p0 = __fadd_rn(u.r.red[0][lt][lr], u.r.red[4][lt][lr]);
                        const float p1 = __fadd_rn(u.r.red[1][lt][lr], u.r.red[5][lt][lr]);
                        const float p2 = __fadd_rn(u.r.red[2][lt][lr], u.r.red[6][lt][lr]);
                        const float p3 = __fadd_rn(u.r.red[3][lt][lr], u.r.red[7][lt][lr]);
                        u.r.sq4[q4][lt][lr] = __fadd_rn(__fadd_rn(p0, p2), __fadd_rn(p1, p3));
                    }
                    __syncthreads();
                }
                for (int idx = tid; idx < g_tcnt * 16; idx += kThreads) {
                    const int lt = idx >> 4;
                    const int lr = idx & 15;
                    const int row = m0 + lr;
                    if (row < n_out) {
                        const float s0 = __fadd_rn(u.r.sq4[0][lt][lr], u.r.sq4[2][lt][lr]);
                        const float s1 = __fadd_rn(u.r.sq4[1][lt][lr], u.r.sq4[3][lt][lr]);
                        y[(size_t) (g_t0 + lt) * (size_t) n_out + (size_t) row] = __fadd_rn(s0, s1);
                    }
                }
                if (nt_base + kRedTiles < NTILES || tw_i + 1 < TW) __syncthreads();
            }
        }
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

static bool dense_i8_tc_exact_cuda_hw_ok() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    static std::atomic<int> ready[64]{};
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        cudaFuncAttributes fa0{}, fa1{}, fa2{}, fa3{};
        const bool ok = cudaFuncGetAttributes(&fa0, dense_i8_tc_q6k_exact_k2048_wide_kernel) == cudaSuccess &&
                        fa0.binaryVersion >= 80 && fa0.ptxVersion >= 80 &&
                        cudaFuncGetAttributes(&fa1, dense_i8_tc_q8_exact_swiz_kernel<2, 4, 2>) == cudaSuccess &&
                        fa1.binaryVersion >= 80 && fa1.ptxVersion >= 80 &&
                        cudaFuncGetAttributes(&fa2, dense_i8_tc_q8_exact_swiz_kernel<2, 4, 1>) == cudaSuccess &&
                        fa2.binaryVersion >= 80 && fa2.ptxVersion >= 80 &&
                        cudaFuncGetAttributes(&fa3, dense_i8_tc_q8_exact_swiz_kernel<1, 4, 0>) == cudaSuccess &&
                        fa3.binaryVersion >= 80 && fa3.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}
#endif

bool dense_i8_tc_mmvq_exact_cuda(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                                 int n_in, int n_out, int T, void* stream) {
#if !defined(__HIPCC__)
    if (weights == nullptr || x_q8_1 == nullptr || y == nullptr || T < 1 || T > 128 || n_out <= 0 || n_in <= 0)
        return false;
    if ((n_in % 256) != 0 || !dense_i8_tc_exact_cuda_hw_ok()) return false;
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);

    if (ggml_type == kTypeQ6_K && n_in == 2048) {
        if (T <= 8) {
            dense_i8_tc_q6k_exact_k2048_kernel<8, 1, 2, 8><<<dim3((unsigned) ((n_out + 15) / 16), 1u), 256, 0, s>>>(w, xq, y, n_out, T);
        } else if (T <= 16) {
            dense_i8_tc_q6k_exact_k2048_kernel<4, 2, 4, 8><<<dim3((unsigned) ((n_out + 15) / 16), 1u), 256, 0, s>>>(w, xq, y, n_out, T);
        } else if (T <= 32) {
            dense_i8_tc_q6k_exact_k2048_kernel<2, 4, 4, 8><<<dim3((unsigned) ((n_out + 7) / 8), 1u), 256, 0, s>>>(w, xq, y, n_out, T);
        } else {
            const unsigned grid_m = (unsigned) ((n_out + 7) / 8);
            const unsigned grid_t = (unsigned) ((T + 63) / 64);
            dense_i8_tc_q6k_exact_k2048_wide_kernel<<<dim3(grid_m, grid_t), 512, 0, s>>>(w, xq, y, n_out, T);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if (ggml_type == kTypeQ8_0 && (((uintptr_t) w & 15u) == 0)) {
        const unsigned grid_m = (unsigned) ((n_out + 15) / 16);
        const int chunks = n_in >> 8;
        if (chunks <= 4) {
            if (T <= 8)       dense_i8_tc_q8_exact_swiz_kernel<1, 1, 1><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 16) dense_i8_tc_q8_exact_swiz_kernel<1, 2, 1><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 32) dense_i8_tc_q8_exact_swiz_kernel<1, 4, 1><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (n_out >= 2048) dense_i8_tc_q8_exact_swiz_kernel<2, 4, 1><<<dim3(grid_m, (unsigned) ((T + 63) / 64)), 512, 0, s>>>(w, xq, y, n_in, n_out, T);
            else              dense_i8_tc_q8_exact_swiz_kernel<1, 4, 1><<<dim3(grid_m, (unsigned) ((T + 31) / 32)), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (chunks == 8) {
            if (T <= 8)       dense_i8_tc_q8_exact_swiz_kernel<1, 1, 2><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 16) dense_i8_tc_q8_exact_swiz_kernel<1, 2, 2><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 32) dense_i8_tc_q8_exact_swiz_kernel<1, 4, 2><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (n_out >= 2048) dense_i8_tc_q8_exact_swiz_kernel<2, 4, 2><<<dim3(grid_m, (unsigned) ((T + 63) / 64)), 512, 0, s>>>(w, xq, y, n_in, n_out, T);
            else              dense_i8_tc_q8_exact_swiz_kernel<1, 4, 2><<<dim3(grid_m, (unsigned) ((T + 31) / 32)), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else {
            if (T <= 8)       dense_i8_tc_q8_exact_swiz_kernel<1, 1, 0><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 16) dense_i8_tc_q8_exact_swiz_kernel<1, 2, 0><<<dim3(grid_m, 1u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else              dense_i8_tc_q8_exact_swiz_kernel<1, 4, 0><<<dim3(grid_m, (unsigned) ((T + 31) / 32)), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    return false;
#else
    (void) ggml_type; (void) weights; (void) x_q8_1; (void) y; (void) n_in; (void) n_out; (void) T; (void) stream;
    return false;
#endif
}

bool dense_i8_tc_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int T, void* stream) {
    if (!dense_i8_tc_supported() || !dense_i8_tc_type_ok(ggml_type)) return false;
    if (weights == nullptr || x_q8_1 == nullptr || y == nullptr || T < 1 || T > 128 || n_out <= 0 || n_in <= 0)
        return false;
    const int align_k = (ggml_type == kTypeQ8_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((n_in % align_k) != 0) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
#if defined(__HIPCC__)
    if (T > 64) {
        const auto* xq_all = reinterpret_cast<const Q81Block*>(x_q8_1);
        const size_t x_col_blk = (size_t) (n_in >> 5);
        for (int t0 = 0; t0 < T; t0 += 64) {
            const int nt = (T - t0 > 64) ? 64 : (T - t0);
            if (!r97_dense::launch(ggml_type, weights, xq_all + (size_t) t0 * x_col_blk,
                                   y + (size_t) t0 * (size_t) n_out, n_in, n_out, nt, s))
                return false;
        }
        return true;
    }
    return r97_dense::launch(ggml_type, weights, x_q8_1, y, n_in, n_out, T, s);
#else
    if ((strata::core::kqp_cuda_exact() || strata::core::kqp_parallel_exact()) &&
        (ggml_type == kTypeQ8_0 || ggml_type == kTypeQ6_K)) {
        if (dense_i8_tc_mmvq_exact_cuda(ggml_type, weights, x_q8_1, y, n_in, n_out, T, stream)) {
            return true;
        }
    }
    if (T > 64) {
        const auto* xq_all = reinterpret_cast<const Q81Block*>(x_q8_1);
        const size_t x_col_blk = (size_t) (n_in >> 5);
        for (int t0 = 0; t0 < T; t0 += 64) {
            const int nt = (T - t0 > 64) ? 64 : (T - t0);
            if (!dense_i8_tc_mmvq(ggml_type, weights, xq_all + (size_t) t0 * x_col_blk,
                                  y + (size_t) t0 * (size_t) n_out, n_in, n_out, nt, stream))
                return false;
        }
        return true;
    }
    const unsigned grid = (unsigned) ((n_out + 15) / 16);
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);

#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 32)
    if (T > 32 && dense_i8_tc_l2act_ok(ggml_type, w, xq, n_in, T)) {
        dense_i8_tc_l2act_kernel<8><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }
#endif
    static const bool q8_smem = [] {
        const char* e = std::getenv("STRATA_Q8_SMEM");
        return !(e != nullptr && e[0] == '0');
    }();
#if !defined(__HIPCC__)
    if (q8_smem && ggml_type == kTypeQ8_0 && T <= 8 && (n_in % 512) == 0 &&
        (((uintptr_t) w & 15u) == 0) && (((uintptr_t) xq & 15u) == 0) && dense_i8_tc_k512_ok()) {
        dense_i8_tc_q8_k512_kernel<<<grid, 256, 0, s>>>(w, reinterpret_cast<const uint8_t*>(xq), y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }
#endif
    if (q8_smem && ggml_type == kTypeQ8_0 && (n_in % 256) == 0 && (((uintptr_t) w & 15u) == 0)) {
        const int cpmode = dense_i8_tc_cpasync_mode(w, xq, n_in);
        if (cpmode == 2 && (T <= 8 || STRATA_VERIFY_MAX_T > 8)) {
            if (T <= 8)       launch_pdl(dense_i8_tc_q8_cpasync_kernel<8, 1, 1, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
#if STRATA_VERIFY_MAX_T > 8
            else if (T <= 16) launch_pdl(dense_i8_tc_q8_cpasync_kernel<8, 1, 2, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
            else if (T <= 24) launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 3, 2, 4, true, false>, dim3(grid), dim3(256), 0, s, w, y, n_out, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, xq, n_in, T);
            else if (T <= 32) launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 4, 2, 4, true, false>, dim3(grid), dim3(256), 0, s, w, y, n_out, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, xq, n_in, T);
            else if (n_out >= 4096) launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<2, 2, 2, 4, 2, 2, true, false>, dim3((unsigned) ((n_out + 31) / 32)), dim3(256), 0, s, w, y, n_out, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, xq, n_in, T);
            else              launch_pdl(dense_i8_tc_q8_cpasync_kernel<4, 2, 4, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
#endif
            return cudaGetLastError() == cudaSuccess;
        } else if (cpmode == 1 && (T <= 8 || STRATA_VERIFY_MAX_T > 8)) {
            if (T <= 8)       dense_i8_tc_q8_cpasync_kernel<8, 1, 1, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
#if STRATA_VERIFY_MAX_T > 8
            else if (T <= 16) dense_i8_tc_q8_cpasync_kernel<8, 1, 2, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 24) dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 3, 2, 4, false, false><<<grid, 256, 0, s>>>(w, y, n_out, 0, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, xq, n_in, T);
            else if (T <= 32) dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 4, 2, 4, false, false><<<grid, 256, 0, s>>>(w, y, n_out, 0, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, xq, n_in, T);
            else if (n_out >= 4096) dense_i8_tc_q8_swiz_cpasync_kernel<2, 2, 2, 4, 2, 2, false, false><<<(unsigned) ((n_out + 31) / 32), 256, 0, s>>>(w, y, n_out, 0, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, xq, n_in, T);
            else              dense_i8_tc_q8_cpasync_kernel<4, 2, 4, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
#endif
            return cudaGetLastError() == cudaSuccess;
        }
        if (T <= 8)       dense_i8_tc_q8_smem_kernel<8, 1, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 16) dense_i8_tc_q8_smem_kernel<8, 1, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 24) dense_i8_tc_q8_smem_kernel<8, 1, 3><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 32) dense_i8_tc_q8_smem_kernel<8, 1, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (n_out >= 4096) dense_i8_tc_q8_smem_bm32_kernel<<<(unsigned) ((n_out + 31) / 32), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else              dense_i8_tc_q8_smem_kernel<4, 2, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }

    if (ggml_type == kTypeQ6_K) {
        const int q6mode = dense_i8_tc_q6k_cpasync_mode(w, xq, n_in);
        if (q6mode > 0) {
            if (T <= 8) {
                dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            } else if (T <= 16) {
                dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            } else if (T <= 24) {
                if (n_out >= 16384) {
                    const unsigned gy = (unsigned) std::min<int64_t>(((int64_t) n_out + 31) / 32, 65535LL);
                    dense_i8_tc_q6k_wide_cpasync_kernel<4, 1><<<dim3(1u, gy), 256, 0, s>>>(
                        w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
                } else {
                    dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 3><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
                }
            } else if (T <= 32) {
                if (n_out >= 16384) {
                    const unsigned gy = (unsigned) std::min<int64_t>(((int64_t) n_out + 31) / 32, 65535LL);
                    dense_i8_tc_q6k_wide_cpasync_kernel<4, 1><<<dim3(1u, gy), 256, 0, s>>>(
                        w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
                } else {
                    dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
                }
            } else if (n_out >= 4096) {
                const unsigned gy = (unsigned) std::min<int64_t>(((int64_t) n_out + 63) / 64, 65535LL);
                dense_i8_tc_q6k_bm64_cpasync_kernel<<<dim3(1u, gy), 256, 0, s>>>(
                    w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
            } else {
                dense_i8_tc_q6k_bm16_cpasync_kernel<2, 4, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            }
            return cudaGetLastError() == cudaSuccess;
        }
    }

    static const int wide_min_t = [] {
        const char* e = std::getenv("STRATA_DENSE_WIDE_MIN_T");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 12;
    }();
    static const int wide_min_n = [] {
        const char* e = std::getenv("STRATA_DENSE_WIDE_MIN_N");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 16384;
    }();
    static const int prefill_min_n = [] {
        const char* e = std::getenv("STRATA_DENSE_PREFILL_MIN_N");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 4096;
    }();
    auto launch = [&](auto type_tag) {
        constexpr int GT = decltype(type_tag)::value;
        static const bool head_wide2 = [] {
            const char* e = std::getenv("STRATA_HEAD_WIDE2");
            return e != nullptr && e[0] == '1';
        }();
#if STRATA_VERIFY_MAX_T > 8
        // REVIEW-NV S9: asked per device (a process-wide answer from the first card left y unwritten on an sm_75 card beside an sm_86 one)
        const bool wide_sm80_ok = [] {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
            return false;   // the wide kernel's body is compiled out on HIP (and hip_compat maps no cudaFuncGetAttributes)
#else
            static strata::core::PerDeviceFlag<> flag;
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
            return flag.get(dev, [](int) {
                cudaFuncAttributes fa{};
                const bool ok = cudaFuncGetAttributes(&fa, dense_i8_tc_decode_wide_kernel<kTypeQ6_K, 64, 2>) == cudaSuccess &&
                                fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
                if (!ok) (void) cudaGetLastError();
                return ok;
            });
#endif
        }();
        if (T > 32) {
            if constexpr (GT != kTypeIQ3_S) {
                if (head_wide2 && wide_sm80_ok && n_out >= wide_min_n) {
                    const unsigned gw = (unsigned) ((n_out + 63) / 64);
                    dense_i8_tc_decode_wide_kernel<GT, 64, 4><<<dim3(gw, 2u), 128, 0, s>>>(w, xq, y, n_in, n_out, T);
                    return;
                }
            }
            if (n_out >= prefill_min_n) {
                const unsigned gy = (unsigned) std::min<int64_t>(((int64_t) n_out + 63) / 64, 65535LL);
                dense_i8_tc_prefill_kernel<GT><<<dim3(1u, gy), 256, 0, s>>>(
                    w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
            } else {
                dense_i8_tc_decode_ksplit_kernel<GT, 4><<<dim3(grid, 2u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            }
        } else if (wide_min_t > 0 && wide_sm80_ok && T >= wide_min_t && n_out >= wide_min_n && GT != kTypeIQ3_S) {
            if constexpr (GT != kTypeIQ3_S) {
                const unsigned gw = (unsigned) ((n_out + 63) / 64);
                if (T <= 16) dense_i8_tc_decode_wide_kernel<GT, 64, 2><<<gw, 128, 0, s>>>(w, xq, y, n_in, n_out, T);
                else if (T <= 24) dense_i8_tc_decode_wide_kernel<GT, 64, 3><<<gw, 128, 0, s>>>(w, xq, y, n_in, n_out, T);
                else dense_i8_tc_decode_wide_kernel<GT, 64, 4><<<gw, 128, 0, s>>>(w, xq, y, n_in, n_out, T);
            }
        } else
#endif
        if (T <= 8) {
            dense_i8_tc_decode_ksplit_kernel<GT, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (T <= 16) {
            dense_i8_tc_decode_ksplit_kernel<GT, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (T <= 24) {
            dense_i8_tc_decode_ksplit_kernel<GT, 3><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (T <= 32) {
            dense_i8_tc_decode_ksplit_kernel<GT, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else {
            dense_i8_tc_decode_ksplit_kernel<GT, 4><<<dim3(grid, 2u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        }
    };

    switch (ggml_type) {
        case kTypeQ8_0: launch(std::integral_constant<int, kTypeQ8_0>{}); break;
        case kTypeQ2_K: launch(std::integral_constant<int, kTypeQ2_K>{}); break;
        case kTypeQ3_K: launch(std::integral_constant<int, kTypeQ3_K>{}); break;
        case kTypeQ4_K: launch(std::integral_constant<int, kTypeQ4_K>{}); break;
        case kTypeQ5_K: launch(std::integral_constant<int, kTypeQ5_K>{}); break;
        case kTypeQ6_K: launch(std::integral_constant<int, kTypeQ6_K>{}); break;
        case kTypeIQ3_XXS: launch(std::integral_constant<int, kTypeIQ3_XXS>{}); break;
        case kTypeIQ4_NL: launch(std::integral_constant<int, kTypeIQ4_NL>{}); break;
        case kTypeIQ3_S: launch(std::integral_constant<int, kTypeIQ3_S>{}); break;
        case kTypeIQ4_XS: launch(std::integral_constant<int, kTypeIQ4_XS>{}); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
#endif
}


bool dense_i8_tc_mmvq_exact_r97(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int T, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (strata::core::kqp_amd_wmma_dense()) {
        if (r97_dense::launch_kqp_exact_hip(ggml_type, weights, x_q8_1, y, n_in, n_out, T, static_cast<cudaStream_t>(stream)))
            return true;
    }
    if (!strata::core::r9700_q4_dense_exact_wmma()) return false;
    return r97_dense::launch_exact_r97(ggml_type, weights, x_q8_1, y, n_in, n_out, T, static_cast<cudaStream_t>(stream));
#else
    (void) ggml_type; (void) weights; (void) x_q8_1; (void) y; (void) n_in; (void) n_out; (void) T; (void) stream;
    return false;
#endif
}

bool dense_i8_tc_mmvq_multi_r97(const DenseI8SegR97* segs, int n_segs, const void* x_q8_1,
                                int n_in, int T, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (!strata::core::r9700_q4_dense_wmma()) return false;
    static const bool on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_HFUSE", true);
    if (!on) return false;
    if (segs == nullptr || n_segs < 2 || n_segs > 3 || x_q8_1 == nullptr || stream == nullptr) return false;
    if (T < strata::core::r9700_q4_dense_wmma_min_t() || T > 64) return false;
    if (n_in < 256 || (n_in & 255) != 0) return false;
    static const bool use_t64 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_T64", true);
    if (T > 32 && !use_t64) {
        const auto* xq_all = reinterpret_cast<const Q81Block*>(x_q8_1);
        const size_t x_col_blk = (size_t) (n_in >> 5);
        for (int t0 = 0; t0 < T; t0 += 32) {
            const int nt = (T - t0 > 32) ? 32 : (T - t0);
            DenseI8SegR97 sub[3];
            for (int i = 0; i < n_segs; ++i) {
                sub[i] = segs[i];
                sub[i].out = segs[i].out + (size_t) t0 * (size_t) segs[i].n_out;
            }
            if (!dense_i8_tc_mmvq_multi_r97(sub, n_segs, xq_all + (size_t) t0 * x_col_blk, n_in, nt, stream))
                return false;
        }
        return true;
    }
    r97_dense::MultiSegParamR97 p{};
    p.n_segs = n_segs;
    int total_blk = 0;
    for (int i = 0; i < n_segs; ++i) {
        if (!dense_i8_tc_type_ok(segs[i].ggml_type) || segs[i].weights == nullptr ||
            segs[i].out == nullptr || segs[i].n_out < 16) return false;
        p.type[i] = segs[i].ggml_type;
        p.w[i] = reinterpret_cast<const uint8_t*>(segs[i].weights);
        p.out[i] = segs[i].out;
        p.n_out[i] = segs[i].n_out;
        total_blk += (segs[i].n_out + 15) / 16;
        p.blk_end[i] = total_blk;
    }
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    bool all_same = true;
    for (int i = 1; i < n_segs; ++i) {
        if (p.type[i] != p.type[0]) { all_same = false; break; }
    }
    if (all_same) {
        if (T <= 16) {
            switch (p.type[0]) {
                case kTypeQ8_0:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ8_0, 1>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ4_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ4_K, 1>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ5_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ5_K, 1>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ6_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ6_K, 1>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeIQ4_XS: r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeIQ4_XS, 1><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                default:                     r97_dense::dense_i8_wmma_multi_r97_kernel<1><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
            }
        } else if (T <= 32) {
            switch (p.type[0]) {
                case kTypeQ8_0:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ8_0, 2>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ4_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ4_K, 2>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ5_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ5_K, 2>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ6_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ6_K, 2>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeIQ4_XS: r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeIQ4_XS, 2><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                default:                     r97_dense::dense_i8_wmma_multi_r97_kernel<2><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
            }
        } else {
            switch (p.type[0]) {
                case kTypeQ8_0:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ8_0, 4>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ4_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ4_K, 4>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ5_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ5_K, 4>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ6_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ6_K, 4>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeIQ4_XS: r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeIQ4_XS, 4><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                default:                     r97_dense::dense_i8_wmma_multi_r97_kernel<4><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
            }
        }
    } else if (T <= 16)
        r97_dense::dense_i8_wmma_multi_r97_kernel<1><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T);
    else if (T <= 32)
        r97_dense::dense_i8_wmma_multi_r97_kernel<2><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T);
    else
        r97_dense::dense_i8_wmma_multi_r97_kernel<4><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) segs; (void) n_segs; (void) x_q8_1; (void) n_in; (void) T; (void) stream;
    return false;
#endif
}

bool dense_i8_tc_mmvq_pair_exact_r97(int ggml_type, const void* w1, const void* w2, const void* x_q8_1,
                                     float* y1, float* y2, int n_in, int n_out, int T, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (strata::core::kqp_amd_wmma_dense()) {
        if (r97_dense::launch_kqp_pair_exact_hip(ggml_type, w1, w2, x_q8_1, y1, y2, n_in, n_out, T, static_cast<cudaStream_t>(stream)))
            return true;
    }
    if (!strata::core::r9700_q4_dense_exact_wmma()) return false;
    return r97_dense::launch_pair_exact_r97(ggml_type, w1, w2, x_q8_1, y1, y2, n_in, n_out, T, static_cast<cudaStream_t>(stream));
#else
    (void) ggml_type; (void) w1; (void) w2; (void) x_q8_1; (void) y1; (void) y2; (void) n_in; (void) n_out; (void) T; (void) stream;
    return false;
#endif
}

bool dense_i8_tc_q8_multi_mmvq(
    int ggml_type, const void* x_q8_1, int n_in, int T,
    const void* w0, float* y0, int n_out0,
    const void* w1, float* y1, int n_out1,
    const void* w2, float* y2, int n_out2,
    void* stream) {
#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
    if (!dense_i8_tc_supported() || !dense_i8_tc_decode_enabled() || ggml_type != kTypeQ8_0) return false;
    // In 0-ULP exact mode, route Q8_0 through dense_i8_tc_mmvq_exact_cuda for bit-exact T=1 parity.
    if (strata::core::kqp_cuda_exact() || strata::core::kqp_parallel_exact()) return false;
    static const int min_t = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_TC_MIN_T");
        return (e != nullptr && e[0] != '\0') ? std::max(1, std::atoi(e)) : 9;
    }();
    const int lo_t = strata::core::kqp_cuda_active() ? 9 : 17;
    if (T < lo_t || T > 64 || T < min_t || n_in <= 0 || (n_in % 256) != 0 || x_q8_1 == nullptr) return false;
    if (w0 == nullptr || y0 == nullptr || n_out0 <= 0 || w1 == nullptr || y1 == nullptr || n_out1 <= 0) return false;
    const bool has2 = (w2 != nullptr);
    if (has2 && (y2 == nullptr || n_out2 <= 0)) return false;
    if (!has2 && (y2 != nullptr || n_out2 != 0)) return false;
    if (dense_i8_tc_fuse_mode() == 0 || q8_inplace_weights(w0) || q8_inplace_weights(w1) ||
        (has2 && q8_inplace_weights(w2))) return false;

#if STRATA_VERIFY_MAX_T > 32
    if (T > 32 && dense_i8_tc_l2act_ok(ggml_type, w0, x_q8_1, n_in, T)) return false;
#endif

    static const bool q8_smem = [] {
        const char* e = std::getenv("STRATA_Q8_SMEM");
        return !(e != nullptr && e[0] == '0');
    }();
    if (!q8_smem) return false;
    if ((((uintptr_t) w0 & 15u) != 0) || (((uintptr_t) w1 & 15u) != 0) ||
        (has2 && (((uintptr_t) w2 & 15u) != 0)) || (((uintptr_t) x_q8_1 & 15u) != 0)) {
        return false;
    }

    // 0-ULP / #8211 invariant:
    //   - T=17..32 (KW=8) and T=33..64 with all n_out>=4096 (KW=2) are 0-ULP bitwise identical to dense_i8_tc_mmvq.
    //   - T=33..64 with any n_out<4096 (e.g. QSA wq+wk+wv) uses KW=2 vs KW=4 (~1 ULP FP32 sum order) -> #8211 opt-in only.
    const bool exact_0ulp = (T <= 32) || (n_out0 >= 4096 && n_out1 >= 4096 && (!has2 || n_out2 >= 4096));
    if (!exact_0ulp && !strata::nv8211_current()) return false;

    const int cpmode = dense_i8_tc_cpasync_mode(w0, x_q8_1, n_in);
    if (cpmode <= 0) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* p0 = reinterpret_cast<const uint8_t*>(w0);
    const auto* p1 = reinterpret_cast<const uint8_t*>(w1);
    const auto* p2 = reinterpret_cast<const uint8_t*>(w2);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);

    auto launch_multi = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        const int b0 = (n_out0 + BM - 1) / BM;
        const int b1 = b0 + (n_out1 + BM - 1) / BM;
        const int tot = b1 + (has2 ? ((n_out2 + BM - 1) / BM) : 0);
        if constexpr (BM == 64) {
            if (cpmode == 2) {
                launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<4, 2, 1, 8, 1, 2, true, true>,
                           dim3((unsigned) tot), dim3(256), 0, s,
                           p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
            } else {
                dense_i8_tc_q8_swiz_cpasync_kernel<4, 2, 1, 8, 1, 2, false, true><<<(unsigned) tot, 256, 0, s>>>(
                    p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
            }
        } else if constexpr (BM == 32) {
            if (cpmode == 2) {
                launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<2, 2, 2, 4, 1, 3, true, true>,
                           dim3((unsigned) tot), dim3(256), 0, s,
                           p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
            } else {
                dense_i8_tc_q8_swiz_cpasync_kernel<2, 2, 2, 4, 1, 3, false, true><<<(unsigned) tot, 256, 0, s>>>(
                    p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
            }
        } else {
            if (T <= 16) {
                if (cpmode == 2) {
                    launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 2, 2, 4, true, true>,
                               dim3((unsigned) tot), dim3(256), 0, s,
                               p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                } else {
                    dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 2, 2, 4, false, true><<<(unsigned) tot, 256, 0, s>>>(
                        p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                }
            } else if (T <= 24) {
                if (cpmode == 2) {
                    launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 3, 2, 4, true, true>,
                               dim3((unsigned) tot), dim3(256), 0, s,
                               p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                } else {
                    dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 3, 2, 4, false, true><<<(unsigned) tot, 256, 0, s>>>(
                        p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                }
            } else {
                if (cpmode == 2) {
                    launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 4, 2, 4, true, true>,
                               dim3((unsigned) tot), dim3(256), 0, s,
                               p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                } else {
                    dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 4, 2, 4, false, true><<<(unsigned) tot, 256, 0, s>>>(
                        p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                }
            }
        }
    };

    if (T <= 32) {
        launch_multi(std::integral_constant<int, 16>{});
    } else if (!has2 && n_out0 >= 4096 && n_out1 >= 4096) {
        // Large 2-output pair (e.g. GDN wqkv 8192 + wg 4096 = 12288 rows -> 192 CTAs at BM=64, 911 GB/s, 0-ULP!)
        launch_multi(std::integral_constant<int, 64>{});
    } else {
        // General 2/3-output (e.g. QSA wq 8192 + wk 512 + wv 512 = 9216 rows -> 288 CTAs at BM=32, 890 GB/s!)
        launch_multi(std::integral_constant<int, 32>{});
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) ggml_type; (void) x_q8_1; (void) n_in; (void) T;
    (void) w0; (void) y0; (void) n_out0; (void) w1; (void) y1; (void) n_out1;
    (void) w2; (void) y2; (void) n_out2; (void) stream;
    return false;
#endif
}

size_t dense_i8_tc_prefill_scratch_bytes(int64_t T, int64_t K) {
#ifdef STRATA_RTX30_CUDA
    if (T <= 0 || K <= 0 || (K & 31) != 0) return 0;
    return (size_t) T * (size_t) (K / 32) * sizeof(Q81Block);
}

DenseI8PrefillStatus dense_i8_tc_prefill_quantize_x(const uint16_t* X_f16, int64_t T, int64_t K,
                                                    void* xq_out, size_t xq_bytes, void* stream) {
#if defined(__HIPCC__)
    (void) X_f16; (void) T; (void) K; (void) xq_out; (void) xq_bytes; (void) stream;
    return DenseI8PrefillStatus::Unsupported;
#else
    if (!dense_i8_tc_supported()) return DenseI8PrefillStatus::Unsupported;
    if (X_f16 == nullptr || xq_out == nullptr) return DenseI8PrefillStatus::Unsupported;
    if (T <= 0 || K <= 0 || (K & 31) != 0) return DenseI8PrefillStatus::Unsupported;
    if (((uintptr_t) xq_out & 3u) != 0) return DenseI8PrefillStatus::Unsupported;
    const size_t need = dense_i8_tc_prefill_scratch_bytes(T, K);
    if (need == 0 || xq_bytes < need) return DenseI8PrefillStatus::Unsupported;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    auto* xq = reinterpret_cast<Q81Block*>(xq_out);
    const int64_t total_blocks = T * (K / 32);
    const unsigned q_grid = (unsigned) std::min<int64_t>((total_blocks + 7) / 8, 0x7fffffffLL);
    quantize_f16_to_q8_1_kernel<<<q_grid, 256, 0, s>>>(X_f16, xq, total_blocks);
    return (cudaGetLastError() == cudaSuccess) ? DenseI8PrefillStatus::Submitted : DenseI8PrefillStatus::CudaError;
#endif
}

// IQ4_NL prefill token tile: 128 tokens per CTA instead of 64, so the expert weight rows of a k-chunk cross an SM
// half as often. The win is not free: the tile halves gridDim.x, and where the wide grid no longer covers the
// machine the lost parallelism costs more than the saved weight traffic. Measured with --bench-gpu on the narrow
// bench shape (N=1856, 29 row tiles), two rounds per point: the wide tile is 2-13 % slower up to T=576 (326.5
// against 319.0 us, 280.4 against 236.8 at T=384) and 4.5-10 % faster from T=768 (430.3 against 450.4 us, 1061.5
// against 1119.7 at T=2048). T=640 measured 328.4 against 363.9, so with 145 wide CTAs it already pays and the
// 152-CTA floor below is conservative by one tile row. On the wide expert shapes the tile wins at every prompt
// length: end to end this gate gave 971.7 against 946.1 tok/s on the 4k prompt and 915.3 against 893.6 on the
// 200k one (PP medians of three and two rounds).
// The tile needs 40 976 B of shared (s_xq 32 768 + s_dx/s_xs 4 096 each), which still fits two CTAs in the
// 102 400 B carveout, so below sm_80 - where one CTA is all an SM holds - the narrow tile stays.
// STRATA_DENSE_IQ4NL_BN128=0 keeps the 64-token tile everywhere, =1 drops the CTA floor, and
// STRATA_DENSE_IQ4NL_BN128_MIN_CTAS replaces 152. The choice is bitwise invisible: the k-chunk accumulation order
// does not depend on BN.
static bool dense_iq4nl_bn128(int64_t T, int64_t N) {
    static const int mode = [] {
        const char* e = std::getenv("STRATA_DENSE_IQ4NL_BN128");
        if (e && e[0] == '0') return 0;
        if (e && e[0] == '1') return 2;
        return current_cc() >= 80 ? 1 : 0;
    }();
    if (mode != 1) return mode == 2;
    static const int64_t min_ctas = [] {
        const char* e = std::getenv("STRATA_DENSE_IQ4NL_BN128_MIN_CTAS");
        return e ? (int64_t) std::atoll(e) : 152LL;
    }();
    return ((T + 127) / 128) * ((N + 63) / 64) >= min_ctas;
}

DenseI8PrefillStatus dense_i8_tc_prefill_from_q8(const void* xq_in, int ggml_type, const void* W_blocks, float* Y,
                                                 int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                                                 void* stream) {
#if defined(__HIPCC__)
    (void) xq_in; (void) ggml_type; (void) W_blocks; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) stream;
    return DenseI8PrefillStatus::Unsupported;
#else
    if (!dense_i8_tc_supported() || !dense_i8_tc_type_ok(ggml_type)) return DenseI8PrefillStatus::Unsupported;
    if (xq_in == nullptr || W_blocks == nullptr || Y == nullptr) return DenseI8PrefillStatus::Unsupported;
    if (T <= 0 || N <= 0 || K <= 0) return DenseI8PrefillStatus::Unsupported;
    const int align_k = (ggml_type == kTypeQ8_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((K % align_k) != 0) return DenseI8PrefillStatus::Unsupported;
    if (ldy <= 0) ldy = N;
    if (ldy < N) return DenseI8PrefillStatus::Unsupported;
    if (((uintptr_t) xq_in & 3u) != 0) return DenseI8PrefillStatus::Unsupported;
    const int64_t gx64 = (T + 63) / 64;
    if (gx64 <= 0 || gx64 > 0x7fffffffLL) return DenseI8PrefillStatus::Unsupported;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* xq = reinterpret_cast<const Q81Block*>(xq_in);
    const unsigned gx = (unsigned) gx64;
    const unsigned gy = (unsigned) std::min<int64_t>((N + 63) / 64, 65535LL);
    const dim3 grid(gx, gy);
    const auto* w = reinterpret_cast<const uint8_t*>(W_blocks);

    switch (ggml_type) {
        case kTypeQ8_0: {
            if ((K & 63) == 0 && ((uintptr_t) w & 1u) == 0 && current_cc() >= 80) {
                const unsigned gy128 = (unsigned) std::min<int64_t>((N + 127) / 128, 65535LL);
                dense_q8_0_tc_prefill_sm80_kernel<<<dim3(gx, gy128), 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            } else {
                dense_i8_tc_prefill_kernel<kTypeQ8_0><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            }
            break;
        }
        case kTypeQ2_K: dense_i8_tc_prefill_kernel<kTypeQ2_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ3_K: dense_i8_tc_prefill_kernel<kTypeQ3_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ4_K: dense_i8_tc_prefill_kernel<kTypeQ4_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ5_K: dense_i8_tc_prefill_kernel<kTypeQ5_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ6_K: {
            const int q6mode = dense_i8_tc_q6k_cpasync_mode(w, xq, K);
            if (q6mode == 1 || q6mode == 3) {
                dense_i8_tc_q6k_bm64_cpasync_kernel<<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            } else {
                dense_i8_tc_prefill_kernel<kTypeQ6_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            }
            break;
        }
        case kTypeIQ3_XXS: dense_i8_tc_prefill_kernel<kTypeIQ3_XXS><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ4_NL: {
            if (dense_iq4nl_bn128(T, N)) {
                dense_i8_tc_prefill_kernel<kTypeIQ4_NL, 128>
                    <<<dim3((unsigned) ((T + 127) / 128), gy), 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            } else {
                dense_i8_tc_prefill_kernel<kTypeIQ4_NL><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            }
            break;
        }
        case kTypeIQ3_S: dense_i8_tc_prefill_kernel<kTypeIQ3_S><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ4_XS: dense_i8_tc_prefill_kernel<kTypeIQ4_XS><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        default: return DenseI8PrefillStatus::Unsupported;
    }
    return (cudaGetLastError() == cudaSuccess) ? DenseI8PrefillStatus::Submitted : DenseI8PrefillStatus::CudaError;
#endif
}

DenseI8PrefillStatus dense_i8_tc_prefill_ex(const uint16_t* X_f16, int ggml_type, const void* W_blocks, float* Y,
                                            int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                                            void* scratch, size_t scratch_bytes, void* stream) {
#if defined(__HIPCC__)
    (void) X_f16; (void) ggml_type; (void) W_blocks; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) scratch; (void) scratch_bytes; (void) stream;
    return DenseI8PrefillStatus::Unsupported;
#else
    if (!dense_i8_tc_supported() || !dense_i8_tc_type_ok(ggml_type)) return DenseI8PrefillStatus::Unsupported;
    if (X_f16 == nullptr || W_blocks == nullptr || Y == nullptr || scratch == nullptr) return DenseI8PrefillStatus::Unsupported;
    if (T <= 0 || N <= 0 || K <= 0) return DenseI8PrefillStatus::Unsupported;
    const int align_k = (ggml_type == kTypeQ8_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((K % align_k) != 0) return DenseI8PrefillStatus::Unsupported;
    if (ldy <= 0) ldy = N;
    if (ldy < N) return DenseI8PrefillStatus::Unsupported;
    const size_t need = dense_i8_tc_prefill_scratch_bytes(T, K);
    if (need == 0 || scratch_bytes < need) return DenseI8PrefillStatus::Unsupported;
    const int64_t gx64 = (T + 63) / 64;
    if (gx64 <= 0 || gx64 > 0x7fffffffLL) return DenseI8PrefillStatus::Unsupported;

    const DenseI8PrefillStatus qst = dense_i8_tc_prefill_quantize_x(X_f16, T, K, scratch, scratch_bytes, stream);
    if (qst != DenseI8PrefillStatus::Submitted) return qst;
    return dense_i8_tc_prefill_from_q8(scratch, ggml_type, W_blocks, Y, T, N, K, ldy, beta, stream);
#endif
}

bool dense_i8_tc_prefill(const uint16_t* X_f16, int ggml_type, const void* W_blocks, float* Y,
                         int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                         void* scratch, size_t scratch_bytes, void* stream) {
    return dense_i8_tc_prefill_ex(X_f16, ggml_type, W_blocks, Y, T, N, K, ldy, beta, scratch, scratch_bytes, stream)
           == DenseI8PrefillStatus::Submitted;
}

#else  // not STRATA_RTX30_CUDA: the base text
    return (size_t) T * (size_t) (K / 32) * sizeof(Q81Block);
}

bool dense_i8_tc_prefill(const uint16_t* X_f16, int ggml_type, const void* W_blocks, float* Y,
                         int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                         void* scratch, size_t scratch_bytes, void* stream) {
#if defined(__HIPCC__)
    (void) X_f16; (void) ggml_type; (void) W_blocks; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) scratch; (void) scratch_bytes; (void) stream;
    return false;
#else
    if (!dense_i8_tc_supported() || !dense_i8_tc_type_ok(ggml_type)) return false;
    if (X_f16 == nullptr || W_blocks == nullptr || Y == nullptr || scratch == nullptr) return false;
    if (T <= 0 || N <= 0 || K <= 0) return false;
    const int align_k = (ggml_type == kTypeQ8_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((K % align_k) != 0) return false;
    if (ldy <= 0) ldy = N;

    const size_t need = dense_i8_tc_prefill_scratch_bytes(T, K);
    if (scratch_bytes < need) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    auto* xq = reinterpret_cast<Q81Block*>(scratch);
    const int64_t total_blocks = T * (K / 32);
    const unsigned q_grid = (unsigned) std::min<int64_t>((total_blocks + 7) / 8, 0x7fffffffLL);
    quantize_f16_to_q8_1_kernel<<<q_grid, 256, 0, s>>>(X_f16, xq, total_blocks);

    const unsigned gx = (unsigned) ((T + 63) / 64);
    const unsigned gy = (unsigned) std::min<int64_t>((N + 63) / 64, 65535LL);
    const dim3 grid(gx, gy);
    const auto* w = reinterpret_cast<const uint8_t*>(W_blocks);

    switch (ggml_type) {
        case kTypeQ8_0: dense_i8_tc_prefill_kernel<kTypeQ8_0><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ2_K: dense_i8_tc_prefill_kernel<kTypeQ2_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ3_K: dense_i8_tc_prefill_kernel<kTypeQ3_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ4_K: dense_i8_tc_prefill_kernel<kTypeQ4_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ5_K: dense_i8_tc_prefill_kernel<kTypeQ5_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ6_K: {
            const int q6mode = dense_i8_tc_q6k_cpasync_mode(w, xq, K);
            if (q6mode == 1 || q6mode == 3) {
                dense_i8_tc_q6k_bm64_cpasync_kernel<<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            } else {
                dense_i8_tc_prefill_kernel<kTypeQ6_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            }
            break;
        }
        case kTypeIQ3_XXS: dense_i8_tc_prefill_kernel<kTypeIQ3_XXS><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ4_NL: dense_i8_tc_prefill_kernel<kTypeIQ4_NL><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ3_S: dense_i8_tc_prefill_kernel<kTypeIQ3_S><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ4_XS: dense_i8_tc_prefill_kernel<kTypeIQ4_XS><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
#endif
}

#endif  // STRATA_RTX30_CUDA
bool dense_i8_tc_q8_multi_mmvq(const void* x_q8_1, int n_in, int T, const DenseI8TcQ8Out* outs, int n_outs,
                               void* stream) {
#if !defined(__HIPCC__)
    if (dense_i8_tc_fuse_mode() == 0 || dense_i8_tc_k512_mode() == 0) return false;
    int dev_unused = 0;
    if (!dense_i8_tc_supported() || !dense_i8_tc_k512_hw_ok(dev_unused)) return false;
    if (x_q8_1 == nullptr || outs == nullptr || n_outs < 2 || n_outs > 3 || T < 1 || T > 8 || n_in <= 0 ||
        (n_in % 512) != 0 || (((uintptr_t) x_q8_1 & 15u) != 0))
        return false;
    DenseI8TcQ8MultiArgs args{};
    args.n_outs = n_outs;
    for (int i = 0; i < n_outs; ++i) {
        if (outs[i].weights == nullptr || outs[i].y == nullptr || outs[i].n_out <= 0 || (outs[i].n_out % 16) != 0 ||
            (((uintptr_t) outs[i].weights & 15u) != 0) || q8_inplace_weights(outs[i].weights))
            return false;
    }
    args.w0 = reinterpret_cast<const uint8_t*>(outs[0].weights);
    args.y0 = outs[0].y;
    args.n_out0 = outs[0].n_out;
    args.g_end0 = outs[0].n_out / 16;
    args.w1 = reinterpret_cast<const uint8_t*>(outs[1].weights);
    args.y1 = outs[1].y;
    args.n_out1 = outs[1].n_out;
    args.g_end1 = args.g_end0 + outs[1].n_out / 16;
    int total_g = args.g_end1;
    if (n_outs == 3) {
        args.w2 = reinterpret_cast<const uint8_t*>(outs[2].weights);
        args.y2 = outs[2].y;
        args.n_out2 = outs[2].n_out;
        total_g += outs[2].n_out / 16;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    dense_i8_tc_q8_multi_k512_kernel<<<(unsigned) total_g, 256, 0, s>>>(
        args, reinterpret_cast<const uint8_t*>(x_q8_1), n_in, T);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) x_q8_1; (void) n_in; (void) T; (void) outs; (void) n_outs; (void) stream;
    return false;
#endif
}

}  // namespace strata::kernels
