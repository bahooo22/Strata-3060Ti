// dense: dense_i8_tc_q81block.cuh - q81block

#pragma once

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
    if (!strata::program::batch_window_planner::allow_dense_i8_tc_decode(
            env, strata::program::batch_window_planner::planner_mode())) return false;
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

