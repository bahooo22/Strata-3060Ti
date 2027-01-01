// iq: iq_kernels_decides.cuh - decides

#pragma once

#if 1  // dflash2-kern: the layouts build for every HIP arch too (default mode stays 0 off gfx906; STRATA_EXP_MODE picks one)
#define STRATA_EXP_LAYOUTS 1
#else
#define STRATA_EXP_LAYOUTS 0
#endif
#if defined(STRATA_HIP_GFX906)
constexpr int kExpModeDefault = 7;
constexpr int kExpFallback = 2;   // modes 5-8 on a format without an LDS kernel: R2
constexpr bool kExpLds16 = false; // IQ2_XXS gate/up: R2 as measured on gfx906
#else
constexpr int kExpModeDefault = 0;
constexpr int kExpFallback = 0;   // ... the CUDA layout (V100, IQ2_XXS gate/up: R2 183 us vs 113)
constexpr bool kExpLds16 = true;  // IQ2_XXS gate/up in LDS too
#endif
#include "iq_amd.cuh"

uint32_t native_expert_null_hits_take() noexcept {
    unsigned int prev = 0u;
    if (cudaMemcpyFromSymbol(&prev, g_decode_null_expert_hits, sizeof(prev)) != cudaSuccess) {
        cudaGetLastError();
        return 0u;
    }
    if (prev != 0u) {
        unsigned int zero = 0u;
        if (cudaMemcpyToSymbol(g_decode_null_expert_hits, &zero, sizeof(zero)) != cudaSuccess) {
            cudaGetLastError();
        }
    }
    return static_cast<uint32_t>(prev);
}
#ifdef STRATA_Q4_LITE
volatile uint32_t* native_expert_null_hits_mapped(int device) noexcept {
    if (device < 0 || device >= 16) return nullptr;
    static std::mutex mu;
    static uint32_t* host_ptrs[16] = {};
    static bool tried[16] = {};
    std::lock_guard<std::mutex> lk(mu);
    if (!tried[device]) {
        tried[device] = true;
        int prev_dev = -1;
        (void) cudaGetDevice(&prev_dev);
        if (cudaSetDevice(device) == cudaSuccess) {
            uint32_t* h = nullptr;
            void* m = nullptr;
            if (cudaHostAlloc(reinterpret_cast<void**>(&h), sizeof(uint32_t) * 4u, cudaHostAllocMapped) == cudaSuccess &&
                cudaHostGetDevicePointer(&m, h, 0) == cudaSuccess) {
                h[0] = 0u;
                unsigned int* dev_p = reinterpret_cast<unsigned int*>(m);
                if (cudaMemcpyToSymbol(g_decode_null_expert_mapped, &dev_p, sizeof(dev_p)) == cudaSuccess) {
                    host_ptrs[device] = h;
                } else {
                    cudaGetLastError();
                    cudaFreeHost(h);
                }
            } else {
                cudaGetLastError();
                if (h != nullptr) cudaFreeHost(h);
            }
            if (prev_dev >= 0 && prev_dev != device) (void) cudaSetDevice(prev_dev);
        } else {
            cudaGetLastError();
        }
    }
    return host_ptrs[device];
}
#endif
namespace {
bool g_grouped_v1 = env_on("STRATA_GROUPED_V1");
#include "i8_expert.cuh"   // OWN-I8: our own int8 dot-product kernels (native_expert_i8 below)
#include "moe_sh9_q4.cuh"   // w4-moe-shared-9th: 9th-route Q8_0 shared expert in q4_lite MoE
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include "../expert_fast.cuh"   // STRATA_EXPERT_FAST=1: the same two kernels for IQ4_XS with fewer loads
#endif
// OWN-I8: STRATA_EXPERT_I8, read once: 1 = on, 0 = off, -1 = not set (then the card class decides: i8_expert_rule.hpp)
std::atomic<bool> g_i8_mmq_free{false};   // set before main by a build without MMQ (native_expert_i8_set_mmq_free)
int i8_switch_raw() {
    static const int s = strata::kernels::i8_switch_parse(std::getenv("STRATA_EXPERT_I8"));
    return s;
}
int i8_switch_state() { return strata::kernels::i8_switch_effective(i8_switch_raw(), g_i8_mmq_free.load(std::memory_order_relaxed)); }
// the current device's gcnArchName, read once per device (a HIP card; "" on a CUDA card)
const char* i8_device_gcn() {
#if defined(__HIPCC__)
    static std::mutex mu;
    static char names[16][64];
    static bool done[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return "";
    std::lock_guard<std::mutex> lk(mu);
    if (!done[dev]) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) std::snprintf(names[dev], sizeof(names[dev]), "%s", p.gcnArchName);
        done[dev] = true;
    }
    return names[dev];
#else
    return "";
#endif
}
// TUNE-0216: the Volta rule of the int8 kernels (i8_expert_rule.hpp, i8_tile_two_blocks; the global grid of I8Smem GG) - on for a compute capability 7.0 card unless
// STRATA_I8_SM70=0; the multiprocessor's shared memory and the per-block reservation read once per device.  A HIP card: off.
struct I8Volta {
    bool on = false;
    size_t smem_sm = 0, reserved = 0;
    bool pascal_grid = false;
};
I8Volta i8_volta() {
#if defined(__HIPCC__)
    return {};
#else
    static const bool volta = strata::kernels::i8_volta_rule_on(strata::kernels::i8_switch_parse(std::getenv("STRATA_I8_SM70")));
    static const bool pascal = [] {
        const char* v = std::getenv("STRATA_I8_PASCAL_GRID");
        return v && v[0] == '1';
    }();
    static std::mutex mu;
    static I8Volta per[64];
    static bool done[64] = {};
    int dev = 0;
    if ((!volta && !pascal) || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return {};
    std::lock_guard<std::mutex> lk(mu);
    if (!done[dev]) {
        done[dev] = true;
        int major = 0, minor = 0, sm = 0, res = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
        if (cudaDeviceGetAttribute(&res, cudaDevAttrReservedSharedMemoryPerBlock, dev) != cudaSuccess) { cudaGetLastError(); res = 0; }
        per[dev] = {volta && strata::cc_of(major, minor) == 70 && sm > 0, (size_t) sm, (size_t) res, pascal && major == 6 && minor == 1};
    }
    return per[dev];
#endif
}
}  // namespace

void native_grouped_set_v1(bool v1) { g_grouped_v1 = v1; }

size_t native_expert_i8_smem_limit() noexcept { return i8_smem_limit(); }

NativeExpertI8Launch native_expert_i8_last_launch() noexcept {
    return {g_i8_last.tile, g_i8_last.gu_bytes, g_i8_last.down_bytes, g_i8_last.gu_err, g_i8_last.down_err};
}

int native_expert_i8_probe_launch(size_t bytes) noexcept {
#if !defined(__HIPCC__)
    return i8_smem_launches(bytes) ? 1 : 0;
#else
    (void) bytes;
    return -1;
#endif
}

bool native_expert_i8_prompt(const NativeExpertLayout& L, int64_t group_entries) noexcept {
    const int st = i8_switch_state();
    if (st == 0 || group_entries < kI8MinGroupEntries) return false;   // before any device query
    return i8_expert_takes(st, i8_device_gcn(), group_entries, native_expert_i8_supported(L));
}

bool native_expert_i8_by_default() noexcept { return i8_expert_class_default(i8_switch_raw(), i8_device_gcn(), g_i8_mmq_free.load(std::memory_order_relaxed)); }
void native_expert_i8_set_mmq_free() noexcept { g_i8_mmq_free.store(true, std::memory_order_relaxed); }
// The P100 class rule (i8_expert_rule.hpp, i8_chunk_default_allows; declared in prefill.cpp, the one caller): is the int8 DEFAULT of this process the one that gives way to the FP16
// path from the stream floor up?  True only on a Tesla P100 (compute capability 6.0) in a build without MMQ with STRATA_EXPERT_I8 not set; a set value, a build with MMQ, any other
// card and a HIP card: false (no size limit).
bool native_expert_i8_floor_gated() noexcept {
    if (i8_switch_raw() != -1 || !g_i8_mmq_free.load(std::memory_order_relaxed)) return false;   // before any device query
#if !defined(__HIPCC__)
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    return major == 6 && minor == 0;
#else
    return false;
#endif
}

// OWN-I8 few-rows route: STRATA_I8_FEWROWS read once (not set = the card's class default, 0 = off, N = a limit of N rows per expert); the class default asks the
// current device's compute capability (a HIP card has none that matters: the CUDA rule's 10)
int native_expert_i8_few_rows_limit() noexcept {
    static const char* const text = std::getenv("STRATA_I8_FEWROWS");
    if (i8_switch_state() == 0) return 0;
    int major = 0, minor = 0;
#if !defined(__HIPCC__)
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    }
#endif
    return i8_fewrows_limit(text, i8_fewrows_class_default(major, minor));
}

size_t native_expert_i8_scratch_bytes(int64_t cap_entries, int64_t cap_groups, int64_t n_ff) {
    const size_t hqb = ((size_t) cap_entries * (size_t) (n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255;   // as native_expert_i8 carves it
    return hqb + (size_t) (cap_groups + 1) * sizeof(int32_t);
}

bool native_expert_i8_supported(const NativeExpertLayout& L) noexcept {
#ifdef STRATA_Q4_OPT   // qwen4-opt: Q4_K (type 12) as the down type, needs a whole number of 256-value super-blocks like Q5_K / Q6_K, and STRATA_Q4_OPT != 0
#if defined(__HIPCC__)
    // R4 + X5: Q4_K down (type 12) is unlocked on all AMD HIP targets (including gfx906 MI50/MI60, RDNA2, RDNA3, RDNA4)
    // whenever STRATA_Q4_OPT != 0 and exact arch lock (q4_arch_exact / halo_q4_exact) is not set.
    // X5 decouples STRATA_RDNA23_EXACT=1 (exact decode preset) from shutting off R4 int8 prompts.
    static const char* const q4_opt_env = std::getenv("STRATA_Q4_OPT");
    const bool q4_d12_ok = strata::core::q4_opt_lossy() ||
                           (L.d_type == 12 && !(q4_opt_env != nullptr && q4_opt_env[0] == '0') &&
                            !strata::core::q4_arch_exact() && !strata::core::halo_q4_exact());
#else
    const bool q4_d12_ok = strata::core::q4_opt_lossy();
#endif
    if (L.d_type == 12 && !q4_d12_ok) return false;
    const bool need_q2k = L.gu_type == 10 || L.d_type == 10;
    const bool need_q3k = L.gu_type == 11 || L.d_type == 11;
    if (need_q2k || need_q3k) {
        // Q2_K and Q3_K can run on generic HIP without opting into other Q4 optimizations.
        // Respect an explicit rollback and exact prompt modes (X5 keeps STRATA_RDNA23_EXACT decoupled from R4 prompts).
        const char* kq = std::getenv("STRATA_EXPERT_I8_KQUANTS");
        const char* opt = std::getenv("STRATA_Q4_OPT");
        const bool kq_ok = (!need_q2k || i8_q2k_enabled(kq, L.n_embd, L.n_ff)) &&
                           (!need_q3k || i8_q3k_enabled(kq, L.n_embd, L.n_ff));
        if (!kq_ok || (opt && opt[0] == '0') || strata::core::q4_arch_exact()) return false;
#if defined(__HIPCC__)
        if (strata::core::r9700_q4_exact() || strata::core::halo_q4_exact()) return false;
#endif
    }
#endif
    return i8_gu_type(L.gu_type) && i8_d_type(L.d_type) && !L.gu_nib && L.tail_off == 0 && L.had_block == 0 && L.n_embd % 256 == 0 &&
           L.n_ff % 128 == 0 && L.n_ff % i8_block_vals(L.d_type) == 0 && L.n_embd % 64 == 0 && L.bytes < ((size_t) 1 << 32) &&   // 32-bit byte offsets inside one expert's blob
           i8_smem_bytes(L.gu_type, L.d_type, 2) <= i8_smem_limit();                  // the smallest tile fits the device's shared memory per block
}

void native_expert_i8_quantize(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    const long long n = (long long) n_rows * n_cols;
    if (n <= 0) return;
    if (n_cols % 32 != 0) { std::fprintf(stderr, "native_expert_i8_quantize: %lld columns\n", (long long) n_cols); std::exit(1); }
    i8_quantize_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, (block_q8_1*) y, n);
    check("native_expert_i8_quantize");
}

namespace {
struct I8RecArg {
    uint32_t w[kI8PutRecordMax / 4];
};
__global__ void i8_put_record_kernel(const I8RecArg a, uint32_t* __restrict__ dst, int nw) {
    for (int i = threadIdx.x; i < nw; i += blockDim.x) dst[i] = a.w[i];
}
}  // namespace
#include "iq_i8_sh9.cuh"
#include "iq_r97_wmma.cuh"
#include "iq_grouped.cuh"
}  // namespace strata::kernels

// ---------------------------------------------------------------- STRATA_EXPERT_NIBBLE: expert_nibble.hpp's functions
namespace strata::core::nibble {

#if STRATA_EXPERT_NIBBLE_BUILT
namespace {
int g_rev_ready[64];   // per device: 0 not built, 1 built, 2 a grid entry not unique (refused)

bool rev_ready() {
    int dev = 0;
    return cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && g_rev_ready[dev] == 1;
}
}  // namespace
#endif

int prepare(void* stream) {
#if STRATA_EXPERT_NIBBLE_BUILT
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return (int) cudaErrorInvalidDevice;
    if (g_rev_ready[dev] == 1) return 0;
    if (g_rev_ready[dev] == 2) return (int) cudaErrorInvalidValue;
    cudaStream_t s = (cudaStream_t) stream;
    strata::kernels::nib_rev_clear_kernel<<<(strata::kernels::kNibRev22 + 255) / 256, 256, 0, s>>>();
    strata::kernels::nib_rev_fill_kernel<<<(1024 + 256 + 512 + 255) / 256, 256, 0, s>>>();
    cudaError_t e = cudaGetLastError();
    unsigned long long bad = 0;
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    if (e == cudaSuccess) e = cudaMemcpyFromSymbol(&bad, strata::kernels::g_nib_rev_bad, sizeof bad);
    if (e != cudaSuccess) return (int) e;
    g_rev_ready[dev] = bad == 0 ? 1 : 2;
    return bad == 0 ? 0 : (int) cudaErrorInvalidValue;
#else
    (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

int transcode(const LayerVram& L, const void* staging, int64_t n, const unsigned long long* slot_ptrs,
              unsigned long long* bad, void* stream) {
#if STRATA_EXPERT_NIBBLE_BUILT
    if (n <= 0) return 0;
    if (!L.on || !fmt_built(L.gu_type) || L.raw_gu_row != raw_gu_row(L.gu_type) ||
        L.raw_up_off != (uint64_t) kNFf * L.raw_gu_row || L.raw_bytes < 2 * L.raw_up_off)
        return (int) cudaErrorInvalidValue;
    const long long nthr = (long long) n * kRows * kItems;
    const dim3 grid((unsigned) ((nthr + 255) / 256));
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* src = (const uint8_t*) staging;
#define STRATA_NIB_TC(TG) \
    strata::kernels::nib_transcode_kernel<TG><<<grid, 256, 0, s>>>(src, L.raw_bytes, L.raw_gu_row, L.raw_up_off, slot_ptrs, n, bad)
    switch (L.gu_type) {
        case kIQ2_S: STRATA_NIB_TC(22); break;
        case kIQ3_XXS: STRATA_NIB_TC(18); break;
        case kIQ3_S: STRATA_NIB_TC(21); break;
        default: return (int) cudaErrorInvalidValue;
    }
#undef STRATA_NIB_TC
    return (int) cudaGetLastError();
#else
    (void) L; (void) staging; (void) n; (void) slot_ptrs; (void) bad; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

#if STRATA_EXPERT_NIBBLE_BUILT
namespace {
int launch_gguf(const LayerVram& L, strata::kernels::NibGgufArgs& a, bool check, cudaStream_t s) {
    namespace K = strata::kernels;
    if (!L.on || !fmt_built(L.gu_type) || L.raw_gu_row != raw_gu_row(L.gu_type) || L.down_bytes % 16 != 0 ||
        L.raw_up_off != (uint64_t) kNFf * L.raw_gu_row || L.raw_down_off != 2 * L.raw_up_off)
        return (int) cudaErrorInvalidValue;
    if (!rev_ready()) return (int) cudaErrorNotReady;   // prepare() was not run on this device
    a.gu_row = L.raw_gu_row;
    a.down16 = L.down_bytes / 16;
    const int64_t tail = (int64_t) (a.down16 + 2 * a.zero16);
    const int64_t per = (int64_t) K::kNibGgufThreads * K::kNibGgufWords;
    const dim3 grid((unsigned) (kRows / K::kNibGgufRows + (tail + per - 1) / per), (unsigned) (a.n - a.first));
#define STRATA_NIB_GG(TG) \
    (check ? K::nib_gguf_kernel<TG, true><<<grid, K::kNibGgufThreads, 0, s>>>(a) \
           : K::nib_gguf_kernel<TG, false><<<grid, K::kNibGgufThreads, 0, s>>>(a))
    switch (L.gu_type) {
        case kIQ2_S: STRATA_NIB_GG(22); break;
        case kIQ3_XXS: STRATA_NIB_GG(18); break;
        case kIQ3_S: STRATA_NIB_GG(21); break;
        default: return (int) cudaErrorInvalidValue;
    }
#undef STRATA_NIB_GG
    return (int) cudaGetLastError();
}
}  // namespace
#endif

int check_gguf(const LayerVram& L, const void* staging, int64_t n, const unsigned long long* slot_ptrs,
               unsigned long long* bad, void* stream) {
#if STRATA_EXPERT_NIBBLE_BUILT
    if (n <= 0) return 0;
    if (n > 65535) return (int) cudaErrorInvalidValue;
    strata::kernels::NibGgufArgs a{};
    a.dev = slot_ptrs;
    a.first = 0;
    a.n = (int) n;
    a.gu = (uint8_t*) staging;
    a.gu_stride = L.raw_bytes;
    a.d = (uint8_t*) staging + L.raw_down_off;
    a.d_stride = L.raw_bytes;
    a.zero16 = 0;
    a.bad = bad;
    if (((uintptr_t) staging | L.raw_bytes) % 16 != 0) return (int) cudaErrorInvalidValue;
    return launch_gguf(L, a, true, (cudaStream_t) stream);
#else
    (void) L; (void) staging; (void) n; (void) slot_ptrs; (void) bad; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

int gather_gguf(const LayerVram& L, const uint8_t* const* slots, int first, int n, void* gu_dst, uint64_t gu_stride,
                void* d_dst, uint64_t d_stride, uint64_t zero_bytes, void* stream) {
#if STRATA_EXPERT_NIBBLE_BUILT
    if (first < 0 || n <= first || n > 16) return (int) cudaErrorInvalidValue;
    uintptr_t al = (uintptr_t) gu_dst | (uintptr_t) d_dst | gu_stride | d_stride | zero_bytes;
    for (int q = first; q < n; ++q) al |= (uintptr_t) slots[q];
    if (al % 16 != 0 || gu_stride < (uint64_t) kRows * L.raw_gu_row || d_stride < L.down_bytes) return (int) cudaErrorInvalidValue;
    strata::kernels::NibGgufArgs a{};
    a.dev = nullptr;
    for (int q = first; q < n; ++q) a.p[q] = slots[q];
    a.first = first;
    a.n = n;
    a.gu = (uint8_t*) gu_dst;
    a.gu_stride = gu_stride;
    a.d = (uint8_t*) d_dst;
    a.d_stride = d_stride;
    a.zero16 = zero_bytes / 16;
    a.bad = nullptr;
    return launch_gguf(L, a, false, (cudaStream_t) stream);
#else
    (void) L; (void) slots; (void) first; (void) n; (void) gu_dst; (void) gu_stride; (void) d_dst; (void) d_stride;
    (void) zero_bytes; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

int hash_slots(const LayerVram& L, const unsigned long long* slot_ptrs, int64_t n, unsigned long long* out, void* stream) {
#if STRATA_EXPERT_NIBBLE_BUILT
    if (n <= 0) return 0;
    if (L.hashed == 0) return (int) cudaErrorInvalidValue;
    cudaStream_t s = (cudaStream_t) stream;
    const cudaError_t e = cudaMemsetAsync(out, 0, (size_t) n * sizeof(unsigned long long), s);
    if (e != cudaSuccess) return (int) e;
    // ~2.7 MB a slot: 32 blocks of 256 threads each, ~21 16-byte loads a thread
    strata::kernels::nib_hash_kernel<<<dim3(32, (unsigned) n), 256, 0, s>>>(slot_ptrs, L.hashed, out);
    return (int) cudaGetLastError();
#else
    (void) L; (void) slot_ptrs; (void) n; (void) out; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

}  // namespace strata::core::nibble

// ---- Volta prompt experts (STRATA_PF_WMMA): a group's experts as one launch of FP16 tensor-core tiles, the weights
// dequantized into shared memory by dq_dispatch (the FP16 path's own formulas), the activations FP16, FP32 sums.
// Replaces MMQ's dp4a products on sm_70, and the FP16 path's dequantize-to-global + one cuBLAS call per expert.
