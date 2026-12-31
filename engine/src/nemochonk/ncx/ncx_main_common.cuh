// ncx: ncx_main_common.cuh - part 01 of the ncx_main split. defines, timers, host memory queries, host bf16/f32 converters, pp dp4a flag
// ncx_main.cu - NemoChonk-Nano-95B-A7B runtime for .strata v3.1 packs on NVIDIA GPUs (nc-cuda lane).
//
// What it is: a thin engine over the kernel library of PR #10138 (nc_kernels.cu: GDP, sparse-MQA/DSA, wide residual,
// router, bf16 GEMM) with its own .strata loader (ncx_pack.*) and codec-aware routed experts (ncx_kernels.cu).
// The trunk is decoded once to BF16 on the GPU (S8_K / S6_K + inverse FWHT128); routed experts stay packed in VRAM and
// are decoded on the fly (S2_E8P / S3_K / MXFP4).
//
// Modes:
//   ncx s5check --model PACK                          decode the Section 5 golden vectors on the GPU and compare
//   ncx run     --model PACK --ids 1,2,3 [--gen N]    greedy decode from token ids
//   ncx golden  --model PACK --prompts prompts.json --out DIR [--max-prompts N]   teacher-forced top-64 + lse per position
//   ncx dumptaps --model PACK --ids ... --taps DIR    streams after every block (first 24 tokens), float32
#include "kernels/kernels.hpp"
#include "sampling/sampling.hpp"
#include "strata/core/serve_stop_bound.hpp"
#include "strata/platform/vram_guard.hpp"
#include "strata/platform/vram_guard_driver.hpp"
#include "ncx_arch.hpp"
#include "ncx_prefill_clamp.hpp"
#include "ncx_ram_policy.hpp"
#include "ncx_cpu_expert.hpp"
#include "ncx_kernels.hpp"
#include "ncx_kvarena.hpp"
#include "ncx_kv_stream.hpp"
#include "ncx_pack.hpp"
#include "ncx_elastic_hip.hpp"
#include "ncx_peer.hpp"
#include "ncx_tp2.cuh"
#include "ncx_sm120.hpp"
#include "ncx_vision.hpp"
#include "kernels/pdl.cuh"
#if !defined(STRATA_USE_HIP)
#include "strata/cuda/head_lora.cuh"
#include <cublasLt.h>
#endif
#include <type_traits>

#ifndef NCX_VERSION
#define NCX_VERSION "0.2.35-ncx"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <functional>
#include <future>
#include <numeric>
#include <sstream>
#include <string>
// sp-mega 12-19: the early shared expert / parallel down projection default ON for NVIDIA; OFF for HIP (only a syntax compile ran there, and HIP had an early-path regression before)
#if defined(STRATA_USE_HIP)
#define NCX_MEGA_DEFAULT false
#else
#define NCX_MEGA_DEFAULT true
#endif
#include <thread>
#include <vector>

using namespace strata::nemochonk;
using bf16 = __nv_bfloat16;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            if (e_ == cudaErrorNoKernelImageForDevice) {                                                   \
                int dev_ = 0, maj_ = 0, min_ = 0;                                                          \
                if (cudaGetDevice(&dev_) == cudaSuccess) {                                                 \
                    cudaDeviceGetAttribute(&maj_, cudaDevAttrComputeCapabilityMajor, dev_);                \
                    cudaDeviceGetAttribute(&min_, cudaDevAttrComputeCapabilityMinor, dev_);                \
                }                                                                                          \
                std::fprintf(stderr,                                                                       \
                             "[ncx] GPU%d has compute capability sm_%d%d, which is not included in this binary's CUDA images. " \
                             "Rebuild with -DCMAKE_CUDA_ARCHITECTURES=%d%d (e.g. CUDA 11.8/12.x for sm_60/sm_61).\n", \
                             dev_, maj_, min_, maj_, min_);                                                \
            }                                                                                              \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

// --vram-reserve-mib N: VRAM left free for other programs (the app's "GPU memory for other apps"); < 0 = the arch table default (0.375 GiB)
static double g_vram_reserve_mib = -1;

// Also report on the serve pipe: stderr can be disabled before READY.
static void refuse_head_lora(const char* reason) {
    std::fprintf(stderr, "ncx: %s\n", reason);
    std::printf("ERR head_lora %s\n", reason);
}

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// available host RAM in bytes (reclaimable page cache counts as available): /proc/meminfo MemAvailable on Linux, GlobalMemoryStatusEx on Windows
// (the Windows build used to read /proc/meminfo, got 0 and had no pinned RAM tier at all: every expert outside VRAM came from the file)
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX  // std::min / std::max are used all over this file
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#ifdef PASCAL
#undef PASCAL  // windows.h defines PASCAL as __stdcall, colliding with ncx::ArchClass::PASCAL
#endif
// With `pack`, only the pages of its mapped view leave the working set. Use this once the expert tiers are filled: EmptyWorkingSet would
// drop them too, and each of their pages then faults again when a CPU expert first reads it.
static void ncx_trim_working_set(const ncx::Pack* pack = nullptr) {
    if (pack) {
        if (pack->map && pack->size) (void)VirtualUnlock((LPVOID)pack->map, (SIZE_T)pack->size);  // FALSE + ERROR_NOT_LOCKED = the unlocked pages were trimmed
        return;
    }
    using TrimFn = BOOL (WINAPI *)(HANDLE);
    static const TrimFn fn = reinterpret_cast<TrimFn>(
        GetProcAddress(GetModuleHandleA("kernel32.dll"), "K32EmptyWorkingSet"));
    if (fn) (void)fn(GetCurrentProcess());
}
static double ncx_host_avail_bytes() {
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return 0.0;
    return (double)ms.ullAvailPhys;
}
static double ncx_host_total_phys_bytes() {
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return 0.0;
    return (double)ms.ullTotalPhys;
}
// Windows system commit headroom usable after keeping a safety margin free (#12023, mirroring DSv4.1 70d8bb85a3).
// Returns < 0 when commit guard is disabled via NCX_NO_COMMIT_CAP=1.
static double ncx_host_commit_usable_gib(bool vision_cpu, double* out_avail_gib = nullptr, double* out_total_gib = nullptr) {
    const char* nc = std::getenv("NCX_NO_COMMIT_CAP");
    if (nc && nc[0] != '\0' && std::strcmp(nc, "0") != 0 && std::strcmp(nc, "false") != 0) return -1.0;
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof ms;
    if (!GlobalMemoryStatusEx(&ms)) return -1.0;
    const double av = (double)ms.ullAvailPageFile / 1073741824.0;
    const double tot = (double)ms.ullTotalPageFile / 1073741824.0;
    if (out_avail_gib) *out_avail_gib = av;
    if (out_total_gib) *out_total_gib = tot;
    return ncx::win_commit_usable_gib(av, tot, vision_cpu);
}
static void ncx_prefetch_mmap(const void* ptr, size_t bytes) {
    if (!ptr || !bytes) return;
    struct RangeEntry { void* addr; SIZE_T size; };
    using PrefetchFn = BOOL (WINAPI *)(HANDLE, ULONG_PTR, RangeEntry*, ULONG);
    static const PrefetchFn fn = reinterpret_cast<PrefetchFn>(
        GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory"));
    if (fn) {
        RangeEntry r{const_cast<void*>(ptr), bytes};
        (void)fn(GetCurrentProcess(), 1, &r, 0);
    }
}
#else
#include <sys/mman.h>
static void ncx_trim_working_set(const ncx::Pack* = nullptr) {}
static void ncx_prefetch_mmap(const void* ptr, size_t bytes) {
    if (!ptr || !bytes) return;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = p & ~(uintptr_t)4095;
    (void)madvise(reinterpret_cast<void*>(aligned), bytes + (size_t)(p - aligned), MADV_WILLNEED);
}
static double ncx_host_total_phys_bytes() { return 0.0; }
static double ncx_host_commit_usable_gib(bool, double* out_avail_gib = nullptr, double* out_total_gib = nullptr) {
    if (out_avail_gib) *out_avail_gib = -1.0;
    if (out_total_gib) *out_total_gib = -1.0;
    return -1.0;
}
static double ncx_host_avail_bytes() {
    double avail = 0.0;
    {
        std::ifstream mi("/proc/meminfo");
        std::string k, unit;
        double v;
        while (mi >> k >> v >> unit)
            if (k == "MemAvailable:") { avail = v * 1024.0; break; }
    }
    // Respect Linux cgroup v2/v1 memory limits (containers / 32 GiB RAM emulation) when tighter than host MemAvailable.
    auto read_u64 = [](const char* path, uint64_t& out) -> bool {
        std::ifstream f(path);
        std::string s;
        if (!(f >> s) || s == "max") return false;
        char* end = nullptr;
        unsigned long long v = std::strtoull(s.c_str(), &end, 10);
        if (!end || *end != '\0') return false;
        out = (uint64_t)v;
        return true;
    };
    uint64_t lim = 0, cur = 0;
    const bool cg_v2 = read_u64("/sys/fs/cgroup/memory.max", lim) && read_u64("/sys/fs/cgroup/memory.current", cur);
    const bool cg_v1 = !cg_v2 && read_u64("/sys/fs/cgroup/memory/memory.limit_in_bytes", lim) && read_u64("/sys/fs/cgroup/memory/memory.usage_in_bytes", cur);
    if ((cg_v2 || cg_v1) && lim > 0 && lim < (1ull << 60)) {
        // Reclaimable file page cache inside the cgroup can be evicted; subtract only anonymous usage when available.
        uint64_t reclaimable = 0;
        {
            std::ifstream st(cg_v2 ? "/sys/fs/cgroup/memory.stat" : "/sys/fs/cgroup/memory/memory.stat");
            std::string k;
            uint64_t v = 0;
            while (st >> k >> v) {
                if (cg_v2) {
                    if (k == "inactive_file" || k == "file") reclaimable = std::max(reclaimable, v);
                } else {
                    if (k == "total_cache" || k == "cache" || k == "total_inactive_file" || k == "inactive_file")
                        reclaimable = std::max(reclaimable, v);
                }
            }
        }
        const uint64_t eff_used = cur > reclaimable ? cur - reclaimable : 0;
        const double cg_avail = lim > eff_used ? (double)(lim - eff_used) : 0.0;
        if (avail <= 0.0 || cg_avail < avail) avail = cg_avail;
    }
    return avail;
}
#endif

// cudaMemGetInfo, made right for unified memory (nc-spark lane). On the GB10 (DGX Spark) the GPU's "free" memory is the system's
// MemFree: the page cache of the pack just read (47 GiB) counts as used, so the planner saw 54 of 122 GiB, picked a 20 GiB expert
// POOL and then read experts from SSD. The cache is reclaimable, so on an integrated GPU free = max(cudaMemGetInfo, MemAvailable).
static void ncx_mem_info(size_t* fb, size_t* tb) {
    CK(cudaMemGetInfo(fb, tb));
    static int integrated = -1;
    if (integrated < 0) {
        int v = 0;
        cudaDeviceGetAttribute(&v, cudaDevAttrIntegrated, 0);
        integrated = v;
    }
    if (!integrated || std::getenv("NCX_NO_UMA_AVAIL")) return;
#if defined(_WIN32)
    return;  // Windows UMA (Strix): cudaMemGetInfo follows the WDDM budget, left as it was
#endif
    const double avb = ncx_host_avail_bytes();
    if (avb > 0) {
        const size_t av = (size_t)avb;
        if (av > *fb) *fb = std::min(av, *tb);
    }
}

static inline float bf2f_host(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static uint16_t f2bf(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    if ((b & 0x7F800000u) == 0x7F800000u) return (uint16_t)(b >> 16);
    b += 0x7FFFu + ((b >> 16) & 1);
    return (uint16_t)(b >> 16);
}

namespace {

constexpr int H = 3072, R = 3, VOCAB = 262144, LAT = 768, IDIM = 4096, NEXP = 512, TOPK = 10;
constexpr int HIST_SLOTS = 32;  // E9: lossless speculative verify windows of up to 32 rows
constexpr int GDP_HEADS = 24, GDP_QK = 128, GDP_V = 64, GDP_HH = 3;
constexpr int DQ = GDP_HEADS * GDP_QK, DK = GDP_HEADS * GDP_HH * GDP_QK, DV = GDP_HEADS * GDP_HH * GDP_V, DG = GDP_HEADS * GDP_V;
constexpr int DD = GDP_HEADS, DB = GDP_HEADS * GDP_HH;
constexpr int GDP_FUSED = DQ + DK + DV + DG + DD + DB;  // 18528
constexpr int ATT_HEADS = 16, ATT_HD = 256, IDX_HEADS = 4, IDX_HD = 128, DSA_TOPK = 2048, IDX_TILE = 32;
constexpr float EPS = 1e-5f, DSA_EPS = 1e-6f, CLAMP = 16.0f, MAX_FORGET = 0.1f, ROUTED_SCALE = 3.16f;

static bool pp_dp4a_requested(bool arch_default = false) {
#if defined(STRATA_USE_HIP)
    (void)arch_default;
    return false;
#else
    if (const char* value = std::getenv("NCX_PP_DP4A")) return std::atoi(value) != 0;
    return arch_default;
#endif
}

static bool pp_x16_requested(ncx::ArchClass cls) {
    const char* value = std::getenv("NCX_PP_X16");
    return value ? std::atoi(value) != 0 : cls != ncx::ArchClass::PASCAL;
}

// DP4A reuses the BF16 dequant buffer. Size it for the widest input.
static size_t pp_scratch_elems(int rows, bool x16) {
    return ncx::pp_dp4a_bytes(rows, 12288, x16) / sizeof(bf16);
}

// Exact device bytes allocated by load_dmtp for every GDP layer's compact ver_fused buffer (zero ssm_hist, saves ~208 MiB VRAM).
static constexpr size_t gdp_history_bytes(size_t ngdp) {
    return ngdp * (size_t)HIST_SLOTS * (size_t)GDP_FUSED * sizeof(bf16);
}
// Auto-select MTP resident experts: full all-512 on >=22 GiB cards (24 GB 3090/4090, 32 GB 5090, 96 GB PRO 6000) for +45% acceptance;
// Hot-64 on <=16 GiB tight-VRAM cards to protect the main model's expert pool. NCX_MTP_HOT_EXPERTS always overrides.
// An mtp-*.gguf file has no routing prior to pick the hot ones by, so all of its experts are resident unless the variable says otherwise.
static int default_mtp_hot_experts(double budget_gib, bool gguf) {
    if (const char* v = std::getenv("NCX_MTP_HOT_EXPERTS")) {
        const int n = std::atoi(v);
        return (n <= 0 || n >= NEXP) ? NEXP : n;
    }
    return (gguf || budget_gib >= 22.0) ? NEXP : 64;
}
static bool file_is_gguf(const std::string& path) {
    char magic[4] = {};
    if (FILE* f = std::fopen(path.c_str(), "rb")) {
        if (std::fread(magic, 1, 4, f) != 4) magic[0] = 0;
        std::fclose(f);
    }
    return std::memcmp(magic, "GGUF", 4) == 0;
}
// VRAM of the draft layer: exact mixed-codec expert footprint (<=64 MXFP4 + remaining S2_E8P for DMTP5 pack;
// all-MXFP4 for mtp-*.gguf) plus configurable proxy context and INT8 KV ring window deltas.
static double mtp_plan_gib(double budget_gib, const std::string& path) {
    const bool gguf = file_is_gguf(path);
    const int hot = default_mtp_hot_experts(budget_gib, gguf);
    int req_ctx = 512;
    if (const char* penv = std::getenv("NCX_MTP_PROXY_CTX")) req_ctx = std::atoi(penv);
    req_ctx = std::max(512, std::min(32768, ((req_ctx + 31) / 32) * 32));
    const double proxy_delta_mib = ((double)(req_ctx - 512) / 32.0) * (48.0 * 32.0 * 20.0 + 40.0) / 1048576.0;
    int w_req = std::getenv("NCX_MTP_WINDOW") ? std::atoi(std::getenv("NCX_MTP_WINDOW")) : 8192;
    w_req = std::max(1024, std::min(32768, w_req));
    int wp2 = 1024;
    while ((wp2 << 1) <= w_req) wp2 <<= 1;
    const double win_delta_mib = ((double)wp2 - 8192.0) * (double)(ATT_HD * 2 + 8) / 1048576.0;
    if (gguf) return (1843.20 + proxy_delta_mib + win_delta_mib) / 1024.0;
    if (hot <= 0 || hot >= NEXP) return (1095.68 + proxy_delta_mib + win_delta_mib) / 1024.0;
    const int n_mx = std::min(hot, 64);
    const int n_s2 = std::max(0, std::min(hot, NEXP) - 64);
    const double exp_mib = (double)n_mx * 3.19 + (double)n_s2 * 1.641;
    return (164.48 + exp_mib + proxy_delta_mib + win_delta_mib) / 1024.0;
}

// Per-layer non-uniform slot priority weights for the 28 MoE layers: layers 0..5 receive ~1.3-1.4x priority
// during hot-pool seeding and LRU eviction (NCX_LAYER_WEIGHT=0 disables).
static constexpr float kLayerSlotWeights[28] = {
    1.40f, 1.38f, 1.35f, 1.32f, 1.30f, 1.28f,
    1.15f, 1.12f, 1.10f, 1.08f, 1.05f, 1.03f,
    1.00f, 1.00f, 1.00f, 1.00f, 0.98f, 0.98f,
    0.96f, 0.96f, 0.94f, 0.94f, 0.92f, 0.92f,
    0.90f, 0.90f, 0.88f, 0.88f
};
static constexpr float kLayerSlotInvWeights[28] = {
    1.0f / 1.40f, 1.0f / 1.38f, 1.0f / 1.35f, 1.0f / 1.32f, 1.0f / 1.30f, 1.0f / 1.28f,
    1.0f / 1.15f, 1.0f / 1.12f, 1.0f / 1.10f, 1.0f / 1.08f, 1.0f / 1.05f, 1.0f / 1.03f,
    1.0f / 1.00f, 1.0f / 1.00f, 1.0f / 1.00f, 1.0f / 1.00f, 1.0f / 0.98f, 1.0f / 0.98f,
    1.0f / 0.96f, 1.0f / 0.96f, 1.0f / 0.94f, 1.0f / 0.94f, 1.0f / 0.92f, 1.0f / 0.92f,
    1.0f / 0.90f, 1.0f / 0.90f, 1.0f / 0.88f, 1.0f / 0.88f
};
static inline float layer_slot_weight(int moe_layer) {
    static const bool on = !std::getenv("NCX_LAYER_WEIGHT") || std::atoi(std::getenv("NCX_LAYER_WEIGHT")) != 0;
    if (!on || moe_layer < 0) return 1.0f;
    return kLayerSlotWeights[moe_layer < 28 ? moe_layer : 27];
}
static inline float layer_slot_inv_weight(int moe_layer) {
    static const bool on = !std::getenv("NCX_LAYER_WEIGHT") || std::atoi(std::getenv("NCX_LAYER_WEIGHT")) != 0;
    if (!on || moe_layer < 0) return 1.0f;
    return kLayerSlotInvWeights[moe_layer < 28 ? moe_layer : 27];
}

// A trunk linear [N,K]: S8_K (int8 + per-64 float scale), native sub-byte (S4_K / S3_K / MXFP4), or plain BF16
struct QLin {
    int N = 0, K = 0;
    int code = 0;         // C_S8_K, C_S4_K, C_S3_K, C_MXFP4, or 0 (BF16)
    bool fwht = false;
    int8_t* q = nullptr;
    float* sc = nullptr;
    uint8_t* raw = nullptr;   // S4_K: q4[N,K/2]; S3_K: lo2[N,K/4]; MXFP4: nib[N,K/2]
    uint8_t* hi = nullptr;    // S3_K: hi1[N,K/8]; MXFP4: ue8m0[N,K/32]
    uint16_t* sd = nullptr;   // S4_K / S3_K: fp16 D[N,K/256]
    uint32_t* su = nullptr;   // S4_K / S3_K: u8x4[N,K/256]
    bf16* bf = nullptr;
    bool is_qsub() const { return code == ncx::C_S4_K || code == ncx::C_S3_K || code == ncx::C_MXFP4; }
    bool is_iq() const { return ncx::code_is_gguf_iq(code); }
};

constexpr int NCX_MAX_SLOTS = 4;
struct GdpState {
    bf16 *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr;
    float* ssm = nullptr;
};
struct Gdp : GdpState {
    QLin w_in, wo;
    QLin w_in_parts[6];  // GGUF heterogeneous split GDP input projections: q, k, v, gate, decay, beta
    bool split_in = false;
    bf16 *conv_w = nullptr, *o_norm = nullptr;
    float *A_log = nullptr, *dt_bias = nullptr;
    GdpState state(int slot) const {
        return {q_conv + slot * DQ * 3, k_conv + slot * DK * 3, v_conv + slot * DV * 3,
                ssm + slot * GDP_HEADS * GDP_V * GDP_QK};
    }
    // speculative verify: compact raw verify inputs [HIST_SLOTS, GDP_FUSED] BF16 (~6 MiB total across all GDP layers, replaces ~142-217 MiB ssm_hist)
    bf16* ver_fused = nullptr;
    bf16 *q_hist = nullptr, *k_hist = nullptr, *v_hist = nullptr;
    float* ssm_hist = nullptr;
};
struct DsaCache {
    void *kc = nullptr, *vc = nullptr;
    void *ks = nullptr, *vs = nullptr;     // Task 18/18c: planar Q8_0 (fp16) or FP8 (f32) scales
    bf16 *ikc = nullptr;
    void *ikc_f16 = nullptr;               // Task 18: fp16 indexer key cache for sm120 exact FP16 top-k indexer
#if defined(STRATA_USE_HIP)
    void *kc_init = nullptr, *vc_init = nullptr;
    bf16 *ikc_init = nullptr;              // #11860: initial 8K dynamic hipMalloc KV buffers (restored on kv_trim)
#endif
};
struct Dsa : DsaCache {
    QLin wq, wo;
    bf16 *wk = nullptr, *wv = nullptr, *idx_wk = nullptr, *idx_wq_b = nullptr, *idx_wp = nullptr;
    bf16 *qn_w = nullptr, *qn_b = nullptr, *kn_w = nullptr, *kn_b = nullptr;
    ncx::KvStreamLayer kv_stream;  // populated when --kv-resident streamed host-pinned DSA KV is active
    DsaCache extra[NCX_MAX_SLOTS - 1];
    DsaCache& cache(int slot) { return slot ? extra[slot - 1] : static_cast<DsaCache&>(*this); }
};
struct Layer {
    int lid = 0, mixer = 0 /*0 none,1 gdp,2 dsa*/, ffn = 0 /*0 none,1 dense,2 moe*/, moe_slot = -1;
    bf16* attn_norm = nullptr;
    float *a_read = nullptr, *a_write = nullptr, *a_ret = nullptr;
    Gdp gdp;
    Dsa dsa;
    std::vector<std::pair<const void*, size_t>> pf;  // sp-trunk: weight ranges that the L2 warm-up of the previous layer reads
    bf16* ffn_norm = nullptr;
    float *f_read = nullptr, *f_write = nullptr, *f_ret = nullptr;
    QLin d_w1, d_w2;
    float* sc_read = nullptr;
    bf16* sc_norm = nullptr;
    bf16* gate = nullptr;
    float* router_bias = nullptr;
    bf16 *down = nullptr, *up = nullptr, *latent_norm = nullptr;
    QLin down_q, up_q;
    QLin sh_w1, sh_w2;
};

// routed-expert storage: either every slab resident in one exact copy of Section 4 (FULL), or a slot pool in VRAM
// fed from pinned host RAM / ordinary pageable host RAM / the mmap'd pack (POOL) with a non-evicting scratch region for prefill batches
struct Tier {
    bool full = true;
    uint8_t* d_pool = nullptr;
    size_t slot_bytes = 0;
    int nslots = 0, nscratch = 0, nhot = 0, nhot_active = 0;  // slots [0,nhot_active) live hot slots, [nhot,nslots) uniform scratch slots
    std::vector<size_t> slot_off;   // slot -> byte offset in d_pool
    std::vector<uint32_t> slot_cap;  // slot -> capacity in bytes
    std::vector<int> slot_g;      // slot -> global expert (-1 free)
    std::vector<int> res;         // global expert -> slot (-1 not resident)
    std::vector<uint64_t> last;   // slot -> last use clock
    uint64_t clock = 1;
    struct PinSlice {
        uint8_t* h = nullptr;
        uint8_t* d = nullptr;
        uint64_t bytes = 0;
    };
    std::vector<PinSlice> pin_slices;   // sliced pinned host allocations (avoids Windows WDDM single-alloc ceiling & HIP compaction spikes)
    std::vector<uint8_t*> pin_ptr;      // global expert -> host pointer in pin_slices (nullptr if not pinned)
    std::vector<uint8_t*> pin_dev;      // global expert -> device-mapped pointer in pin_slices (nullptr if unmapped/not pinned)
    bool direct_pin = false;            // true when 100% of experts reside in VRAM hot slots + device-mapped pinned RAM (unlocks hipGraph!)
    uint64_t pin_bytes = 0;
    inline bool is_pinned(int g) const {
        return !pin_ptr.empty() && pin_ptr[(size_t)g] != nullptr;
    }
    inline const uint8_t* pin_host_ptr(int g) const {
        return !pin_ptr.empty() ? pin_ptr[(size_t)g] : nullptr;
    }
    inline const uint8_t* pin_dev_ptr(int g) const {
        return !pin_dev.empty() ? pin_dev[(size_t)g] : nullptr;
    }
    void free_pin() {
        for (auto& s : pin_slices) {
            if (s.h) (void)cudaFreeHost(s.h);
        }
        pin_slices.clear();
        std::fill(pin_ptr.begin(), pin_ptr.end(), nullptr);
        std::fill(pin_dev.begin(), pin_dev.end(), nullptr);
        pin_bytes = 0;
        direct_pin = false;
    }
    std::unique_ptr<uint8_t[]> h_pageable;   // stable uninitialized ordinary-pageable slabs; never resized after setup or while CPU jobs can refer to them
    std::vector<int64_t> pageable_off; // global expert -> offset in h_pageable (-1 not pageable; empty when the tier is off or setup failed)
    uint64_t pageable_bytes = 0;
    uint64_t hits = 0, misses = 0, fetch_bytes = 0, ssd_reads = 0, scratch_fetch = 0, cpu_expert_calls = 0;
    uint64_t cpu_short_layers = 0, cpu_short_experts = 0, cpu_short_pairs = 0;
    std::vector<float> heat;        // decayed use count per expert (seeded from the pack prior): admission into the pool
    std::vector<uint8_t> miss_heat;  // consecutive CPU-served misses per expert (promotion into VRAM at cpu_admit)
    static constexpr int NSTAGE = 16;  // pinned staging ring for pageable-RAM and PACK slabs (never pass pageable homes to cudaMemcpyAsync)
    uint8_t* h_stage = nullptr;
    bool stage_unavailable = false;  // allocation/setup failed: use synchronous copies from the valid source home
    cudaEvent_t stage_ev[NSTAGE] = {};
    bool stage_used[NSTAGE] = {};
    int stage_cur = 0;
};

// NCX_PP_READAHEAD=1 (default ON for pool prefill): persistent host-only readers filling the pinned staging ring ahead of H2D copies.
class PPReadPool {
public:
    struct Job {
        const ncx::Pack* pack = nullptr;  // non-null: pread_expert; null: memcpy from src
        const ncx::Expert* exp = nullptr;
        const uint8_t* src = nullptr;
        uint8_t* dst = nullptr;
        uint64_t off = 0;
        size_t bytes = 0;
        int home = 0, slot = 0, stage = 0;
        bool done = false, ok = false;
    };
    explicit PPReadPool(int n = 4) {
        workers.reserve((size_t)n);
        for (int i = 0; i < n; ++i) workers.emplace_back([this] { run(); });
    }
    ~PPReadPool() {
        { std::lock_guard<std::mutex> lock(mu); stopping = true; }
        work_cv.notify_all();
        for (auto& t : workers) t.join();
    }
    void submit(Job* j) {
        { std::lock_guard<std::mutex> lock(mu); queue.push_back(j); }
        work_cv.notify_one();
    }
    bool wait(Job* j) {
        std::unique_lock<std::mutex> lock(mu);
        done_cv.wait(lock, [&] { return j->done; });
        return j->ok;
    }
private:
    void run() {
        for (;;) {
            Job* j = nullptr;
            {
                std::unique_lock<std::mutex> lock(mu);
                work_cv.wait(lock, [&] { return stopping || !queue.empty(); });
                if (queue.empty()) { if (stopping) return; continue; }
                j = queue.front();
                queue.pop_front();
            }
            bool ok = true;
            if (j->pack) ok = j->exp ? j->pack->pread_expert(*j->exp, j->dst) : j->pack->pread_all(j->dst, j->off, j->bytes);
            else std::memcpy(j->dst, j->src, j->bytes);
            {
                std::lock_guard<std::mutex> lock(mu);
                j->ok = ok;
                j->done = true;
            }
            done_cv.notify_one();
        }
    }
    std::mutex mu;
    std::condition_variable work_cv, done_cv;
    std::deque<Job*> queue;
    std::vector<std::thread> workers;
    bool stopping = false;
};

static bool parse_kv_type_str(const char* v, NcKvType& out) {
    if (!v || !*v) return false;
    if (std::strcmp(v, "bf16") == 0 || std::strcmp(v, "BF16") == 0) { out = NcKvType::BF16; return true; }
    if (std::strcmp(v, "q8") == 0 || std::strcmp(v, "q8_0") == 0 || std::strcmp(v, "Q8_0") == 0 ||
        std::strcmp(v, "int8") == 0 || std::strcmp(v, "INT8") == 0) { out = NcKvType::Q8_0; return true; }
    if (std::strcmp(v, "q4") == 0 || std::strcmp(v, "q4_0") == 0 || std::strcmp(v, "Q4_0") == 0 ||
        std::strcmp(v, "int4") == 0 || std::strcmp(v, "INT4") == 0) { out = NcKvType::Q4_0; return true; }
    if (std::strcmp(v, "fp8") == 0 || std::strcmp(v, "FP8") == 0 || std::strcmp(v, "e4m3") == 0) { out = NcKvType::FP8; return true; }
    return false;
}
static NcKvType parse_kv_type() {
    const char* v = std::getenv("NCX_KV_TYPE");
    NcKvType out = NcKvType::BF16;
    if (parse_kv_type_str(v, out)) return out;
    return NcKvType::BF16;
}
static bool want_elastic_kv_budget(double budget_gib, int ctx, bool integrated = false) {
#if defined(STRATA_USE_HIP)
    (void)budget_gib; (void)ctx; (void)integrated;
    // On HIP (Windows TheRock aliases VMM BOs; Linux ROCm AMDKFD fails to reclaim VRAM on hipMemUnmap/hipMemRelease,
    // leaks ~48 MiB per reset(), hits hipMemCreate OOM at 64K/128K even after trimming 3.69 GiB from PoolArena,
    // and faults with hipErrorIllegalAddress on reset/remap in ident2), keep OOTB on plain upfront hipMalloc KV
    // (+ auto --kv-resident streamed host KV at large contexts: 8 GB @ 128K+, 12 GB @ 256K+, 16-24 GB @ 512K+).
    // Explicit opt-in remains available via --kv-grow or NCX_ELASTIC_KV=2.
    if (const char* ek = std::getenv("NCX_ELASTIC_KV")) return std::atoi(ek) >= 2;
    return false;
#else
    (void)integrated;
    if (const char* ek = std::getenv("NCX_ELASTIC_KV")) return std::atoi(ek) != 0;
    // Auto-enable CUDA VMM elastic KV on <=24.5 GiB cards (8-24 GB pool cards) OR whenever ctx > 131072
    // so startup never burns 2.5-10 GiB of VRAM for empty KV rows at 256K/512K/1M.
    return (budget_gib > 0.0 && budget_gib <= 24.5) || ctx > 131072;
#endif
}

// Layer split: the thread that owns the next stage's engine (its GPU is current there, its thread_local kernel scratch is its own). Jobs run in order.
struct SplitWorker {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::packaged_task<void()>> jobs;
    bool stop = false;
    std::thread th;
    explicit SplitWorker(int dev) {
        th = std::thread([this, dev] {
            cudaSetDevice(dev);
            for (;;) {
                std::packaged_task<void()> job;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [this] { return stop || !jobs.empty(); });
                    if (jobs.empty()) return;
                    job = std::move(jobs.front());
                    jobs.pop_front();
                }
                job();
            }
        });
    }
    std::future<void> submit(std::function<void()> f) {
        std::packaged_task<void()> t(std::move(f));
        std::future<void> done = t.get_future();
        {
            std::lock_guard<std::mutex> lk(mu);
            jobs.push_back(std::move(t));
        }
        cv.notify_one();
        return done;
    }
    void run(std::function<void()> f) { submit(std::move(f)).get(); }
    ~SplitWorker() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_one();
        if (th.joinable()) th.join();
    }
};

struct Engine;
static Engine* g_prof_engine = nullptr;
struct Engine {
    ~Engine() {
        if (cpool) cpool.reset();
        if (pp_read_pool) pp_read_pool.reset();
        if (stc) (void)cudaStreamSynchronize(stc);
        if (st2) (void)cudaStreamSynchronize(st2);
        if (st3) (void)cudaStreamSynchronize(st3);
        if (st) (void)cudaStreamSynchronize(st);
        if (sm120_ready && (sm120_kv_planar || sm120_planar_kv_store_hits > 0 || sm120_planar_kv_attn_hits > 0)) {
            std::fprintf(stderr, "[ncx-sm120] DISPATCH_SUMMARY planar_kv_store=%llu planar_kv_attn=%llu\n",
                         (unsigned long long)sm120_planar_kv_store_hits,
                         (unsigned long long)sm120_planar_kv_attn_hits);
        }
        if (sm120_v3_ready) ncx::sm120::v3_print_dispatch_summary();
#if !defined(STRATA_USE_HIP)
        if (tp_rank == 0 && tp_comm) tp_comm->print_summary();
#endif
        if (sm120_overlap_on) {
            ncx::sm120::overlap_destroy();
            sm120_overlap_on = false;
        }
        if (kv_stream_on) {
            release_tmp_kv_mirror();
            uint64_t tot_h = 0, tot_m = 0;
            uint64_t ssd_w = 0, ssd_r = 0, ssd_calls = 0, ssd_full = 0;
            size_t ssd_rb = 0;
            for (const auto& l : L) {
                if (l.mixer != 2) continue;
                if (l.dsa.kv_stream.hot_cache_ready) {
                    uint64_t h = 0, m = 0;
                    l.dsa.kv_stream.read_hot_stats(h, m);
                    tot_h += h;
                    tot_m += m;
                }
                if (l.dsa.kv_stream.ssd_spill) {
                    ssd_w += l.dsa.kv_stream.ssd_write_rows_cnt;
                    ssd_r += l.dsa.kv_stream.ssd_read_rows_cnt;
                    ssd_calls += l.dsa.kv_stream.ssd_read_calls_cnt;
                    ssd_full += l.dsa.kv_stream.ssd_full_scan_rows_equiv;
                    ssd_rb = l.dsa.kv_stream.kv_rb;
                }
            }
            if (tot_h + tot_m > 0) {
                std::fprintf(stderr, "[kv] hot-page VRAM cache stats: %llu hits, %llu misses (%.2f%% VRAM hit rate)\n",
                             (unsigned long long)tot_h, (unsigned long long)tot_m,
                             100.0 * (double)tot_h / (double)(tot_h + tot_m));
            }
            if (kv_ssd_spill_on && (ssd_w > 0 || ssd_r > 0 || ssd_full > 0)) {
                const double bytes_per_row = (double)(2u * ssd_rb);
                const double w_mib = (double)ssd_w * bytes_per_row / 1048576.0;
                const double r_mib = (double)ssd_r * bytes_per_row / 1048576.0;
                const double f_mib = (double)ssd_full * bytes_per_row / 1048576.0;
                const double red = (ssd_r > 0) ? ((double)ssd_full / (double)ssd_r) : (double)ssd_full;
                std::fprintf(stderr,
                             "[kv] E12_SSD_SPILL_STATS writes=%llu rows (%.1f MiB) selective_reads=%llu rows (%.1f MiB, %llu pread_runs) vs full_scan=%.1f MiB (%.1fx I/O reduction)\n",
                             (unsigned long long)ssd_w, w_mib, (unsigned long long)ssd_r, r_mib,
                             (unsigned long long)ssd_calls, f_mib, red);
            }
            kv_ssd_stage.release();
        }
#if defined(STRATA_USE_HIP)
        ncx::hip_iq_dump_w2_zstat();
        for (uint8_t* p : d_hip_colw2_layers) { if (p) (void)cudaFree(p); }
        d_hip_colw2_layers.clear();
        if (d_hip_colw2_ptrs) { (void)cudaFree(d_hip_colw2_ptrs); d_hip_colw2_ptrs = nullptr; }
#else
        if (prefill_lt) (void)cublasLtDestroy(prefill_lt);
#endif
        if (arch_ready) (void)cudaDeviceSynchronize();
        // Issue #11745: explicitly unregister pinned host vectors and release pinned host allocations before destruction.
        if (h_lat_registered && !h_lat.empty()) {
            (void)cudaHostUnregister(h_lat.data());
            h_lat_registered = false;
        }
        if (h_ycpu_registered && !h_ycpu.empty()) {
            (void)cudaHostUnregister(h_ycpu.data());
            h_ycpu_registered = false;
        }
        if (h_ycpu_m) { (void)cudaFreeHost(h_ycpu_m); h_ycpu_m = nullptr; d_ycpu_m = nullptr; }
        if (h_cpidx_m) { (void)cudaFreeHost(h_cpidx_m); h_cpidx_m = nullptr; d_cpidx_m = nullptr; }
        if (h_emb_raw) { (void)cudaFreeHost(h_emb_raw); h_emb_raw = nullptr; }
        tier.free_pin();
        if (tier.h_stage) { (void)cudaFreeHost(tier.h_stage); tier.h_stage = nullptr; }
    }
    ncx::Pack pack;
    ncx::Pack* P = &pack;  // pack the up_* loaders read from (swapped to the DMTP5 pack while it loads)
    int max_ctx = 8192, Tmax = 512;
    // Admission reads a sequence in prefill_slot. During a decode tick each row
    // belongs to a different sequence, even if its neighbours have just finished.
    int batch_slots = 1, prefill_slot = 0;
    std::function<bool(int)> reclaim_idle;  // installed only during continuous serving
    bool batch_decode = false;
    int row_slot[NCX_MAX_SLOTS]{}, row_pos[NCX_MAX_SLOTS]{};
    ncx::KvArena extra_kv[NCX_MAX_SLOTS - 1];
    ncx::KvArena& slot_kv(int slot) { return slot ? extra_kv[slot - 1] : kv_arena; }
    bool tmax_explicit = false;
    size_t idx_topk_scratch_words = 0;
    ncx::KvArena kv_arena;      // elastic KV (--kv-grow; auto on <=24.5 GiB or ctx > 131072 or NCX_ELASTIC_KV=1): mapped as the context grows, unmapped by reset()
    ncx::PoolArena pool_arena;  // VMM backing for tier.d_pool when kv_elastic is on: unmaps tail hot slots to feed long-ctx KV growth
    bool kv_elastic = false;
    bool kv_grow_checked = false;
    bool pool_elastic = false;
    bool force_pool_for_elastic_kv = false;  // FULL + elastic KV would overflow budget at full max_ctx -> use shrinkable VMM POOL
    size_t kv_headroom = 128ull << 20;  // VRAM ensure_kv_for() keeps free when the KV grows (Windows: the load-time reserve, see setup_experts)
    int kv_resident_arg = -1;   // --kv-resident <cells>: -1=auto, 0=off, >0=VRAM resident cells
    int kv_grow_arg = -1;       // --kv-grow / --no-kv-grow: -1=auto, 0=off, 1=force on
    bool kv_stream_on = false;  // true when --kv-resident streamed host-pinned DSA KV is active
    bool kv_ssd_spill_on = false; // E12: true when cold KV rows [kv_ram_cells, max_ctx) spill to SSD with selective DSA top-K reads
    int kv_resident_cells = 0;  // compact VRAM resident cell count when kv_stream_on is true
    int kv_ram_cells = 0;       // pinned Host RAM cell count when kv_stream_on is true (== max_ctx unless kv_ssd_spill_on)
    bool kv_host_dma = false;   // bulk stream-ordered prompt DMA unstage (CUDA default ON, HIP opt-in via NCX_KV_HOST_DMA=1)
    size_t kv_stream_host_bytes = 0;
    ncx::KvStreamStage kv_stage;
    ncx::KvSsdStage kv_ssd_stage;
    NcKvType kv_type = parse_kv_type();
    bool kv_pinned = (std::getenv("NCX_KV_TYPE") != nullptr && std::getenv("NCX_KV_TYPE")[0] != '\0');
    const char* kv_source = (std::getenv("NCX_KV_TYPE") != nullptr && std::getenv("NCX_KV_TYPE")[0] != '\0') ? "from NCX_KV_TYPE" : "default";
    size_t kv_logged = 0;
    cudaStream_t st = nullptr;
    cudaStream_t st2 = nullptr;  // nc-fastmtp: second stream of a decode window (ShortcutMoE overlap)
    cudaStream_t st3 = nullptr;  // sp-mega: third stream of a decode window: the latent down projection runs beside the router gate + top-k
    cudaEvent_t ev_da = nullptr, ev_db = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    cublasHandle_t cb = nullptr;
#if !defined(STRATA_USE_HIP)
    cublasLtHandle_t prefill_lt = nullptr;
#endif
    std::vector<Layer> L;
    QLin lm_head;
#if !defined(STRATA_USE_HIP)
    strata::cuda::HeadLoRA head_loras;
    strata::cuda::HeadLoRA::Selection head_choice;
    std::vector<std::string> head_lora_paths;
#endif
    QLin lm_head_lo;  // zero-copy view of rows [0, VOCAB/2) for #12512 NCX_PEER_HEAD_SPLIT
    int peer_head_check_rem = 0;
    bf16 *final_norm = nullptr, *ones768 = nullptr;
    std::vector<uint8_t> emb_host;
    const ncx::Tensor* embed_t = nullptr;  // embedding rows are decoded on demand (host gather -> GPU decode)
    uint8_t *h_emb_raw = nullptr, *d_emb_raw = nullptr;
    size_t emb_row_bytes = 0;
    float* readout = nullptr;
    uint8_t* d_e8p = nullptr;
    uint8_t* d_sec4 = nullptr;
    uint8_t* d_r4_extra = nullptr;  // evictable surplus-VRAM R4 cache for subset of experts in tier.full
    size_t r4_extra_bytes = 0;
    bool r4_extra_active = false;
    std::vector<ncx::ExpDesc> h_tab_raw;
    ncx::ExpDesc* d_exp = nullptr;  // [n_moe * 512]
    bool sm120_ready = false;       // Blackwell sm_120a Wave-2 TU initialized
    bool sm120_iq_on = false;       // Blackwell sm_120a Wave-2 IQ routed experts (NCX_SM120_IQ=0|1)
    bool sm120_zs_on = false;       // P24 / Task 19 surplus-VRAM column-ordered lossless W2 zero-skip (NCX_W2_COLSKIP=0|1)
    bool sm120_overlap_on = false;  // Task 15 (P16): OverlappedMoe async PCIe H2D overlap for Blackwell POOL+pinned-RAM
    bool sm120_overlap_dirty = false;
    bool sm120_kv_planar = false;   // Task 18/18c: Blackwell planar Q8_0 + opt-in FP8 sparse-idx DSA attention
    bool sm120_idx_on = false;      // Task 18: Blackwell exact FP16 top-k indexer (indexer_sm120.cuh)
    bool sm120_iq_single_on = false;// Task 13e: Blackwell single-matrix IQ trunk GEMV/GEMM (iq_single_sm120.cuh)
    bool sm120_prefill_on = false;  // Task 14b: Blackwell INT8 tensor-core quantized prefill GEMM (prefill_sm120.cuh)
    bool sm120_v3_ready = false;    // Wave-3 isolated sm_120a decode TU (strictly desktop sm_120a; excludes GB10 & prompt_nemochonk)
    bool sm120_v3_routed_on = false;// Wave-3 xl_sm120.cuh routed experts (ActQ16, IQ1_S..IQ4_XS, 0 extra VRAM)
    bool sm120_v3_trunk_on = false; // Wave-3 iqd/iqm_sm120.cuh single-matrix IQ trunk + LM head (ActQ16)
    uint64_t sm120_planar_kv_store_hits = 0;
    uint64_t sm120_planar_kv_attn_hits = 0;
    std::vector<uint8_t> sm120_layer_ok;
    std::vector<uint8_t> sm120_v3_layer_ok;
    std::vector<uint8_t> sm120_zs_layer;
    const uint8_t** d_sm120_w1_ptrs = nullptr;
    const uint8_t** d_sm120_w2_ptrs = nullptr;
    std::vector<uint8_t*> d_sm120_zs_layers;
    bool ensure_kv_host_for(int tokens, bool fatal = true) {
        if (!kv_stream_on) return true;
        const int need = std::min(max_ctx, tokens);
        bool need_grow = false;
        for (const auto& l : L) {
            if (l.mixer == 2 && l.dsa.kv_stream.lazy_host &&
                (need > l.dsa.kv_stream.pinned_cells || l.dsa.kv_stream.flush_pending_)) {
                need_grow = true;
                break;
            }
        }
        if (!need_grow) return true;
        // Drain all GPU streams before calling mprotect() + cudaHostRegister() on the active KV VA range:
        // registering new chunks while in-flight GPU kernels/DMA touch earlier chunks of the same VMA can
        // deadlock inside the driver MMU/VA lock (futex_wait_queue_me at 0% GPU on Linux NVIDIA drivers).
        if (st) CK(cudaStreamSynchronize(st));
        if (st2) CK(cudaStreamSynchronize(st2));
        if (st3) CK(cudaStreamSynchronize(st3));
        if (stc) CK(cudaStreamSynchronize(stc));
        bool grew = false;
        bool need_flush = false;
        size_t total_pinned = 0;
        for (auto& l : L) {
            if (l.mixer != 2 || !l.dsa.kv_stream.lazy_host) continue;
            const int before = l.dsa.kv_stream.pinned_cells;
            if (need > before || l.dsa.kv_stream.flush_pending_) {
                if (!l.dsa.kv_stream.ensure_host_pinned(need, /*verify_uva=*/false, &need_flush)) {
                    std::fprintf(stderr, "[kv] lazy host KV pin failed at %d tokens\n", need);
                    if (fatal) std::exit(5);
                    return false;
                }
                if (l.dsa.kv_stream.pinned_cells > before) grew = true;
            }
            total_pinned += l.dsa.kv_stream.pinned_host_bytes();
        }
        if (need_flush) {
            if (!ncx::kv_hip_flush_tlb()) {
                std::fprintf(stderr, "[kv] lazy host KV GPU TLB flush failed at %d tokens\n", need);
                if (fatal) std::exit(5);
                return false;
            }
            for (auto& l : L) {
                if (l.mixer == 2 && l.dsa.kv_stream.lazy_host) l.dsa.kv_stream.mark_flushed();
            }
        }
        if (grew) {
            kv_stream_host_bytes = total_pinned;
            std::fprintf(stderr, "[kv] lazy host KV grew to %d cells (pinned host RAM %.2f GiB)\n",
                         need, total_pinned / 1073741824.0);
        }
        return true;
    }
    void refresh_sm120_overlap_tables() {
        if (!sm120_overlap_on) return;
        const size_t total_experts = pack.experts.size();
        std::vector<const uint8_t*> res_ptrs(total_experts, nullptr);
        std::vector<const uint8_t*> host_ptrs(total_experts, nullptr);
        for (size_t g = 0; g < total_experts; ++g) {
            const int r = tier.res[g];
            if (r >= 0 && r < tier.nhot_active) res_ptrs[g] = tier.d_pool + tier.slot_off[(size_t)r];
            if (const uint8_t* hp = tier.pin_host_ptr((int)g)) host_ptrs[g] = hp;
        }
        (void)ncx::sm120::overlap_update_tables(res_ptrs.data(), host_ptrs.data(), st);
        sm120_overlap_dirty = false;
    }
#if defined(STRATA_USE_HIP)
    bool hip_colw2_on = false;      // P24 surplus-VRAM column-ordered lossless W2 zero-skip (NCX_W2_COLSKIP=0|1)
    std::vector<uint8_t> hip_colw2_layer_on;
    std::vector<uint8_t*> d_hip_colw2_layers;  // split per-layer hipMalloc (~804-828 MiB each, never >1 GiB)
    const uint8_t** d_hip_colw2_ptrs = nullptr;
    size_t hip_colw2_bytes = 0;
    const uint8_t* const* hip_colw2_layer_ptrs(int ms) const {
        if (!hip_colw2_on || !d_hip_colw2_ptrs || ms < 0 ||
            (size_t)ms >= hip_colw2_layer_on.size() || !hip_colw2_layer_on[(size_t)ms])
            return nullptr;
        return d_hip_colw2_ptrs + (size_t)ms * NEXP;
    }
    void evict_hip_colw2() {
        if (!hip_colw2_on) return;
        CK(cudaStreamSynchronize(st));
        if (st2) CK(cudaStreamSynchronize(st2));
        for (uint8_t*& p : d_hip_colw2_layers) { if (p) { (void)cudaFree(p); p = nullptr; } }
        d_hip_colw2_layers.clear();
        if (d_hip_colw2_ptrs) { (void)cudaFree(d_hip_colw2_ptrs); d_hip_colw2_ptrs = nullptr; }
        std::fill(hip_colw2_layer_on.begin(), hip_colw2_layer_on.end(), 0);
        bytes_experts = (bytes_experts >= hip_colw2_bytes) ? (bytes_experts - hip_colw2_bytes) : 0;
        const double freed_gib = hip_colw2_bytes / 1073741824.0;
        hip_colw2_bytes = 0;
        hip_colw2_on = false;
        std::fprintf(stderr, "[kv] evicted HIP P24 col-W2 cache (freed %.2f GiB VRAM; fell back to row-major W2)\n", freed_gib);
    }
#endif
    void evict_r4_extra() {
        if (!r4_extra_active || !d_r4_extra) return;
        CK(cudaStreamSynchronize(st));
        if (st2) CK(cudaStreamSynchronize(st2));
        if (d_exp && !h_tab_raw.empty()) {
            CK(cudaMemcpy(d_exp, h_tab_raw.data(), h_tab_raw.size() * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
        }
        CK(cudaFree(d_r4_extra));
        d_r4_extra = nullptr;
        bytes_experts -= r4_extra_bytes;
        const double freed_gib = r4_extra_bytes / 1073741824.0;
        r4_extra_bytes = 0;
        r4_extra_active = false;
        std::fprintf(stderr, "[kv] evicted R4 expert cache (freed %.2f GiB VRAM for KV growth; fell back to raw IQ*)\n", freed_gib);
    }
    Tier tier;
    // NCX_KCOPY=1 (#10872): during decode a kernel on the compute stream reads missed experts from pinned RAM instead of the copy engine.
    bool kcopy_opt = [] { const char* v = std::getenv("NCX_KCOPY"); return v && std::atoi(v) != 0; }();
    bool kcopy = false;
    const uint8_t* d_stage_base = nullptr;
    void expert_h2d(int slot, const uint8_t* src, uint32_t bytes, cudaStream_t cs, const uint8_t* d_src = nullptr);
    bool pp_readahead = [] { const char* v = std::getenv("NCX_PP_READAHEAD"); return v ? (std::atoi(v) != 0) : true; }();
    std::unique_ptr<PPReadPool> pp_read_pool;  // destroyed before tier and pack
    enum TierHome { HOME_VRAM = 0, HOME_PINNED = 1, HOME_PAGEABLE = 2, HOME_PACK = 3, HOME_COUNT = 4 };
    // The one source-of-truth for a nonresident expert. PAGEABLE remains ordinary host memory: only CPU code may dereference it directly.
    TierHome source_home(int g) const {
        if (tier.is_pinned(g)) return HOME_PINNED;
        if (!tier.pageable_off.empty() && tier.pageable_off[(size_t)g] >= 0) return HOME_PAGEABLE;
        return HOME_PACK;
    }
    double vram_cap_gib = 0;        // 0 = whole GPU
    double ram_gib = -1;            // pinned host budget for cold experts, <0 = auto
    float* d_xh = nullptr;          // [8, 12288] activation scratch for the int8 GEMV
    bf16* d_wscratch = nullptr;     // dequant scratch for M > 8
    size_t wscratch_elems = 0;
    float* d_lm_tmp = nullptr;      // HIP: [Tmax, 32768] logits tile of the sliced head GEMM
    bf16* d_lm_scratch = nullptr;   // lm_head dequant scratch (only when more than 8 logit rows are asked)
    ncx::ExpDesc* d_tab = nullptr;  // [512] per-group table in POOL mode
    ncx::ExpDesc* h_tab_ring = nullptr;  // sp-moe: pinned staging rings of the decode-step table / pair list (see pool_group)
    int* h_pairs_ring = nullptr;
    int ring_i = 0;
    // sp-moe: per MoE layer table of the experts resident in the pool (base == nullptr: not resident). The decode kernels skip the pairs of absent experts, so the resident
    // experts of a layer are launched right after the router, BEFORE the host has the ids: the host round trip (D2H ids, classify, table / pair copies) is only on the path of the misses.
    ncx::ExpDesc* d_tab_all = nullptr;
    bool spec_on = std::getenv("NCX_SPEC_TAIL") != nullptr && std::atoi(std::getenv("NCX_SPEC_TAIL")) != 0;  // P16: auto-engaged on near-resident pools (>=85%) unless NCX_SPEC_TAIL=0
    bool spec_env_set = std::getenv("NCX_SPEC_TAIL") != nullptr;
    // sp-moe: NCX_TL=1 timeline of the mixer / routed chains of a decode layer (GPU events: fork, mixer end on the 2nd stream, routed end, layer end)
    bool tl_on = std::getenv("NCX_TL") != nullptr;
    std::vector<cudaEvent_t> tl_ev;
    std::vector<char> tl_rec;
    double tl_acc[4] = {0, 0, 0, 0};
    long tl_n = 0;
    std::vector<ncx::ExpDesc> h_tab_all;
    std::vector<char> tab_dirty;
#if defined(STRATA_USE_HIP)
    // sp-hip 12-19: on the R9700 (Compact, bench 4096 + 128) the early launch costs decode 76.0 -> 27.5 tok/s (gen with short prompts 74 -> 72.7): off by default on HIP, NCX_EARLY=1 turns it on
    bool early_on = std::getenv("NCX_EARLY") != nullptr && std::atoi(std::getenv("NCX_EARLY")) != 0;
#else
    bool early_on = std::getenv("NCX_EARLY") == nullptr || std::atoi(std::getenv("NCX_EARLY")) != 0;
#endif
    bool miss_stc = std::getenv("NCX_MISS_STC") == nullptr || std::atoi(std::getenv("NCX_MISS_STC")) != 0;  // sp-moe: miss copies of the early path go to the copy stream
    void tab_build_layer(int slot) {
        for (int e = 0; e < NEXP; ++e) {
            const size_t g = (size_t)slot * NEXP + e;
            ncx::ExpDesc d = h_tab_meta[g];
            const int r = tier.res[g];
            d.base = (r >= 0 && r < tier.nhot_active) ? tier.d_pool + tier.slot_off[(size_t)r] : nullptr;
            h_tab_all[g] = d;
        }
    }
    void tab_flush(int slot) {
        if (!d_tab_all || !tab_dirty[(size_t)slot]) return;
        tab_build_layer(slot);
        CK(cudaMemcpyAsync(d_tab_all + (size_t)slot * NEXP, h_tab_all.data() + (size_t)slot * NEXP, (size_t)NEXP * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice, st));
        tab_dirty[(size_t)slot] = 0;
    }
    int* d_pairs = nullptr;         // pair list scratch
    // ---- sp-pp-pool: prefill with a borrowed big chunk ----
    // A pool-mode card keeps its row scratch (activations, expert intermediates) sized for the decode-time chunk (Tmax). A prompt prefill runs in chunks of pp_max rows instead: the row scratch
    // for that chunk is carved from the tail of the hot expert slots (the coldest ones, evicted for the duration of the prefill), so every expert streamed over PCIe serves pp_max rows,
    // not Tmax. The first decode step (or pp_end) puts the evicted experts back into the very same slots, so decode sees the same pool.
#if defined(STRATA_USE_HIP)
    // measured on NVIDIA pool cards only (sp-pp-pool): the HIP builds keep the old prefill unless NCX_PP_CHUNK / NCX_PP_DEFER=1 ask for it
    int pp_max = []() { const char* v = std::getenv("NCX_PP_CHUNK"); return v ? std::atoi(v) : 0; }();
#else
    int pp_max = []() { const char* v = std::getenv("NCX_PP_CHUNK"); return v ? std::atoi(v) : 8192; }();  // 0 / <= Tmax: off
#endif
    bool pp_on = false;
#if defined(STRATA_USE_HIP)
    bool pp_defer = []() { const char* v = std::getenv("NCX_PP_DEFER"); return v != nullptr && std::atoi(v) != 0; }();
#else
    bool pp_defer = []() { const char* v = std::getenv("NCX_PP_DEFER"); return v == nullptr || std::atoi(v) != 0; }();
#endif  // prefill chunks of pool-mode cards: ids to the host before the mixer, copies start behind it
    int pp_T = 0, Tcap = 0;
    std::vector<void*> pp_saved;
    struct PPEvict { int slot; int g; uint64_t last; };
    std::vector<PPEvict> pp_ev;
    uint8_t* pp_arena = nullptr;
    double pp_t_begin = 0, pp_t_end = 0;
    size_t pp_arena_bytes = 0;
    int pp_evicted = 0, pp_old_nslots = 0, pp_old_nscratch = 0;
    size_t pp_fb0 = 0;
    long pp_miss0 = 0;
    // Layer-major multi-chunk pool prefill + zero-host-sync static ExpDesc staging plan (built once in pp_begin)
    struct PPStgGroup {
        int moe_slot = 0;
        int half = 0;
        std::vector<int> gs;
        std::vector<int> slots;
    };
    bool pp_lm_on = false;
    bool pp_super_had_prev = false;
    int pp_super_T = 0;              // super-batch token capacity (>= pp_T; S = ceil(pp_super_T / pp_T) chunks)
