// pack: nemochonk_ep_planner.cuh - part 01 of the nemochonk_ep_multigpu split. EP planner: pinned buffers, expert items, skew, MoE dims
// =============================================================================
// engine/src/nemochonk/nemochonk_ep_multigpu.cu
//
// Tier 3 Multi-GPU Disjoint Expert Parallelism (`EP-1` / `EP-2` / `EP-4`)
// in `768`-Dim Latent Space for `NemoChonk-Nano-95B-A7B`:
//   - `EpDisjointPlanner`: Capacity-bounded min-load greedy + 1-opt/2-opt
//     swap balancer minimizing both STRP heat skew and byte skew across
//     disjoint GPU ranks (`world_size in {1, 2, 4}`).
//   - `LatentEpTransport`: 768-dim BF16/FP32 scatter + compact routing bitmap
//     skip + concurrent multi-rank dispatch + strict deterministic rank-order
//     reduce (`rank 0 + rank 1 + ... + rank (W - 1)`) across `SimInProcess`,
//     `HostPinnedRing`, and `NvlinkOrPcieP2P`.
//   - `EpShortcutMoEExecutor`: Disjoint ShortcutMoE execution across all 28
//     MoE sublayers, M = 1..64, all 6 codecs (`MXFP4`, `S2_E8P`, `S3_K`,
//     `S4_K`, `S6_K`, `S8_K`), sharded `SharedExpert` (`shared_hidden_dim / W`),
//     and exact byte-traffic telemetry.
//
// Clean C++20 implementation compiling identically under `g++ -x c++ -std=c++20`,
// `nvcc`, and `hipcc`.
// =============================================================================

#include "strata/nemochonk/nemochonk_ep_multigpu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#if !defined(NEMOCHONK_SIM_GPU) && (defined(__CUDACC__) || defined(__HIPCC__))
#define STRATA_NC_EP_GPU 1
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
#else
#define STRATA_NC_EP_GPU 0
#endif

namespace strata::nemochonk {

namespace {

// -----------------------------------------------------------------------------
// Page-Locked Ring Allocation Helpers (`HostPinnedRing`)
// -----------------------------------------------------------------------------
void* alloc_ep_pinned_buffer(
    size_t bytes,
    size_t& out_alloc_sz,
    bool&   out_locked,
    bool&   out_cuda_alloc
) noexcept {
    out_alloc_sz   = 0u;
    out_locked     = false;
    out_cuda_alloc = false;
    if (bytes == 0u) {
        return nullptr;
    }

#if STRATA_NC_EP_GPU
    void* pinned = nullptr;
#if defined(__HIPCC__)
    if (hipHostMalloc(&pinned, bytes, hipHostMallocDefault) == hipSuccess && pinned != nullptr) {
        out_alloc_sz   = bytes;
        out_locked     = true;
        out_cuda_alloc = true;
        return pinned;
    }
#else
    if (cudaHostAlloc(&pinned, bytes, cudaHostAllocPortable) == cudaSuccess && pinned != nullptr) {
        out_alloc_sz   = bytes;
        out_locked     = true;
        out_cuda_alloc = true;
        return pinned;
    }
#endif
#endif

    const size_t aligned = static_cast<size_t>(align_up_u64(bytes, 4096ull));
#if defined(_WIN32)
    void* ptr = ::VirtualAlloc(nullptr, aligned, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (ptr == nullptr) {
        return nullptr;
    }
    out_alloc_sz = aligned;
    out_locked   = (::VirtualLock(ptr, aligned) != FALSE);
    return ptr;
#else
    void* ptr = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        return nullptr;
    }
    out_alloc_sz = aligned;
    out_locked   = (::mlock(ptr, aligned) == 0);
    return ptr;
#endif
}

void free_ep_pinned_buffer(
    void*  ptr,
    size_t alloc_sz,
    bool   locked,
    bool   cuda_alloc
) noexcept {
    if (ptr == nullptr || alloc_sz == 0u) {
        return;
    }
#if STRATA_NC_EP_GPU
    if (cuda_alloc) {
#if defined(__HIPCC__)
        (void)hipHostFree(ptr);
#else
        (void)cudaFreeHost(ptr);
#endif
        return;
    }
#else
    (void)cuda_alloc;
#endif

#if defined(_WIN32)
    if (locked) {
        (void)::VirtualUnlock(ptr, alloc_sz);
    }
    (void)::VirtualFree(ptr, 0u, MEM_RELEASE);
#else
    if (locked) {
        (void)::munlock(ptr, alloc_sz);
    }
    (void)::munmap(ptr, alloc_sz);
#endif
}

// -----------------------------------------------------------------------------
// Planner Topology Inference & Skew Calculation Helpers
// -----------------------------------------------------------------------------
struct PlannerExpertItem {
    uint32_t moe_slot    = 0u;
    uint32_t expert_id   = 0u;
    uint64_t body_bytes  = 0ull;
    double   heat        = 0.0;
    bool     present     = false;
};

double compute_max_rel_skew_pct(const std::vector<double>& vals) noexcept {
    if (vals.size() <= 1u) {
        return 0.0;
    }
    double sum = 0.0;
    for (double v : vals) {
        sum += v;
    }
    const double mean = sum / static_cast<double>(vals.size());
    if (mean <= 1e-18) {
        return 0.0;
    }
    double max_dev = 0.0;
    for (double v : vals) {
        max_dev = std::max(max_dev, std::fabs(v - mean));
    }
    return 100.0 * (max_dev / mean);
}

double compute_max_rel_skew_pct_u64(const std::vector<uint64_t>& vals) noexcept {
    std::vector<double> dvals(vals.size(), 0.0);
    for (size_t i = 0; i < vals.size(); ++i) {
        dvals[i] = static_cast<double>(vals[i]);
    }
    return compute_max_rel_skew_pct(dvals);
}

bool infer_moe_dimensions(
    const std::vector<StrataExpertEntryV11>& experts,
    const std::vector<StrpProfileRecord>&    strp,
    const std::vector<MegatronBlockDesc>&    blocks,
    uint32_t                                 n_moe_layers_hint,
    uint32_t                                 n_experts_hint,
    uint32_t&                                out_n_moe_layers,
    uint32_t&                                out_n_experts,
    std::vector<uint32_t>&                   out_entry_moe_slots,
    std::string&                             err
) {
    if (experts.empty()) {
        err = "experts cannot be empty";
        return false;
    }

    uint32_t max_eid = 0u;
    for (const auto& e : experts) {
        max_eid = std::max(max_eid, static_cast<uint32_t>(e.expert_id));
    }
    for (const auto& s : strp) {
        max_eid = std::max(max_eid, static_cast<uint32_t>(s.expert_id));
    }

    uint32_t n_exp = (n_experts_hint > 0u) ? n_experts_hint : (max_eid + 1u);
    if (n_exp == 0u || max_eid >= n_exp) {
        err = "expert_id exceeds n_experts";
        return false;
    }

    uint32_t max_strp_layer = 0u;
    for (const auto& s : strp) {
        max_strp_layer = std::max(max_strp_layer, static_cast<uint32_t>(s.moe_slot) + 1u);
    }

    uint32_t n_layers = n_moe_layers_hint;
    if (n_layers == 0u) {
        if ((experts.size() % n_exp) == 0u) {
            n_layers = static_cast<uint32_t>(experts.size() / n_exp);
        } else {
            n_layers = std::max(max_strp_layer, 1u);
        }
    }
    if (max_strp_layer > n_layers && n_moe_layers_hint == 0u) {
        n_layers = max_strp_layer;
    }
    if (n_layers == 0u) {
        err = "n_moe_layers must be > 0";
        return false;
    }

    // Build Megatron physical lid -> ffn_slot table
    uint16_t max_lid = 0u;
    for (const auto& b : blocks) {
        max_lid = std::max(max_lid, b.lid);
    }
    std::vector<int32_t> lid_to_moe(static_cast<size_t>(max_lid) + 1u, -1);
    for (const auto& b : blocks) {
        if (b.ffn == FfnKind::ShortcutMoE && b.ffn_slot >= 0) {
            lid_to_moe[b.lid] = b.ffn_slot;
        }
    }

    const size_t total = static_cast<size_t>(n_layers) * n_exp;
    out_entry_moe_slots.assign(experts.size(), 0u);

    // Strategy A: aux0 is already moe_slot in [0 .. n_layers - 1] with unique (moe_slot, expert_id)
    auto try_aux0_as_moe_slot = [&]() -> bool {
        std::vector<uint8_t> seen(total, 0u);
        for (size_t i = 0; i < experts.size(); ++i) {
            const uint32_t ms = experts[i].aux0;
            const uint32_t eid = experts[i].expert_id;
            if (ms >= n_layers || eid >= n_exp) {
                return false;
            }
            const size_t g = static_cast<size_t>(ms) * n_exp + eid;
            if (seen[g] != 0u) {
                return false;
            }
            seen[g] = 1u;
            out_entry_moe_slots[i] = ms;
        }
        return true;
    };

    // Strategy B: aux0 is Megatron physical layer ID `lid` mapped via `blocks`
    auto try_aux0_as_lid = [&]() -> bool {
        std::vector<uint8_t> seen(total, 0u);
        for (size_t i = 0; i < experts.size(); ++i) {
            const uint32_t lid = experts[i].aux0;
            const uint32_t eid = experts[i].expert_id;
            if (lid >= lid_to_moe.size() || lid_to_moe[lid] < 0) {
                return false;
            }
            const uint32_t ms = static_cast<uint32_t>(lid_to_moe[lid]);
            if (ms >= n_layers || eid >= n_exp) {
                return false;
            }
            const size_t g = static_cast<size_t>(ms) * n_exp + eid;
            if (seen[g] != 0u) {
                return false;
            }
            seen[g] = 1u;
            out_entry_moe_slots[i] = ms;
        }
        return true;
    };

    // Strategy C: implicit row-major [moe_slot * n_experts + expert_id]
    auto try_implicit_flat = [&]() -> bool {
        if (experts.size() != total) {
            return false;
        }
        std::vector<uint8_t> seen(total, 0u);
        for (size_t i = 0; i < experts.size(); ++i) {
            const uint32_t ms = static_cast<uint32_t>(i / n_exp);
            const uint32_t eid = experts[i].expert_id;
            if (ms >= n_layers || eid >= n_exp) {
                return false;
            }
            const size_t g = static_cast<size_t>(ms) * n_exp + eid;
            if (seen[g] != 0u) {
                return false;
            }
            seen[g] = 1u;
            out_entry_moe_slots[i] = ms;
        }
        return true;
    };

    if (!try_aux0_as_moe_slot() && !try_aux0_as_lid() && !try_implicit_flat()) {
        err = "Unable to uniquely map experts to (moe_slot, expert_id) topology";
        return false;
    }

    out_n_moe_layers = n_layers;
    out_n_experts    = n_exp;
    return true;
}

// -----------------------------------------------------------------------------
// Fast Batched Quantized Matmul (Bit-Exact with `quantized_dot_row`)
