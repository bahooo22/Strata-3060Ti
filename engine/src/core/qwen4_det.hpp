// qwen4det: qwen4_det.hpp - QWEN4-DET: the per-request expert-cache reset (QWEN4-DET-2026-12-29).
//
// WHY: the hit/miss split picks the arithmetic (a resident expert: the GPU grouped kernels; a miss: the CPU
// pool), and the expert cache admits on first sight with no eviction, so a request that starts after earlier
// requests inherits a half-filled residency and computes different bits on long generations (the base q4
// nondeterminism found in the 29.12 QWEN4-DYNK audit: off x3 DIFFER).  A fresh request now starts from the same
// cache state as the first one: the cache's admission table, the host residency copy and its device mirror go
// back to the empty start.  The first request (an empty cache after the start) is unchanged; slot bytes are
// never touched.
//
// Wired at the serve request start (generate.cpp, resume == 0, next to session_zero): the cache, its host
// residency table and the device residency tables of every stage.
#pragma once

#include <algorithm>
#include <vector>

#include "strata/core/expert_cache.hpp"

namespace strata::core {

/// The host-side half of the reset: an open cache's admission table back to the empty start, the host residency
/// copy filled with kNotResident.  Returns true when the cache was open and the caller must refresh the device
/// table (res_put).  A cache that was never opened (no --expert-cache slots) changes nothing.
inline bool qwen4_det_reset(ExpertCache& cache, std::vector<int32_t>& host_res) {
    if (!cache.valid()) return false;
    cache.reset_admission();
    std::fill(host_res.begin(), host_res.end(), kNotResident);
    return true;
}

}  // namespace strata::core
