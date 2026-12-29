// qwen4vbudget: verify_kernels_qwen4_vbudget - QWEN4-VBUDGET: the verify-window expert budget (opt-in).
//
// WHY (MoE-Spec, arXiv 2602.16052): verifying a window activates the experts of every token in it.  Here the
// window's routed mass is aggregated per expert, the top-B experts by that aggregate are kept, and the records
// of every other expert stay out of the plan (the grouped MoE kernels neither load nor compute them).  Unlike
// the per-token mass rule (qwen4dynk) this is one budget for the whole window: the experts the window routes
// the most survive, the long tail goes.
//
// Opt-in: STRATA_QWEN4_VBUDGET=1, STRATA_QWEN4_VBUDGET_B (1..256, default 6).  Unset, the plan is unchanged.
#pragma once

namespace qwen4vbudget {

struct Cfg {
    int on;
    int budget;
};

/// The environment is read once on the host side (the wrapper passes budget = 0 when off).
inline Cfg cfg() {
    static const Cfg c = [] {
        Cfg r{0, 6};
        const char* v = ::getenv("STRATA_QWEN4_VBUDGET");
        r.on = (v != nullptr && v[0] != '\0' && v[0] != '0') ? 1 : 0;
        if (const char* b = ::getenv("STRATA_QWEN4_VBUDGET_B")) {
            const int x = ::atoi(b);
            if (x >= 1 && x <= 256) r.budget = x;
        }
        return r;
    }();
    return c;
}

/// Whether expert `e` is among the window's top-`budget` by the aggregate mass (ties: the smaller expert id
/// first).  All threads read the same shared table: the result is deterministic.
__device__ __forceinline__ bool window_top_b(const float* agg, int e, int budget) {
    if (budget <= 0) return true;
    const float my = agg[e];
    int higher = 0;
    for (int x = 0; x < 256; ++x) {
        const float a = agg[x];
        if (a > my || (a == my && x < e)) ++higher;
    }
    return higher < budget;
}

}  // namespace qwen4vbudget
