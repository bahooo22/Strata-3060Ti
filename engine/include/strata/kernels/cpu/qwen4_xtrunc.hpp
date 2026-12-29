// qwen4xtrunc: qwen4_xtrunc.hpp - QWEN4-XTRUNC: the FFN-rank truncation of a weak CPU-pool expert (opt-in).
//
// WHY (nemotron W8; HOBBIT arXiv 2411.01433, FineMoE): a missing expert the CPU pool computes can run its
// feed-forward block at a reduced FFN rank instead of the full width - the weak experts, a small share of the
// layer's routed mass, go first.  W8 gated by the router weight; the Qwen4 verify path does not hand the router
// weights to the host, so the gate here is the expert's usage share of its layer (the `usage` counter the
// dispatch already keeps): usage_e < W * (layer total / n_expert).
//
// Opt-in: STRATA_QWEN4_XTRUNC=1, STRATA_QWEN4_XTRUNC_W (share of the layer's mean usage, default 1.0),
// STRATA_QWEN4_XTRUNC_TRUNC (percent of n_ff kept, default 50, rounded down to the 32-wide IQ4_NL block),
// STRATA_QWEN4_XTRUNC_RESCALE 0 (none) / 1 (n_ff / rank) / 2 (as 1: the router mass is not on the host here).
#pragma once

#include <cstdint>
#include <cstdlib>

namespace strata::kernels::cpu {
namespace qwen4xtrunc {

struct Cfg {
    int on;
    double w;
    int trunc;
    int rescale;
};

inline Cfg cfg() {
    static const Cfg c = [] {
        Cfg r{0, 1.0, 50, 0};
        const char* v = ::getenv("STRATA_QWEN4_XTRUNC");
        r.on = (v != nullptr && v[0] != '\0' && v[0] != '0') ? 1 : 0;
        if (const char* x = ::getenv("STRATA_QWEN4_XTRUNC_W")) { const double d = ::atof(x); if (d > 0.0) r.w = d; }
        if (const char* x = ::getenv("STRATA_QWEN4_XTRUNC_TRUNC")) { const int p = ::atoi(x); if (p > 0 && p < 100) r.trunc = p; }
        if (const char* x = ::getenv("STRATA_QWEN4_XTRUNC_RESCALE")) { const int q = ::atoi(x); if (q >= 0 && q <= 2) r.rescale = q; }
        return r;
    }();
    return c;
}

/// The truncated FFN rank (0: no truncation - a rank under one 32-wide block or not above n_ff).
inline int rank_of(int64_t n_ff) {
    const Cfg c = cfg();
    if (!c.on || n_ff <= 0) return 0;
    const int r = ((int) ((n_ff * c.trunc) / 100)) & ~31;
    return (r >= 32 && r < (int) n_ff) ? r : 0;
}

/// Whether an expert is weak: its usage share is under W of its layer's mean share (the layer total > 0).
inline bool weak(double usage_e, double usage_layer_total, int n_expert) {
    const Cfg c = cfg();
    if (!c.on || usage_layer_total <= 0.0 || n_expert <= 0) return false;
    return usage_e < c.w * (usage_layer_total / (double) n_expert);
}

/// The factor a truncated expert's down output is multiplied by (1.0 unless STRATA_QWEN4_XTRUNC_RESCALE says so).
inline float rescale_factor(int rank, int n_ff, int rescale) {
    if (rank <= 0 || rescale == 0) return 1.0f;
    return (float) n_ff / (float) rank;   // 1: rank ratio; 2: as 1 (the router mass is not on the host on this path)
}

}  // namespace qwen4xtrunc
}  // namespace strata::kernels::cpu
