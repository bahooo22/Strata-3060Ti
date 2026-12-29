// qwen4dynk: verify_kernels_qwen4_dynk - QWEN4-DYNK-DEV: the device-side dynamic top-k of the target (opt-in).
//
// WHY: the host-side tail skip (QWEN4-DYNK, ARCHIVED) could not shrink the GPU work - the fused PLAN kernels
// build the plan from all K=8 experts of every token.  The router weights are already on the device (the fused
// router has just written them), so k_eff is decided in the warp that owns the token: k_eff = keep when the
// first `keep` weights carry >= theta of the top-used mass, else 8 (used).  The records of the tail ranks
// >= k_eff stay out of the plan (counts/start/dst/tok), so the grouped MoE kernels do not load or compute them.
//
// Opt-in: STRATA_QWEN4_DYN_K=1, STRATA_QWEN4_DYN_K_KEEP (1..7, default 4), STRATA_QWEN4_DYN_K_THETA (0..1,
// default 0.75).  Unset, the kernels run their unchanged path (bit-exact reference t7 = 14261b4431c497bf).
#pragma once

namespace qwen4dynk {

struct Cfg {
    int on;
    int keep;
    float theta;
};

/// The environment is read once (host side: the wrapper passes keep/theta to the kernel; keep = 0 is off).
inline Cfg cfg() {
    static const Cfg c = [] {
        Cfg r{0, 4, 0.75f};
        const char* v = ::getenv("STRATA_QWEN4_DYN_K");
        r.on = (v != nullptr && v[0] != '\0' && v[0] != '0') ? 1 : 0;
        if (const char* k = ::getenv("STRATA_QWEN4_DYN_K_KEEP")) {
            const int x = ::atoi(k);
            if (x >= 1 && x <= 7) r.keep = x;
        }
        if (const char* th = ::getenv("STRATA_QWEN4_DYN_K_THETA")) {
            const float x = (float) ::atof(th);
            if (x >= 0.0f && x <= 1.0f) r.theta = x;
        }
        return r;
    }();
    return c;
}

/// The k_eff of one token from the top-k weights the fused router has just written (rank order: weights[lane]
/// for lane 0..7 of the warp that owns the token).  keep when the first `keep` weights carry >= theta of the
/// top-used mass, else 8.  All 32 lanes take the same branches (the shuffles run over the whole warp).
__device__ __forceinline__ int warp_k_eff(const float* weights, int lane, int keep, float theta) {
    __syncwarp();
    const float wl = (lane < 8) ? weights[lane] : 0.0f;
    float total = wl;
    float head = (lane < keep) ? wl : 0.0f;
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        total += __shfl_xor_sync(0xffffffffu, total, m, 32);
        head += __shfl_xor_sync(0xffffffffu, head, m, 32);
    }
    return (total > 0.0f && head >= theta * total) ? keep : 8;
}

}  // namespace qwen4dynk
