// lapred: layer-ahead prediction probe - how far the next MoE layer's route is readable from this layer's xn
#pragma once

// W9.1 of the plan: before any speculative CPU lane is built, measure whether `gate_{i+1} . xn_i` puts the experts
// the next MoE layer really routes to inside its top-used.  The probe reuses the two existing kernels (k_gate_f32
// over the next layer's gate weights, k_moe_topk over the logits) and folds one read-back of `used` ints into the
// sync the layer already pays for, so the decode path with the flag off is untouched bit for bit.  The read-back
// lands in a pinned buffer: a pageable D2H would block the caller and inflate the very step being measured.
// The layer it belongs to compares the ids with the route that was really chosen and splits the hits by the lane
// they took:
//   lane - the expert was a CPU-lane miss (a speculative lane would have taken this wait off the critical path)
//   slot - the expert needed a PCIe copy into a VRAM slot (with the lane at frac 100% this stays empty)
// Printed once per decode step as "lapred per step: pred hit x/y (z%) lane covered a/b slot covered c/d".
// STRATA_NEMO_LAPRED_PROF=1 turns the probe on; it is diagnostics only and never changes the output bits.

#include <cstdlib>
#include <cstdio>
#include <vector>

namespace strata::nemotron {
namespace {

constexpr int kLapMax = 16;   // the n_expert_used ceiling the probe buffers hold

struct Lapred {
    bool alloc = false;
    bool dead = false;        // the probe buffers could not be allocated: the probe stays off
    float* d_log = nullptr;   // n_exp predicted logits
    float* d_w = nullptr;     // kLapMax predicted weights (k_moe_topk needs a target, the probe ignores them)
    int* d_idx = nullptr;     // kLapMax predicted ids
    int* nxt = nullptr;       // pinned: the ids read back for the layer that comes next
    int nxt_for = -1, nxt_n = 0;
    int cur[kLapMax] = {};    // the prediction this layer was given by the previous one
    int cur_for = -1, cur_n = 0;
    int prev[kLapMax] = {};   // the route the previous MoE layer really took (the "copy the neighbour" baseline)
    int prev_n = 0;
    std::vector<int> moe;     // the MoE layers in the order the decode loop visits them
    long hit = 0, slots = 0, lane_cov = 0, lane_all = 0, slot_cov = 0, slot_all = 0, since = 0;
    long prev_hit = 0, prev_cov = 0;   // hits of the neighbour's real route, over the same slots and lane misses
};

inline Lapred& lap() {
    static Lapred* p = new Lapred();   // never destroyed: the device buffers live with the process
    return *p;
}

// STRATA_NEMO_LAPRED_PROF=1: predict layer i+1's route from layer i's activation and count the hits
inline bool lap_on() {
    static const bool v = [] {
        const char* s = std::getenv("STRATA_NEMO_LAPRED_PROF");
        return s != nullptr && std::atoi(s) != 0;
    }();
    return v;
}

/// The next MoE layer the decode loop visits after il (-1 at the end of the trunk: the last layer of a step has
/// no layer-ahead pair) and, on the first call, the list of MoE layers the decode loop walks.
inline int lap_next(const std::vector<LayerWeights>& lws, int64_t n_layers, int il) {
    Lapred& s = lap();
    if (s.moe.empty())
        for (int64_t i = 0; i < n_layers; ++i) if (lws[(size_t)i].is_moe) s.moe.push_back((int)i);
    for (int x : s.moe) if (x > il) return x;
    return -1;
}

/// The gate of the next layer applied to the activation this layer's router reads; the ids land in the pinned
/// buffer for lap_note to hand to that layer.  No new kernel, no extra sync: the read-back rides this layer's one.
inline void lap_predict(int next_il, const float* gate, const float* gbias, const float* xn, int64_t e,
                        int64_t n_exp, int64_t used, float wscale, int wnorm, cudaStream_t stream) {
    Lapred& s = lap();
    if (used > kLapMax || s.dead) return;
    if (!s.alloc) {
        s.alloc = true;
        cudaMalloc(&s.d_log, (size_t)n_exp * sizeof(float));
        cudaMalloc(&s.d_w, (size_t)kLapMax * sizeof(float));
        cudaMalloc(&s.d_idx, (size_t)kLapMax * sizeof(int));
        cudaHostAlloc((void**) &s.nxt, (size_t)kLapMax * sizeof(int), cudaHostAllocDefault);
        if (!s.d_log || !s.d_w || !s.d_idx || !s.nxt) {
            s.dead = true;
            std::fprintf(stderr, "lapred: off - the probe buffers did not allocate\n");
            return;
        }
    }
    k_gate_f32<<<(unsigned)n_exp, 256, 0, stream>>>(gate, xn, s.d_log, (int)e, (int)n_exp);
    k_moe_topk<<<1, 256, 0, stream>>>(s.d_log, gbias, s.d_idx, s.d_w, (int)n_exp, (int)used, wscale, wnorm);
    cu(cudaMemcpyAsync(s.nxt, s.d_idx, (size_t)used * sizeof(int), cudaMemcpyDeviceToHost, stream), "lapred d2h");
    s.nxt_n = (int)used;
    s.nxt_for = next_il;
}

/// The layer's real route (ids and the k_eff of the dynamic-k path) plus the experts it sent to the CPU lane and
/// to a PCIe slot copy; the ids that were predicted are counted, then split by the lane they took.  The pending
/// prediction becomes the current one, so the comparison always runs against what the previous layer promised.
inline void lap_note(int il, const int* idxs, int ku, const int* lane, int nlane, const int* slot, int nslot) {
    Lapred& s = lap();
    const bool pair = s.cur_for == il && ku > 0;
    s.cur_for = s.nxt_for;
    s.cur_n = s.nxt_n;
    for (int q = 0; q < s.cur_n; ++q) s.cur[q] = s.nxt[q];
    if (!pair) return;
    for (int i = 0; i < ku; ++i) {
        bool pred = false;
        for (int q = 0; q < s.cur_n; ++q) pred = pred || s.cur[q] == idxs[i];
        if (!pred) continue;
        ++s.hit;
        int in_lane = 0, in_slot = 0;
        for (int q = 0; q < nlane; ++q) in_lane |= lane[q] == idxs[i];
        for (int q = 0; q < nslot; ++q) in_slot |= slot[q] == idxs[i];
        s.lane_cov += in_lane;
        s.slot_cov += in_slot;
    }
    s.slots += ku;
    s.lane_all += nlane;
    s.slot_all += nslot;
    // the second, cheaper baseline: reuse the previous MoE layer's real route instead of predicting one
    for (int i = 0; i < ku; ++i) {
        bool same = false;
        for (int q = 0; q < s.prev_n; ++q) same = same || s.prev[q] == idxs[i];
        if (!same) continue;
        ++s.prev_hit;
        for (int q = 0; q < nlane; ++q) if (lane[q] == idxs[i]) { ++s.prev_cov; break; }
    }
    for (int q = 0; q < ku; ++q) s.prev[q] = idxs[q];
    s.prev_n = ku;
    if (++s.since >= (long) s.moe.size() - 1) {   // one line per step: the last layer has no pair
        s.since = 0;
        std::printf("lapred per step: pred hit %ld/%ld (%.1f%%) lane covered %ld/%ld slot covered %ld/%ld;"
                    " neighbour route hit %ld/%ld (%.1f%%) lane covered %ld/%ld\n",
                    s.hit, s.slots, s.slots ? 100.0 * (double) s.hit / (double) s.slots : 0.0,
                    s.lane_cov, s.lane_all, s.slot_cov, s.slot_all,
                    s.prev_hit, s.slots, s.slots ? 100.0 * (double) s.prev_hit / (double) s.slots : 0.0,
                    s.prev_cov, s.lane_all);
        std::fflush(stdout);
        s.hit = s.slots = s.lane_cov = s.lane_all = s.slot_cov = s.slot_all = s.prev_hit = s.prev_cov = 0;
    }
}

}  // namespace
}  // namespace strata::nemotron
