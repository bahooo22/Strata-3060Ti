// dflash2: verify_kernels_q4_warp_gemv
// dflash2 verify: qwen4-opt - resident_plan_warp_kernel and router_gemv_and_plan_256x8_kernel inside their own !__HIPCC__ guard.

#pragma once

#include "verify_kernels_qwen4_dynk.cuh"
#include "verify_kernels_qwen4_vbudget.cuh"

#if !defined(__HIPCC__) || !defined(STRATA_HIP_GFX906)   // wave32 HIP as m4/m8
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700   // __match_any_sync
__global__ void __launch_bounds__(32) resident_plan_warp_kernel(const int32_t* __restrict__ ids, int n, int k,
                                                                const int32_t* __restrict__ res, int n_expert,
                                                                const uint8_t* cache_base,
                                                                const unsigned long long* slot_off, long long blob,
                                                                int32_t* __restrict__ pl, long long capx,
                                                                uint32_t* skip, uint32_t ring,
                                                                volatile uint32_t* plan_err) {
    const int lane = threadIdx.x;
    const int32_t eid = (lane < n) ? ids[lane] : (-2 - lane);
    const int32_t slot = (lane < n && eid >= 0 && eid < n_expert) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < n && slot < 0)) {
        if (lane == 0) {
            if (skip != nullptr) *skip = 0;
            else {
                pl[0] = 0; pl[1] = 0; pl[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    // Fast path for T == 1 (n == k): all k top experts of one token are strictly distinct!
    if (n == k) {
        if (lane < n) {
            ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[lane] = lane;
            dst[lane] = lane;
            tok[lane] = 0;
        }
        if (lane == 0) {
            start[n] = n;
            start2[0] = n;
            counts[0] = n;
            counts[1] = n;
            counts[2] = 0;
            if (skip != nullptr) { __threadfence(); *skip = ring; }
        }
        return;
    }

    // T == 2..4 (n <= 32): single-cycle Ampere __match_any_sync grouping, zero shared memory, zero barriers!
    const unsigned active = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
    const unsigned match = __match_any_sync(0xffffffffu, eid) & active;
    const int first_j = (lane < n) ? (__ffs(match) - 1) : lane;
    const bool is_first = (lane < n) && (first_j == lane);
    const int rank_in_group = (lane < n) ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (lane < n) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = lane;
        tok[out_idx] = lane / k;
    }
    const int groups = __shfl_sync(0xffffffffu, pref, 31) & 0xffff;
    if (lane == 0) {
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
        if (skip != nullptr) { __threadfence(); *skip = ring; }
    }
}
#else   // sm_60 / sm_61: see route_and_plan_256x8_m4_kernel
__global__ void __launch_bounds__(32) resident_plan_warp_kernel(const int32_t* __restrict__, int, int,
                                                                const int32_t* __restrict__, int,
                                                                const uint8_t*,
                                                                const unsigned long long*, long long,
                                                                int32_t* __restrict__, long long,
                                                                uint32_t*, uint32_t,
                                                                volatile uint32_t*) {}
#endif
#endif   // !__HIPCC__ || !STRATA_HIP_GFX906 for resident_plan_warp_kernel

#if !defined(__HIPCC__)
// Opt-in single-launch 65-CTA 0-ULP fused router GEMV (+ aux CTA) + top-8 (+ optional all-resident plan)
// for q4_lite (N=2048, NE=256, K=8, NT in {1, 5, 6, 7, 8}; STRATA_ROUTER_FUSED=1).
// - R=4 rows/CTA -> 64 router CTAs + 1 aux CTA = 65 CTAs (64 if w_aux == nullptr); 4x less X L2 traffic.
// - Per-group device counter `ctr_` is zero-initialized once and reset to 0 by the last CTA before Phase 2.
// - Last CTA reads logits with __ldcg (coherent L2 bypass of SM L1) for 100% CUDA-graph replay safety.
// - PLAN=true matches verify_kernels.cu's IEEE expf / div (0-ULP vs route_and_plan_256x8).
// - PLAN=false matches native_router.cu's --use_fast_math __expf / div.full.f32 (0-ULP vs route_topk_logits).
__device__ __forceinline__ float rf_f32_from_bf16(uint16_t h) {
    return __uint_as_float((uint32_t) h << 16);
}

__device__ __forceinline__ float rf_warp_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor_sync(0xffffffffu, v, mask, 32);
    return v;
}

template <bool FAST_MATH>
__device__ __forceinline__ int32_t topk_256x8_warp_cg(const float* STRATA_PDL_RESTRICT logits,
                                                      int32_t* STRATA_PDL_RESTRICT ids,
                                                      float* STRATA_PDL_RESTRICT weights,
                                                      int lane) {
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = __ldcg(logits + lane + i * 32);
        values[i] = __isnanf(v) ? -3.402823466e+38f : (FAST_MATH ? ar_fast_ftz(v) : v);
    }
    float sel_logit = -3.402823466e+38f;
    float top0_logit = -3.402823466e+38f;
    int32_t sel_eid = -1;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;
            }
        }
        if (rank == lane) { sel_logit = best; sel_eid = expert; }
    }
    const float w_raw = (lane < 8)
        ? (FAST_MATH ? __expf(ar_fast_sub_ftz(sel_logit, top0_logit)) : expf(sel_logit - top0_logit))
        : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < 8) {
        ids[lane] = sel_eid;
        weights[lane] = FAST_MATH ? ar_fast_div_ftz(w_raw, selected_sum) : (w_raw / selected_sum);
    }
    return sel_eid;
}

template <int NT, int R, bool PLAN, bool FAST_MATH = !PLAN>
__global__ void __launch_bounds__(256) router_gemv_and_plan_256x8_kernel(
    const float* x_, int64_t ldx,
    const uint16_t* w_, float* y_, int64_t ldy,
    const uint16_t* w_aux_, float* y_aux_, int64_t ldy_aux,
    int32_t* ids_, float* weights_,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err,
    uint32_t* ctr_, int dynk_keep, float dynk_theta, int vb_budget) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
    static_assert(NT == 1 || (NT >= 5 && NT <= 8), "router_gemv_and_plan_256x8_kernel: NT in {1, 5..8}");
    static_assert(R == 4, "router_gemv_and_plan_256x8_kernel: R=4 (65 CTAs)");

    const float* STRATA_PDL_RESTRICT x = x_;
    const uint16_t* __restrict__ w = w_;
    float* STRATA_PDL_RESTRICT y = y_;
    const uint16_t* __restrict__ w_aux = w_aux_;
    float* STRATA_PDL_RESTRICT y_aux = y_aux_;

    struct PlanSmem {
        int32_t s_ids[64];
        int32_t s_first[256];
        uint32_t s_mask[64][2];
        int32_t s_grp_start[64];
        int32_t s_w0_tot;
        int32_t s_err;
        int32_t s_keff[8];   // qwen4dynk: the token's k_eff (8 = all eight experts)
        int32_t s_keep[64];  // qwen4dynk: 1 when the record t (rank < k_eff) goes into the plan
        float s_agg[256];    // qwen4vbudget: the window's routed mass per expert
    };
    union SharedBuf {
        float partials[R][NT][8];
        PlanSmem plan;
    };
    __shared__ SharedBuf smem;
    __shared__ int is_last;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    constexpr int kRouterCtas = 256 / R;
    const bool is_aux = ((int) blockIdx.x >= kRouterCtas);

    // Phase 1: Exact 0-ULP BF16 GEMV (scoped so NVCC frees all GEMV regs before Phase 2)
    {
        if (is_aux) {
            const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w_aux);
            uint32_t wv[4];
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) wv[qq] = __ldg(w2 + t + qq * 256);
            pdl_wait();
            float acc[NT];
#pragma unroll
            for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                const float w0 = rf_f32_from_bf16((uint16_t) wv[qq]);
                const float w1 = rf_f32_from_bf16((uint16_t) (wv[qq] >> 16));
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float2 in = *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * 256));
                    acc[k] = __fmaf_rn(w0, in.x, acc[k]);
                    acc[k] = __fmaf_rn(w1, in.y, acc[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float s = rf_warp_sum(acc[k]);
                if (lane == 0) smem.partials[0][k][warp] = s;
            }
            __syncthreads();
            if (warp == 0) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float s = rf_warp_sum(lane < 8 ? smem.partials[0][k][lane] : 0.0f);
                    if (lane == 0) y_aux[(size_t) k * ldy_aux] = s;
                }
            }
        } else {
            const int row0 = (int) blockIdx.x * R;
            uint32_t wv[R][4];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w + (size_t) (row0 + r) * 2048);
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) wv[r][qq] = __ldg(w2 + t + qq * 256);
            }
            pdl_wait();
            float acc[R][NT];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float2 in = *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * 256));
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float w0 = rf_f32_from_bf16((uint16_t) wv[r][qq]);
                        const float w1 = rf_f32_from_bf16((uint16_t) (wv[r][qq] >> 16));
                        acc[r][k] = __fmaf_rn(w0, in.x, acc[r][k]);
                        acc[r][k] = __fmaf_rn(w1, in.y, acc[r][k]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float s = rf_warp_sum(acc[r][k]);
                    if (lane == 0) smem.partials[r][k][warp] = s;
                }
            }
            __syncthreads();
            if (warp < R) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float s = rf_warp_sum(lane < 8 ? smem.partials[warp][k][lane] : 0.0f);
                    if (lane == 0) y[(size_t) k * ldy + row0 + warp] = s;
                }
            }
        }
    }

    // Inter-CTA arrival barrier: flush every writer warp's global stores to L2 BEFORE __syncthreads() + atomicAdd
    __threadfence();
    __syncthreads();
    if (t == 0) {
        is_last = (atomicAdd(ctr_, 1u) == (gridDim.x - 1u)) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last) {
        pdl_trigger();
        return;
    }
    if (t == 0) atomicExch(ctr_, 0u);
    __threadfence();
    pdl_trigger();   // REVIEW-NV S4: pdl_wait() already executed; dependent MoE waits at pdl_wait() before reading pl/ids

    // Phase 2: Last CTA executes exact top-8 (+ optional deterministic all-resident plan) via coherent __ldcg
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;

    if constexpr (!PLAN) {
        (void) res_; (void) cache_base; (void) slot_off; (void) blob;
        (void) pl_; (void) capx; (void) plan_err;
        if (warp < NT) {
            topk_256x8_warp_cg<FAST_MATH>(y + (size_t) warp * ldy, ids + (size_t) warp * 8,
                                          weights + (size_t) warp * 8, lane);
        }
        return;
    } else {
        const int32_t* STRATA_PDL_RESTRICT res = res_;
        int32_t* STRATA_PDL_RESTRICT pl = pl_;
        int32_t* counts = pl;
        int32_t* start = pl + 4;
        int32_t* dst = start + capx + 1;
        int32_t* tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
        int32_t* start2 = pl + ptr_off + 4 * capx;

        if constexpr (NT == 1) {
            if (warp != 0) return;
            const int32_t eid = topk_256x8_warp_cg<FAST_MATH>(y, ids, weights, lane);
            const int keff = (dynk_keep > 0) ? qwen4dynk::warp_k_eff(weights, lane, dynk_keep, dynk_theta) : 8;   // qwen4dynk
            const int32_t slot = (lane < keff && eid >= 0 && eid < 256) ? res[eid] : -1;
            if (__any_sync(0xffffffffu, lane < keff && slot < 0)) {
                if (lane == 0) {
                    pl[0] = 0; pl[1] = 0; pl[2] = 0;
                    if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
                }
                return;
            }
            if (lane < keff) {
                ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
                start[lane] = lane;
                dst[lane] = lane;
                tok[lane] = 0;
            }
            if (lane == 0) {
                start[keff] = keff;
                start2[0] = keff;
                counts[0] = keff;
                counts[1] = keff;
                counts[2] = 0;
            }
            return;
        } else {
            // NT in 5..8: 100% deterministic O(1)-rank SMEM bucket plan using atomicOr 64-bit bitmask
            smem.plan.s_first[t] = 64;
            if (t < 64) {
                smem.plan.s_mask[t][0] = 0u;
                smem.plan.s_mask[t][1] = 0u;
                smem.plan.s_keep[t] = 1;
            }
            smem.plan.s_agg[t] = 0.0f;
            if (t == 0) smem.plan.s_err = 0;

            if (warp < NT) {
                const int32_t sel_eid = topk_256x8_warp_cg<FAST_MATH>(y + (size_t) warp * ldy, ids + (size_t) warp * 8,
                                                                       weights + (size_t) warp * 8, lane);
                if (lane < 8) smem.plan.s_ids[warp * 8 + lane] = sel_eid;
                int keff_w = 8;
                if (dynk_keep > 0) keff_w = qwen4dynk::warp_k_eff(weights + (size_t) warp * 8, lane, dynk_keep, dynk_theta);
                if (lane == 0) smem.plan.s_keff[warp] = keff_w;
            }
            __syncthreads();

            // qwen4vbudget: aggregate the window's routed mass per expert, then keep the top-B by it
            if (vb_budget > 0) {
                if (t < NT * 8) atomicAdd(&smem.plan.s_agg[smem.plan.s_ids[t]], weights[t]);
                __syncthreads();
            }

            constexpr int n = NT * 8;
            int32_t eid = -1;
            int32_t slot = -1;
            if (t < n) {
                eid = smem.plan.s_ids[t];
                const bool keep_t = ((t & 7) < smem.plan.s_keff[t >> 3]) &&   // qwen4dynk: k_eff == 8 when off
                                    (vb_budget <= 0 || qwen4vbudget::window_top_b(smem.plan.s_agg, eid, vb_budget));
                smem.plan.s_keep[t] = keep_t ? 1 : 0;
                if (keep_t) {
                    slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
                    if (slot < 0) atomicExch(&smem.plan.s_err, 1);
                    else atomicMin(&smem.plan.s_first[eid], t);
                }
            }
            __syncthreads();
            if (smem.plan.s_err != 0) {
                if (t == 0) {
                    pl[0] = 0; pl[1] = 0; pl[2] = 0;
                    if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
                }
                return;
            }

            int32_t f = -1;
            if (t < n && smem.plan.s_keep[t]) {
                f = smem.plan.s_first[eid];
                atomicOr(&smem.plan.s_mask[f][t >> 5], 1u << (t & 31));
            }
            __syncthreads();

            int my_pack = 0;
            int pref = 0;
            if (t < 64) {
                const bool is_first = (t < n) && (f == t);
                const int cnt = is_first ? (__popc(smem.plan.s_mask[t][0]) + __popc(smem.plan.s_mask[t][1])) : 0;
                my_pack = is_first ? ((cnt << 16) | 1) : 0;
                pref = my_pack;
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const int up = __shfl_up_sync(0xffffffffu, pref, d);
                    if (lane >= d) pref += up;
                }
                if (t == 31) smem.plan.s_w0_tot = pref;
            }
            __syncthreads();

            if (t < 64) {
                if (warp == 1) pref += smem.plan.s_w0_tot;
                const int excl = pref - my_pack;
                if (t < n && f == t) {
                    const int grp_idx = excl & 0xffff;
                    const int ent_start = excl >> 16;
                    smem.plan.s_grp_start[t] = ent_start;
                    ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
                    start[grp_idx] = ent_start;
                }
                if (t == 63) {
                    const int n_grp = pref & 0xffff;
                    const int n_eff = pref >> 16;   // qwen4dynk: == n when off (every record kept)
                    start[n_grp] = n_eff;
                    start2[0] = n_eff;
                    counts[0] = n_grp;
                    counts[1] = n_eff;
                    counts[2] = 0;
                }
            }
            __syncthreads();

            if (t < n && smem.plan.s_keep[t]) {
                const uint32_t m0 = smem.plan.s_mask[f][0];
                const uint32_t m1 = smem.plan.s_mask[f][1];
                const int rank_in_grp = (t < 32) ? __popc(m0 & ((1u << lane) - 1u))
                                                 : (__popc(m0) + __popc(m1 & ((1u << lane) - 1u)));
                const int out_idx = smem.plan.s_grp_start[f] + rank_in_grp;
                dst[out_idx] = t;
                tok[out_idx] = t >> 3;
            }
        }
    }
#else
    (void) x_; (void) ldx; (void) w_; (void) y_; (void) ldy;
    (void) w_aux_; (void) y_aux_; (void) ldy_aux;
    (void) ids_; (void) weights_; (void) res_; (void) cache_base;
    (void) slot_off; (void) blob; (void) pl_; (void) capx; (void) plan_err; (void) ctr_;
#endif
}
#endif   // !__HIPCC__ for router_gemv_and_plan_256x8_kernel
