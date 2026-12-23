// dflash2: verify_kernels_q4_topk_t1
// dflash2 verify: qwen4-opt (inside the .cu STRATA_Q4_OPT guard) - topk_256x8_warp and route_and_plan_256x8_t1_kernel.

#pragma once

// ---- qwen4-opt (alesha-pro/Strata 0d42d69f1a): the 256 x 8 router fused with the all-resident expert plan.
// t1 and w64 kernels use zero __match_any_sync and work identically (0-ULP) on HIP gfx1201 (R9700)!
// FAST_MATH=false (default, STRATA_AR_ROUTER_EXACT=0): stock IEEE expf / div (100% byte-identical).
// FAST_MATH=true  (opt-in,  STRATA_AR_ROUTER_EXACT=1): .ftz subnormal flush + __expf + div.full.ftz.f32,
//                 matching native_router.cu (--use_fast_math: --ftz=true --prec-div=false).
__device__ __forceinline__ float ar_fast_ftz(float v) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float r;
    asm("add.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(v), "f"(0.0f));
    return r;
#else
    return (fabsf(v) < 1.175494351e-38f) ? 0.0f : v;
#endif
}

__device__ __forceinline__ float ar_fast_sub_ftz(float a, float b) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float r;
    asm("sub.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return ar_fast_ftz(a - b);
#endif
}

__device__ __forceinline__ float ar_fast_div_ftz(float a, float b) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    float r;
    asm("div.full.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a / b;
#endif
}

template <bool FAST_MATH = false>
__device__ __forceinline__ int32_t topk_256x8_warp(const float* STRATA_PDL_RESTRICT logits,
                                                    int32_t* STRATA_PDL_RESTRICT ids,
                                                    float* STRATA_PDL_RESTRICT weights) {
    const int lane = threadIdx.x;
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = logits[lane + i * 32];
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

template <bool FAST_MATH>
__global__ void __launch_bounds__(32) route_and_plan_256x8_t1_kernel(
    const float* logits_, int32_t* ids_, float* weights_,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err) {
    pdl_wait();
    pdl_trigger();   // after the wait (REVIEW-NV S4): a successor's pre-wait part never overlaps the GEMV two launches back
    const float* STRATA_PDL_RESTRICT logits = logits_;
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;
    const int32_t* STRATA_PDL_RESTRICT res = res_;
    int32_t* STRATA_PDL_RESTRICT pl = pl_;
    const int lane = threadIdx.x;
    const int32_t eid = topk_256x8_warp<FAST_MATH>(logits, ids, weights);
    const int32_t slot = (lane < 8 && eid >= 0 && eid < 256) ? res[eid] : -1;
#if defined(__HIPCC__)
    if (__any(lane < 8 && slot < 0)) {
#else
    if (__any_sync(0xffffffffu, lane < 8 && slot < 0)) {
#endif
        if (lane == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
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
    if (lane < 8) {
        ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[lane] = lane;
        dst[lane] = lane;
        tok[lane] = 0;
    }
    if (lane == 0) {
        start[8] = 8;
        start2[0] = 8;
        counts[0] = 8;
        counts[1] = 8;
        counts[2] = 0;
    }
}
