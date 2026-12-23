// dflash2: verify_kernels_resident_wrapper
// dflash2 verify: the resident_plan launcher (the fast-mode dispatch and the narrow/max kernels).

#pragma once

void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err,
                   bool allow_partial) {
#if !defined(__HIPCC__)
    const int fast_mode = resident_plan_fast_mode();
    // Preserve Q4 T=1 warp path contract on duplicate synthetic inputs in mode 1.
#if defined(STRATA_Q4_OPT)
    const bool legacy_t1 = fast_mode == 1 && !allow_partial && n_entries == k &&
                           n_entries <= 32 && route_and_plan_256x8_supported();
#else
    const bool legacy_t1 = false;
#endif
    if (fast_mode && !legacy_t1 && n_expert > 0 && n_expert <= 256 && n_entries >= 0 && n_entries <= 1280) {
        if (allow_partial)
            resident_plan_indexed_kernel<true><<<1, 256, 0, (cudaStream_t)stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring, plan_err, fast_mode);
        else
            resident_plan_indexed_kernel<false><<<1, 256, 0, (cudaStream_t)stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring, plan_err, fast_mode);
        check("resident_plan_indexed"); return;
    }
#endif
    if (allow_partial) {
        if (n_entries > kResidentPlanNarrow) {
            if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
                resident_plan_kernel<kResidentPlanMax, true><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
            else {
                std::fprintf(stderr, "resident_plan: %d entries, at most %d\n", n_entries, kResidentPlanMax);
                std::exit(1);
            }
        } else {
            resident_plan_kernel<kResidentPlanNarrow, true><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
        }
    } else {
#if defined(STRATA_Q4_OPT) && !defined(STRATA_HIP_GFX906)
#if defined(__HIPCC__)
        // wave32 HIP, as on CUDA, for the q4_lite shape only (k == 8): the kernel's n == k path takes one token's top-k as distinct, which
        // the 256 x 8 router guarantees; another shape keeps the general kernel
        if (n_entries <= 32 && k == 8 && hip_wave32_route_plan()) {
#else
        if (n_entries <= 32 && route_and_plan_256x8_supported()) {   // qwen4-opt: one warp, no shared memory, no barriers (sm_70+, q4_lite)
#endif
            resident_plan_warp_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(
                ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring, plan_err);
        } else
#endif
        if (n_entries > kResidentPlanNarrow) {
            if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
                resident_plan_kernel<kResidentPlanMax, false><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
            else {
                std::fprintf(stderr, "resident_plan: %d entries, at most %d\n", n_entries, kResidentPlanMax);
                std::exit(1);
            }
        } else {
            resident_plan_kernel<kResidentPlanNarrow, false><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                                  blob, plan, capx, skip, ring, plan_err);
        }
    }
    check("resident_plan");
}
