// dflash2: verify_kernels_plan_wrappers
// dflash2 verify: the plan-side launchers - resident_hits_plan, route_tail_renorm, wait_flag_ge_or, copy_i32/copy_or_zero_from_mapped.

#pragma once

void resident_hits_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                        const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                        long long capx, void* stream) {
#if !defined(__HIPCC__)
    const int fast_mode = resident_plan_fast_mode();
    if (fast_mode && n_expert > 0 && n_expert <= 256 && n_entries >= 0 && n_entries <= 1280) {
        resident_plan_indexed_kernel<true><<<1, 256, 0, (cudaStream_t)stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, nullptr, 0, nullptr, fast_mode);
        check("resident_hits_plan_indexed"); return;
    }
#endif
    if (n_entries > kResidentPlanNarrow) {
        if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
            resident_hits_plan_kernel<kResidentPlanMax><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(
                ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx);
        else {
            std::fprintf(stderr, "resident_hits_plan: %d entries, at most %d\n", n_entries, kResidentPlanMax);
            std::exit(1);
        }
    } else {
        resident_hits_plan_kernel<kResidentPlanNarrow><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(
            ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx);
    }
    check("resident_hits_plan");
}
void resident_plan_pcie(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                        const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
                        const unsigned long long* host_alias_layer, int max_m, int32_t* plan, long long capx,
                        long long dst2_off, uint32_t* skip, uint32_t ring, uint32_t* dev_skip_host, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (n_expert <= 0 || n_entries < 0 || n_entries > kResidentPlanMax || n_entries > capx || k <= 0 || max_m < 0 ||
        res_layer == nullptr || host_alias_layer == nullptr || plan == nullptr) {
        resident_plan_pcie_fallback_kernel<<<1, 1, 0, st>>>(skip, dev_skip_host);
        check("resident_plan_pcie_fallback");
        return;
    }
    if (n_entries > kResidentPlanNarrow) {
        resident_plan_pcie_kernel<kResidentPlanMax><<<1, kResidentPlanMax, 0, st>>>(
            ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, host_alias_layer, max_m,
            plan, capx, dst2_off, skip, ring, dev_skip_host);
    } else {
        resident_plan_pcie_kernel<kResidentPlanNarrow><<<1, kResidentPlanNarrow, 0, st>>>(
            ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, host_alias_layer, max_m,
            plan, capx, dst2_off, skip, ring, dev_skip_host);
    }
    check("resident_plan_pcie");
}
void route_tail_renorm(const int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, int k, int n_expert,
                       int tail_rank, void* stream) {
    const int n_entries = n_tok * k;
    if (tail_rank <= 0 || n_entries <= 0) return;
    if (n_entries > kResidentPlanNarrow) {
        if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
            route_tail_renorm_kernel<kResidentPlanMax><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(
                ids, weights, res_layer, n_tok, k, n_expert, tail_rank);
        else {
            std::fprintf(stderr, "route_tail_renorm: %d entries, at most %d\n", n_entries, kResidentPlanMax);
            std::exit(1);
        }
    } else {
        route_tail_renorm_kernel<kResidentPlanNarrow><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(
            ids, weights, res_layer, n_tok, k, n_expert, tail_rank);
    }
    check("route_tail_renorm");
}
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream) {
    wait_flag_ge_or_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, skip);
    check("wait_flag_ge_or");
}
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream) {
    if (n <= 0) return;
    copy_i32_unless_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(dst, (const volatile int32_t*) src, (int) n, skip, value);
    check("copy_i32_from_mapped_unless");
}
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream) {
    if (n <= 0) return;
    const long long n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    copy_or_zero_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4, skip,
                                                                    value);
    check("copy_or_zero_from_mapped");
}
