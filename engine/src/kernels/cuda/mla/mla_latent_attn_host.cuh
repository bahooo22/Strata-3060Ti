// mla: part of the mla_latent_attn monolith: the host side: the split suggestion, the plan query, the partials, merge and attn entries, closing the strata::kernels namespace (monolith lines 972-1030)
// mla_latent_attn_host.cuh - part of the mla_latent_attn monolith: the host side: the split suggestion, the plan query, the partials, merge and attn entries, closing the strata::kernels namespace (monolith lines 972-1030)

#pragma once


int mla_latent_suggest_splits(int n_head, int n_tok, int max_kv, MlaCacheType type, MlaPrecision precision, bool bit_exact_per_query) {
    // the plan depends on the geometry only: aligned dummy pointers stand in for the buffers
    const float* f = reinterpret_cast<const float*>(static_cast<uintptr_t>(4096));
    MlaLatentArgs a;
    a.n_head = n_head; a.n_tok = n_tok; a.scale = 1.0f;
    a.q_abs = f; a.qa_tok = static_cast<int64_t>(n_head) * 512; a.qa_head = 512;
    a.q_rope = f; a.qr_tok = static_cast<int64_t>(n_head) * 64; a.qr_head = 64;
    a.lat = f; a.type = type; a.pe = type == MlaCacheType::kF32 ? nullptr : f; a.lat_scales = f;
    a.max_kv = max_kv; a.precision = precision; a.bit_exact_per_query = bit_exact_per_query;
    MlaLatentPlan p;
    return mla_latent_plan(a, &p) == cudaSuccess ? p.n_split : 1;
}

cudaError_t mla_latent_plan(const MlaLatentArgs& a, MlaLatentPlan* plan) {
    if (validate(a) != cudaSuccess) return cudaErrorInvalidValue;
    const Chosen c = choose(a);
    prepare_kernels(c, a);
    if (plan) {
        plan->n_split = c.n_split; plan->split_len = c.split_len; plan->variant = c.variant; plan->tensor_core = c.variant >= kVarTcFast;
        plan->part_floats = part_floats_of(a, c.n_split); plan->pmd_floats = pmd_floats_of(a, c.n_split);
        plan->workspace_bytes = c.n_split == 1 ? 0 : (((plan->part_floats + 63) & ~size_t(63)) + plan->pmd_floats) * 4;
        plan->name = c.variant == kVarFast16 ? "simt-fp32-rm16" : c.variant == kVarFast8 ? "simt-fp32-rm8" : c.variant == kVarTcSplit ? "tc-split" : c.variant == kVarTcFast ? "tc-fast" : "generic";
    }
    return cudaSuccess;
}

cudaError_t mla_latent_attn_partials(const MlaLatentArgs& a, cudaStream_t st) {
    if (validate(a) != cudaSuccess) return cudaErrorInvalidValue;
    const Chosen c = choose(a);
    float *part, *pmd;
    cudaError_t e = get_buffers(a, c.n_split, &part, &pmd);
    if (e != cudaSuccess) return e;
    return launch_main(a, c, false, true, part, pmd, st);
}

cudaError_t mla_latent_attn_merge(const MlaLatentArgs& a, cudaStream_t st) {
    if (validate(a) != cudaSuccess || !a.out) return cudaErrorInvalidValue;
    const Chosen c = choose(a);
    float *part, *pmd;
    cudaError_t e = get_buffers(a, c.n_split, &part, &pmd);
    if (e != cudaSuccess) return e;
    return launch_merge(a, c, part, pmd, st);
}

cudaError_t mla_latent_attn(const MlaLatentArgs& a, cudaStream_t st) {
    if (validate(a) != cudaSuccess || !a.out) return cudaErrorInvalidValue;
    const Chosen c = choose(a);
    if (c.n_split == 1) return launch_main(a, c, true, false, nullptr, nullptr, st);
    float *part, *pmd;
    cudaError_t e = get_buffers(a, c.n_split, &part, &pmd);
    if (e != cudaSuccess) return e;
    e = launch_main(a, c, false, false, part, pmd, st);
    if (e != cudaSuccess) return e;
    return launch_merge(a, c, part, pmd, st);
}

}  // namespace strata::kernels

