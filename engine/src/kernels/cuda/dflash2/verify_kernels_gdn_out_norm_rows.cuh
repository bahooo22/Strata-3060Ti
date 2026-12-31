// dflash2 verify: gdn_out_norm_rows - the row-sliced output norm behind gdn_step_groups_split8

#pragma once

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL) && STRATA_VERIFY_MAX_T >= 8
// chats_kernels.hpp: the output norm of rows [0, n_tok), as a kernel of its own behind gdn_step_groups_split8
void gdn_out_norm_rows(const float* z, const float* gamma, float eps, float* y, int h_v, int n_tok, void* xq_out, void* stream) {
    cudaStream_t st = (cudaStream_t) stream;
    if (t_norm_event != nullptr) (void) cudaStreamWaitEvent(st, t_norm_event, 0);
    t_norm_event = nullptr;
    GdnQ81* const xq = static_cast<GdnQ81*>(xq_out);
    const int32_t* const all = nullptr;
    const dim3 ng((unsigned) h_v, (unsigned) n_tok);
    if (xq) launch_pdl(gdn_out_norm_pdl_kernel<true>, ng, dim3(S, RG), 0, st, z, gamma, eps, y, h_v, n_tok, all, 0, xq);
    else launch_pdl(gdn_out_norm_pdl_kernel<false>, ng, dim3(S, RG), 0, st, z, gamma, eps, y, h_v, n_tok, all, 0, xq);
    check("gdn_out_norm_rows");
}
#endif

