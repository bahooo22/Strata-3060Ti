// dflash2: tree_verify - the gdn_tree_wy_norm launcher (the TreeWY norm with its internal !__HIPCC__ guard).

#pragma once

void gdn_tree_wy_norm(const float* state, const float* hbuf, int C, const float* gate,
                      const float* beta, const float* z, const float* gamma, float eps,
                      float* y, int h_k, int h_v, int T, const int32_t* d_parent,
                      const uint32_t* d_anc_mask, void* stream, void* xq_q8_1,
                      const int32_t* d_dfs_ops) {
    (void) d_anc_mask;
    if (T < 1 || T > 32) throw std::invalid_argument("gdn_tree_wy_norm: T out of range [1, 32]");
    if (d_dfs_ops == nullptr) throw std::invalid_argument("gdn_tree_wy_norm: d_dfs_ops required");
    (void) d_parent;
#if !defined(__HIPCC__)
    // Raise SMEM carveout to 65% (~64 KiB on sm_120) so 4 CTAs x 9.2 KiB <= 64 KiB fit in 1 wave across 170 SMs.
    static std::atomic<bool> carve_done[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 &&
        !carve_done[dev].load(std::memory_order_acquire)) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            strata::cc_major_of(maj) >= 8) {
            (void) cudaFuncSetAttribute(gdn_tree_dfs_split8_kernel<2>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 65);
            (void) cudaGetLastError();
        }
        carve_done[dev].store(true, std::memory_order_release);
    }
#endif
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const dim3 dfs_grid((unsigned) h_v, (unsigned) (S / kTreeDfsCols));
    if (T <= kTreeMaxT) {
        launch_pdl(gdn_tree_dfs_split8_kernel<2>, dfs_grid, dim3(32), 0, cs,
                   state, hbuf, C, gate, beta, y, h_k, h_v, T, d_dfs_ops);
    } else if (T <= 16) {
        launch_pdl(gdn_tree_dfs_split8_kernel<3>, dfs_grid, dim3(32), 0, cs,
                   state, hbuf, C, gate, beta, y, h_k, h_v, T, d_dfs_ops);
    } else {
        launch_pdl(gdn_tree_dfs_split8_kernel<4>, dfs_grid, dim3(32), 0, cs,
                   state, hbuf, C, gate, beta, y, h_k, h_v, T, d_dfs_ops);
    }
    const dim3 norm_grid((unsigned) h_v, (unsigned) T);
    if (xq_q8_1 != nullptr) {
        launch_pdl(gdn_tree_out_norm_kernel<true>, norm_grid, dim3(S), 0, cs,
                   y, z, gamma, eps, h_v, reinterpret_cast<TreeGdnQ81*>(xq_q8_1));
    } else {
        launch_pdl(gdn_tree_out_norm_kernel<false>, norm_grid, dim3(S), 0, cs,
                   y, z, gamma, eps, h_v, static_cast<TreeGdnQ81*>(nullptr));
    }
    check("gdn_tree_wy_norm");
}

