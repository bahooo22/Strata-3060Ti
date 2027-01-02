// dense_tc: dense_i8_tc_r97_dispatch.cuh - dispatch_type launchers

#pragma once

template <int GTYPE>
static bool dispatch_type(const uint8_t* w, const Q81Block* xq, float* y,
                          int n_in, int n_out, int T, cudaStream_t s) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    const int nchunks = ((n_in >> 5) + 7) >> 3;
    const size_t x_col_blk = (size_t) (n_in >> 5);

    static const bool use_t32 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_T32", true);
    static const bool use_ks8 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_KS8", true);
    static const bool use_ks4 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_KS4", true);
    static const bool use_t64 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_T64", true);
    if (T > 32) {
        if (use_t64 && use_ks8 && n_out >= 1024 && n_out <= 2048 && nchunks >= 8 && T <= 64) {
            const unsigned nb = (unsigned) ((n_out + 15) / 16);
            dense_i8_wmma_ks8_r97_kernel<GTYPE, 4><<<nb, 256u, 0, s>>>(w, xq, y, n_in, n_out, T);
            return cudaGetLastError() == cudaSuccess;
        }
        for (int t0 = 0; t0 < T; t0 += 32) {
            const int nt = (T - t0 > 32) ? 32 : (T - t0);
            if (!dispatch_type<GTYPE>(w, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * (size_t) n_out, n_in, n_out, nt, s))
                return false;
        }
        return true;
    }

    if (use_ks8 && n_out >= 1024 && n_out <= 2048 && nchunks >= 8 && T >= 1 && T <= 32) {
        const unsigned nb = (unsigned) ((n_out + 15) / 16);
        if (T <= 16) dense_i8_wmma_ks8_r97_kernel<GTYPE, 1><<<nb, 256u, 0, s>>>(w, xq, y, n_in, n_out, T);
        else         dense_i8_wmma_ks8_r97_kernel<GTYPE, 2><<<nb, 256u, 0, s>>>(w, xq, y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }
    static const int ks4_max_n = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_DENSE_KS4_MAX_N", 4096);
    static const int out_sk    = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_DENSE_OUT_SK", 1);
    static const bool allow_split = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_SPLITK", true);

    if (use_t32 && T > 16 && T <= 32 && n_out <= 8192) {
        int split_k = 1;
        float* part = nullptr;
        if (allow_split && n_out <= 512 && nchunks >= 4) {
            part = ensure_split_part(dev, s);
            if (part != nullptr) {
                split_k = (n_out <= 256 && nchunks >= 4) ? 4 : 2;
                if (split_k > nchunks) split_k = nchunks;
            }
        }
        const dim3 grid((unsigned) ((n_out + 15) / 16), (unsigned) split_k);
        if (split_k > 1) {
            dense_i8_wmma_ks4_t32_r97_kernel<GTYPE><<<grid, 128, 0, s>>>(w, xq, part, n_in, n_out, T, split_k);
            const unsigned rblk = (unsigned) ((T * n_out + 255) / 256);
            reduce_split_k_kernel<<<rblk, 256, 0, s>>>(part, y, n_out, T, split_k);
        } else {
            dense_i8_wmma_ks4_t32_r97_kernel<GTYPE><<<grid, 128, 0, s>>>(w, xq, y, n_in, n_out, T, 1);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    for (int t0 = 0; t0 < T; t0 += 16) {
        const int nt = (T - t0 < 16) ? (T - t0) : 16;
        const Q81Block* x_sub = xq + (size_t) t0 * x_col_blk;
        float* y_sub = y + (size_t) t0 * (size_t) n_out;

        if (use_ks4 && n_out <= ks4_max_n) {
            int split_k = 1;
            float* part = nullptr;
            if (allow_split && n_out <= kMaxSplitOut) {
                if (n_out <= 512 && nchunks >= 4) {
                    part = ensure_split_part(dev, s);
                    if (part != nullptr) {
                        split_k = (n_out <= 256 && nchunks >= 4) ? 4 : 2;
                        if (split_k > nchunks) split_k = nchunks;
                    }
                } else if (n_out <= 2048 && nchunks >= 8 && out_sk > 1) {
                    part = ensure_split_part(dev, s);
                    if (part != nullptr) {
                        split_k = (out_sk > kMaxSplitK) ? kMaxSplitK : out_sk;
                        if (split_k > nchunks) split_k = nchunks;
                    }
                }
            }
            const dim3 grid((unsigned) ((n_out + 15) / 16), (unsigned) split_k);
            if (split_k > 1) {
                dense_i8_wmma_ks4_r97_kernel<GTYPE><<<grid, 128, 0, s>>>(w, x_sub, part, n_in, n_out, nt, split_k);
                const unsigned rblk = (unsigned) ((nt * n_out + 255) / 256);
                reduce_split_k_kernel<<<rblk, 256, 0, s>>>(part, y_sub, n_out, nt, split_k);
            } else {
                dense_i8_wmma_ks4_r97_kernel<GTYPE><<<grid, 128, 0, s>>>(w, x_sub, y_sub, n_in, n_out, nt, 1);
            }
            continue;
        }

        int split_k = 1;
        float* part = nullptr;
        if (allow_split && n_out <= kMaxSplitOut && ((n_out <= 512 && nchunks >= 4) || (n_out <= 2048 && nchunks >= 8))) {
            part = ensure_split_part(dev, s);
            if (part != nullptr) {
                if (n_out <= 256 && nchunks >= 8) split_k = 8;
                else if (n_out <= 512) split_k = 4;
                else split_k = (nchunks >= 16) ? 4 : 2;
                if (split_k > nchunks) split_k = nchunks;
            }
        }

        if (split_k > 1) {
            const dim3 grid((unsigned) ((n_out + 63) / 64), (unsigned) split_k);
            dense_i8_wmma_r97_kernel<GTYPE, 4><<<grid, 128, 0, s>>>(w, x_sub, part, n_in, n_out, nt, split_k);
            const unsigned rblk = (unsigned) ((nt * n_out + 255) / 256);
            reduce_split_k_kernel<<<rblk, 256, 0, s>>>(part, y_sub, n_out, nt, split_k);
        } else if (n_out <= 512) {
            const dim3 grid((unsigned) ((n_out + 15) / 16), 1u);
            dense_i8_wmma_r97_kernel<GTYPE, 1><<<grid, 32, 0, s>>>(w, x_sub, y_sub, n_in, n_out, nt, 1);
        } else if (n_out <= 2048) {
            const dim3 grid((unsigned) ((n_out + 31) / 32), 1u);
            dense_i8_wmma_r97_kernel<GTYPE, 2><<<grid, 64, 0, s>>>(w, x_sub, y_sub, n_in, n_out, nt, 1);
        } else {
            const dim3 grid((unsigned) ((n_out + 63) / 64), 1u);
            dense_i8_wmma_r97_kernel<GTYPE, 4><<<grid, 128, 0, s>>>(w, x_sub, y_sub, n_in, n_out, nt, 1);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}


#include "dense_i8_tc_r97_exact.cuh"

}  // namespace r97_dense
