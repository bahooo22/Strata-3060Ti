// ncx: ncx_kernels.cu
#include "ncx_kernels_part01.cuh"
#include "ncx_kernels_part02.cuh"
        if (lane == 0) { s_weq[warp] = __popc(bq); }
        __syncthreads();
        // ties taken before this thread = the chunk's ties in lower warps and lanes, on top of the earlier chunks'
        uint32_t eq_before = s_ties + __popc(bq & below);
        for (int w = 0; w < warp; ++w) eq_before += s_weq[w];
        const bool take_eq = eq && eq_before < need_ties;
        const uint32_t sel = gt || take_eq;
        const uint32_t bs = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) s_wsel[warp] = __popc(bs);
        __syncthreads();
        uint32_t pos = s_out + __popc(bs & below);
        for (int w = 0; w < warp; ++w) pos += s_wsel[w];
        if (sel && (int)pos < topk) dst[pos] = j;
        (void)bg;
        __syncthreads();
        if (tid == 0) {
            uint32_t ts = 0, so = 0;
            for (int w = 0; w < 8; ++w) { ts += s_weq[w]; so += s_wsel[w]; }
            s_ties += ts;
            s_out += so;
        }
        __syncthreads();
    }
}
void launch_topk_det(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st) {
    k_topk_det<<<T, 256, 0, st>>>(scores, stride, topk_out, pos_start, topk);
}

// Section 5 helper: decode n elements of a [1, n] row into floats (and the fwht'ed x dot) - used by ncx s5check
}  // namespace ncx
