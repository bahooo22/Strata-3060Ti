// mmvq: native_mmvq_mmvq_il.cuh - native_mmvq_il

#pragma once

void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void* x_il, float* y, int n_in,
                    int n_out, int ncols, void* stream) {
#if !defined(__HIPCC__)
    if (ggml_type == 14 && q6_packed_mmvq_il(weights, x_q8_1, x_il, y, n_in, n_out, ncols, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 19, ggml_type, n_in, n_out, ncols);
        return;
    }
    if (ggml_type == 13 && q45_packed_mmvq_dispatch<true>(weights, x_q8_1, x_il, y, n_in, n_out, ncols, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 19, ggml_type, n_in, n_out, ncols);
        return;
    }
    if (ggml_type == 12 && q45_packed_mmvq_dispatch<false>(weights, x_q8_1, x_il, y, n_in, n_out, ncols, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 19, ggml_type, n_in, n_out, ncols);
        return;
    }
    if (ggml_type == 23 && iq4_xs_packed_mmvq_dispatch(weights, x_q8_1, x_il, y, n_in, n_out, ncols, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 19, ggml_type, n_in, n_out, ncols);
        return;
    }
#endif
    if (!native_mmvq_il_supported(ggml_type, ncols, n_out)) {
        native_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
    const int r = g_tune_rows ? g_tune_rows : il_rows(ggml_type, ncols, n_out);
    strata::dispatch::kernel(strata::dispatch::kDense, 10 + r, ggml_type, n_in, n_out, ncols);   // BW-MEASURE: the interleaved MMVQ, r rows a warp
    validate_shape(n_in, ncols, QK);
    validate_pointer(weights);
    if (ncols == 1) x_il = x_q8_1;   // one column: the plain blocks, no interleaved copy
    validate_pointer(x_il);
    validate_pointer(y);
    validate_stream(stream);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ggml_type) {
    case 23: launch_il_rows<IlIQ4XS>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 12: launch_il_rows<IlQ4K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 13: launch_il_rows<IlQ5K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 14: launch_il_rows<IlQ6K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    case 11: launch_il_rows<IlQ3K>(r, weights, x_il, y, n_in, n_out, ncols, s); break;
    }
    launch_check();
}

