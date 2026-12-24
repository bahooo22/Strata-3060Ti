// include/strata/kernels/q4s_swapab.hpp - B-side API for the q4lite monomoe_swapab port (Q4S / qwen4exp).
//
// Env gates (default OFF):
//   STRATA_Q4S_SWAPAB=1        - enable the SwapAB decode/verify path (caller decides where to call it)
//   STRATA_Q4S_SWAPAB_EXACT=1  - EXACT tier (FP32 reference dot products, < 1e-5 vs stock)
#pragma once

#include <cstdint>

namespace strata::kernels {

/// Env gates for the ported monomoe_swapab path (cached lambdas).
bool q4s_swapab_on();
bool q4s_swapab_exact();

/// Run the ported monomoe_swapab MoE kernel over a layer's Q4S expert blobs (B format).
///   blob_ptr     : [cap_groups] device array of pointers to Q4sBlobHeader (header 256 B + body);
///                  blob_ptr[g]->expert gives the expert id (0..n_exp-1).
///   n_groups_dev : device int32 pointer to the group count (or nullptr -> all cap_groups scanned).
///   ids          : [M * top_k] routed expert ids (router output for the M tokens), device.
///   rw           : [M * top_k] routed weights, device.
///   xr_f32       : [M, n_embd] FWHT-128-rotated activations, device.
///   y_out        : [M, n_embd] combined routed output (weighted sum; no shared expert), device.
/// Returns false when the geometry/device is unsupported (caller falls back to q4s_expert_grouped).
bool q4s_swapab_grouped(const unsigned long long* blob_ptr, const int32_t* n_groups_dev, int cap_groups,
                        const int32_t* ids, const float* rw, const float* xr_f32,
                        int M, int top_k, int n_embd, int n_ff, int n_exp,
                        float* y_out, int device, void* stream);

/// y[m, d] += shared[m, d] for the M tokens of a group (shared expert already gated; the SwapAB path adds it
/// after the routed combine). Wired for the q4s swapab path only.
void q4s_swapab_add_shared(float* y, const float* shared, int M, int n_embd, void* stream);

}  // namespace strata::kernels
