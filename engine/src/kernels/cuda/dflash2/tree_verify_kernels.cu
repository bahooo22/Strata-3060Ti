// dflash2: Spec S2 UBTree + Bole/TreeWY CUDA kernels.
// src/kernels/cuda/tree_verify_kernels.cu - Spec S2 UBTree + Bole/TreeWY CUDA kernels.
//
// Standalone compilation unit (zero edits to verify_kernels.cu / dflash2.cu / qsa_decode_attn.cu).
// Every kernel compiles cleanly on sm_75..sm_120 and HIP with 0 stack spills and 0 odd-UR LDGSTS.
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/geometry.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace strata::kernels {
namespace {
#include "tree_verify_common.cuh"
#include "tree_verify_tail_sink.cuh"
#include "tree_verify_select_tree.cuh"
#include "tree_verify_conv_l2_tree.cuh"
#include "tree_verify_tree_dfs.cuh"
#include "tree_verify_qsa_sel.cuh"
#include "tree_verify_commit_layers.cuh"
#include "tree_verify_compact_kv.cuh"
#include "tree_verify_mtp_top4.cuh"
}  // namespace

#include "tree_verify_api_sink_sel.cuh"
#include "tree_verify_api_wy.cuh"
#include "tree_verify_api_qsa.cuh"
#include "tree_verify_api_mtp.cuh"
}  // namespace strata::kernels
