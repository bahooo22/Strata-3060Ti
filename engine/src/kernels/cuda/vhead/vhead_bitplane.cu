// vhead: Clean-room MIT exact 2-stage bit-plane LM head (Q8_0, Q6_K, Q4_K, Q5_K).
// src/kernels/cuda/vhead_bitplane.cu - Clean-room MIT exact 2-stage bit-plane LM head (Q8_0, Q6_K, Q4_K, Q5_K).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Derived strictly from NVIDIA PTX ISA mma.sync.aligned.m16n8k32 (sm_80+) and group-wise Cauchy-Schwarz interval
// bounds on exact 4-bit bit-plane decompositions (ALL types packed as 4-bit nibbles -> 254 MiB for 248K x 2048):
//   - Q8_0 (int8 w in [-128..127]): w = 16 * hi4 + 8 + lo_c, hi4 = w >> 4 in [-8..7], lo_c = (w & 15) - 8 in [-8..7].
//   - Q6_K (int6 q in [-32..31]):   32-elem block quantized to centered 4-bit hi4 in [-8..7] with per-32 fp16 scale d32
//                                   (zero offset term, 1 FMA/MMA, full-rate m16n8k32, 254 MiB hi_tiled + 32 MiB d_tiled).
//   - Q4_K / Q5_K:                  32-elem block packed as hi4 in [-8..7] with d_tiled + m_tiled combined offset.
//
// Overflow-free 2-stage tile-bound architecture (zero candidate list, zero atomic contention):
//   - Stage 1 streams ONLY the coalesced 4-bit hi_tiled plane (~half bandwidth) using INT8 Tensor Cores (m16n8k32)
//     across all T = 1..16 tokens simultaneously, computing exact 8-group Cauchy-Schwarz per-tile upper bounds
//     `tile_hi[t][tile] = max_{r in tile} (approx(r, t) + sum_g rho_sb[r][g] * ||x_t[g]||_2)` and tracking the top-1
//     approximate row `d_seed_best[t]` per token.
//   - Seed pass (1 warp/token, ~1.5 us) evaluates the exact dot product of `d_seed_best[t]` and raises `d_max_lo[t]`
//     to `max(d_max_lo[t], exact(seed_row))`, eliminating the winner's `-rad` penalty and cutting the pruning margin 2x.
//   - Stage 2 scans `tile_hi[t][tile] >= d_max_lo[t]` across all SMs (in L2, ~3 us) and evaluates the exact dot
//     product ONLY on the surviving 16-row tiles, reducing the exact argmax via an order-preserving 64-bit atomicMax
//     (lowest row index wins ties). Zero false negatives, 100.000% exact greedy argmax in EXACT=1 & FAST.
#include "strata/execution/window_width_contract.hpp"
#include "strata/kernels/vhead_bitplane.hpp"
#include "strata/core/bw_q4.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/r9700_q4.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#endif  // STRATA_RTX30_CUDA
#include "strata/core/emulate.hpp"
#if !defined(__HIPCC__)
#include "strata/cuda/blackwell_sm120_common.cuh"
#endif
#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace strata::kernels {

struct BitplaneHeadHandle {
    int type = 0;            // 8 = Q8_0, 12 = Q4_K, 13 = Q5_K, 14 = Q6_K
    int n_in = 0;
    int n_out = 0;
    int n_tiles = 0;         // (n_out + 15) / 16
    int nb32 = 0;            // n_in / 32
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    static constexpr int kMaxT = 64;
#elif defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T > 16
    static constexpr int kMaxT = 64;
#else
    static constexpr int kMaxT = 16;
#endif
    static constexpr int kRhoGroups = 8;
    int rows_cap = kMaxT;    // rows of one pass and of the scratch (vhead_rows_cap at create: 32 on HIP unless the KQP AMD switch is on)
    const void* raw_w = nullptr;
    uint2* hi_tiled = nullptr;      // ALL types: uint2[n_tiles * nb32 * 32] (4-bit nibbles, m16n8k32, 254 MiB @ 248K x 2048)
    uint16_t* d_tiled = nullptr;    // ALL types: uint16_t[n_tiles * nb32 * 16] (31.8 MiB @ 248K x 2048)
    uint16_t* m_tiled = nullptr;    // Q4_K/Q5_K only: uint16_t[n_tiles * nb32 * 16] combined offset
    uint16_t* rho_sb = nullptr;     // uint16_t[n_out * kRhoGroups] fp16 rounded UP exact per-group residual L2 norm (3.8 MiB)
    float* d_x_norm = nullptr;      // [16] total L2 norm (for finiteness check)
    float* d_x_norm_sb = nullptr;   // [16][kRhoGroups] per-group L2 norms
    float* d_x_sum = nullptr;       // [16][nb32]
    int32_t* d_max_lo = nullptr;    // [16] ordered-int32 for atomicMax
    float* d_tile_hi = nullptr;     // [16][n_tiles] (~993 KB for 248K vocab x 16 tokens)
    unsigned long long* d_seed_best = nullptr; // [16] packed (ordered_u32(approx) << 32) | (~row)
    unsigned long long* d_best = nullptr;      // [16] packed (ordered_u32(exact_val) << 32) | (~row)
    size_t total_bytes = 0;
};

#include "vhead_bitplane_repack.cuh"
#include "vhead_bitplane_stage1.cuh"
#include "vhead_bitplane_eval.cuh"
#include "vhead_bitplane_host.cuh"
