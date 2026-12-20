// qsa: see include/strata/kernels/qsa_prompt_attn.hpp.
// src/kernels/cuda/qsa_prompt_attn.cu - see include/strata/kernels/qsa_prompt_attn.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/halo_env.hpp"
#include "strata/core/gfx12_platform_defaults.hpp"
#include "strata/core/q4_arch_switch.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#include "strata/prefill/rtx30_pf_exp.hpp"
#endif  // STRATA_RTX30_CUDA
#include <cstdlib>
#include <cstring>
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/pdl.hpp"
#define STRATA_Q81_FASTMATH_DIV
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

#include <atomic>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <type_traits>

// The gfx12 matrix-core prompt attention (STRATA_HIP_WMMA) with nothing set: on in a Linux build (kGfx12PromptDefaultsOn), and on Windows too in the
// HIP Qwen4-35B-A3B (q4_lite) build.  Measured on a Windows R9700, b1 tree, 3 rounds: Ultra 4K / 16K prompts 2,099 / 2,257 -> 2,501 / 3,039 tok/s,
// Balanced 2,264 / 2,407 -> 2,681 / 3,190, decode unchanged; golden (36 probes, 5,760 tokens vs BF16) within the WMMA margins (R9700-DEC, 2026-12-16).
// STRATA_HIP_WMMA=0 still turns it off.  Every other build reads kGfx12PromptDefaultsOn as before.
#if defined(STRATA_Q4_OPT) && defined(STRATA_USE_HIP)
#define STRATA_PA_GFX12_DEFAULT true
#else
#define STRATA_PA_GFX12_DEFAULT strata::core::kGfx12PromptDefaultsOn
#endif

// The Volta (sm_70) prompt-attention kernels (m8n8k4, further down) are compiled into the experimental CUDA build
// (STRATA_EXPERIMENTAL_SM60) and into strata-q4-lite's packages that carry an sm_70 image (its CMake defines
// STRATA_PA_VOLTA_KERNELS for this file alone).  Without them an sm_70 card has no kernel here: m16n8k8 / m16n8k16 are
// sm_75+ and compile to a trap, so the host must not launch them (qsa_prompt_attn_batch returns false below sm_75).
#if defined(STRATA_EXPERIMENTAL_SM60) || defined(STRATA_PA_VOLTA_KERNELS)
#define STRATA_PA_VOLTA_BUILD 1
#endif

namespace strata::kernels {
namespace {
#include "qsa_prompt_attn_v1.cuh"
#include "qsa_prompt_attn_v2.cuh"
#include "qsa_prompt_attn_v2_decode.cuh"
#include "qsa_prompt_attn_v2_launch.cuh"
#include "qsa_prompt_attn_v3.cuh"
#include "qsa_prompt_attn_v3_k8v4.cuh"
#if !defined(__HIPCC__)
#include "qsa_prompt_attn_v3_p2.cuh"
#include "qsa_prompt_attn_v3_fp16.cuh"
#include "qsa_prompt_attn_v3_p2t.cuh"
#include "qsa_prompt_attn_v3_p2t_decode.cuh"
#include "qsa_prompt_attn_v3_ozaki_g8.cuh"
#endif  // !__HIPCC__
#include "qsa_prompt_attn_launch.cuh"
#include "qsa_prompt_attn_v70.cuh"
#if defined(__HIPCC__)
#include "qsa_prompt_attn_wmma.cuh"
#include "qsa_prompt_attn_wmma_q2_r9700.cuh"
#include "qsa_prompt_attn_wmma_iu8_r9700.cuh"
#include "qsa_prompt_attn_wmma_launch.cuh"
#include "qsa_prompt_attn_wmma_halo.cuh"
#endif

int g_pa_imma = -1;   // STRATA_PROMPT_ATTN_IMMA: -1 not read yet; qsa_prompt_attn_set_imma (tests) overrides it
}  // namespace
#include "qsa_prompt_attn_decode_split_api.cuh"
#include "qsa_prompt_attn_api.cuh"
}  // namespace strata::kernels
