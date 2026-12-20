// mla: Strata's own absorbed-MLA attention over a latent KV cache (see strata/kernels/mla_latent_attn.hpp).
// mla_latent_attn.cu - Strata's own absorbed-MLA attention over a latent KV cache (see strata/kernels/mla_latent_attn.hpp).
//
// Clean-room design from the maths: S = scale * (q_abs . c + q_rope . k_pe), online softmax over key tiles, O += P c, split-K over the key
// range with an exact (max, denominator) merge.  Sources used: the definition of absorbed MLA, the online-softmax identity, the
// flash-decoding split-and-merge idea, NVIDIA's PTX ISA / CUDA programming guide for mma / ldmatrix / cp.async.  No other attention
// kernel source was read.
//
// Kernels
//   mla_fast_kernel<RM, SR, CT>   R = 512, P = 64.  One block = one query token x RM consecutive heads (RM = 16, or 8 where the shared
//                                 memory limit is 64 KB), 256 threads, key tiles of 16 slots staged in shared memory (fp32), the RM
//                                 queries resident in shared memory.  S tile: warp w owns (SR rows x 4 keys), lanes split the 576-wide
//                                 dot product, a butterfly reduce-scatter leaves one score per lane.  PV: each thread owns
//                                 (RM/4 rows x 8 columns).  Pure fp32 FMA: the accuracy path for fp32 caches.
//   mla_generic_kernel<NC>        any R (multiple of 4, <= 1024) and P: one head per block, one warp per key.  Slow, simple, always right.
//   mla_merge_kernel              combines the split-K partials (optional per-head sink in the denominator).
#include "strata/kernels/mla_latent_attn.hpp"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace strata::kernels {

#include "mla_latent_attn_base.cuh"
#include "mla_latent_attn_tc.inc"
#include "mla_latent_attn_wmma.inc"
#include "mla_latent_attn_kernels.cuh"
#include "mla_latent_attn_host.cuh"
