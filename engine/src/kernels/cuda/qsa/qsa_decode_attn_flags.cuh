// qsa: qsa_decode_attn - the feature-flag helpers: query_swizzle_gfx906_device, daily_attn, pre75_attn, pre75_slots_on and lane_cell_attn.

#pragma once


#if defined(STRATA_ATTN_PRE75_BUILT)
// Opt-in (STRATA_ATTN_PRE75_PIPE=1..3, default 0): 0-ULP pipelined pre75 decode attention.
// Four SASS-verified fixes over attn_chunk_pre75_body while preserving identical FP32 operands and reduction order:
//   1. Compile-time bool KV_FP8 specialization (eliminates dead E4M3 decode branch in --kv int8, REG 60..64 -> 48).
//   2. Bijective XOR swizzle on sq[G][HD] (2-way -> 1-way LDS.128) and float4-aligned spt stride (8-way -> 4-way STS.32).
//   3. One-stage register-buffered K/V load lookahead (PIPE_KV=true, KV_MODE=1, !KV_FP8) with identical ascending fold order.
//   4. Empty-chunk dead-write skip (skip_dead!=0 when attn_merge_v2_kernel bounds by n_act = ceil(width / CHUNK)).
template <bool KV_FP8>
__device__ __forceinline__ void load8_q8_pipe(const QsaAttnPools& p, long long row, int d0, float* out) {
    const int8_t* codes = p.k_q + row * HD + d0;
    const uint16_t sbits = p.k_scale[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint2 raw = *reinterpret_cast<const uint2*>(codes);
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#if defined(STRATA_KV_FP8)
    if constexpr (KV_FP8) {
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = kv_fp8_to_f32((uint8_t) c[j]) * sc;
        return;
    }
#endif
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}

template <int KV_MODE, bool KV_FP8>
__device__ __forceinline__ void load8_k_pipe(const QsaAttnPools& p, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) {
        load8_f16<false>(p, false, row, d0, out);
    } else if constexpr (KV_MODE == kKvModeBf16) {
        load8_f16<true>(p, false, row, d0, out);
    } else if constexpr (KV_MODE == 1) {
        load8_q8_pipe<KV_FP8>(p, row, d0, out);
    } else if constexpr (KV_MODE == 3) {
        load8_q8_pipe<false>(p, row, d0, out);
    } else {
        load8_q4(p, false, row, d0, out);
    }
}

template <int KV_MODE, bool KV_FP8>
__device__ __forceinline__ float load_v1_pipe(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(p.v_pool[row * HD + d]));
    } else if constexpr (KV_MODE == kKvModeBf16) {
        return kv16::read_bf16(p.v_pool[row * HD + d]);
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
#if defined(STRATA_KV_FP8)
        if constexpr (KV_FP8) return kv_fp8_to_f32((uint8_t) p.v_q[row * HD + d]) * sc;
#endif
        return (float) p.v_q[row * HD + d] * sc;
    } else {
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

template <int KV_MODE, int NC_, bool DPP_, bool KV_FP8, bool PIPE_KV>
__device__ __forceinline__ void attn_chunk_pre75_pipe_body(const float* q_, const QsaAttnPools& p,
                                                           const int32_t* ids_, const int32_t* step_,
                                                           int n_kv_heads, int page_size, float scale,
                                                           float* part_acc_, float* part_m_, float* part_l_,
                                                           int n_chunks, int cap, long long scratch_stride,
                                                           int skip_dead) {
    pdl_wait();
    pdl_trigger();
    const float* STRATA_PDL_RESTRICT_SM90 q = q_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 ids = ids_;
    const int32_t* STRATA_PDL_RESTRICT_SM90 step = step_;
    float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ float sp[G][CHUNK];
    __shared__ long long srow[CHUNK];
    constexpr int kSptStride = attn_pre75_spt_stride(G);
    static_assert(CHUNK * kSptStride <= G * HD, "padded spt must fit in sq");
    static_assert(kSptStride % 4 == 0 && kSptStride >= G, "spt stride must preserve float4 alignment");
    float (*const spt)[kSptStride] = reinterpret_cast<float (*)[kSptStride]>(&sq[0][0]);
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const int n_ids = step[kStepWidth];
#else
    const int n_ids = __ldg(step + kStepWidth);
#endif
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (!skip_dead && t < G) {
            part_m[slot * G + t] = -FLT_MAX;
            part_l[slot * G + t] = 0.0f;
        }
        return;
    }
    // Load Q into sq with bijective XOR swizzle (eliminates 2-way LDS.128 bank conflict in score loop; 0-conflict STS).
    for (int i = t; i < G * HD; i += THREADS) {
        const int d = i % HD;
        sq[i / HD][attn_pre75_sq_col(d)] = q[(size_t) (kvh * G) * HD + i];
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();

    constexpr int NC = NC_;
    constexpr int kCellsPerWarp = CHUNK / WARPS;
    static_assert(kCellsPerWarp % NC == 0, "cells per warp must divide NC");
    constexpr int kSteps = kCellsPerWarp / NC;
    const int hd = head_of_lane(lane);
    const int qflip = lane & 4;

#endif
