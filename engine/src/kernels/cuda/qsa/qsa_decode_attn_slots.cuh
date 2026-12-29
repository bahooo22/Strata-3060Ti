// qsa: qsa_decode_attn - attn_chunk_kernel, the legacy slots structs (QsaAttnLegacySlots, QsaAttnSlotPtrs/64), unpack_attn_slot, the STRATA_ATTN_GRID_CONSTANT macro and the slots/slots64 kernels.

#pragma once

template <int KV_MODE, bool LANE_CELL = false, bool QUERY_SWIZZLE = false, bool REDUCE12 = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_kernel(const float* q, QsaAttnPools p,
                                                             const int32_t* ids,
                                                             const int32_t* step, int n_kv_heads,
                                                             int page_size, float scale, float* part_acc,
                                                             float* part_m, float* part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    attn_chunk_body<KV_MODE, LANE_CELL, QUERY_SWIZZLE, REDUCE12>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                                 part_acc, part_m, part_l, n_chunks, cap,
                                                                 scratch_stride);
}

constexpr int kLegacyAttnSlots = 8;
struct QsaAttnLegacySlots { QsaAttnPools p[kLegacyAttnSlots]; };
static_assert(sizeof(QsaAttnLegacySlots) + 256 <= 4096, "kernel parameter budget");

// Each homogeneous KV mode uses at most five pointers, including its page table.
struct QsaAttnSlotPtrs { const void* k; const void* v; const uint16_t* ks; const uint16_t* vs; const int32_t* pages; };
struct QsaAttnSlotPtrs64 { QsaAttnSlotPtrs p[kQsaAttnMaxSlots]; memory::KvFormat storage; };
static_assert(sizeof(QsaAttnSlotPtrs) == 5 * sizeof(void*), "unexpected pointer layout");
static_assert(sizeof(QsaAttnSlotPtrs64) + 256 <= 3840, "kernel parameter budget");

template <int MODE>
__device__ __forceinline__ QsaAttnPools unpack_attn_slot(const QsaAttnSlotPtrs& x, memory::KvFormat storage) {
    QsaAttnPools p{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, x.pages
#if defined(STRATA_KV_FP8)
                   , MODE == kKvModeFp8
#endif
    };
    p.storage=storage;
    if constexpr (MODE == 0 || MODE == kKvModeBf16) { p.k_pool = (const uint16_t*) x.k; p.v_pool = (const uint16_t*) x.v; }
    else if constexpr (MODE == 1 || MODE == kKvModeFp8) { p.k_q = (const int8_t*) x.k; p.v_q = (const int8_t*) x.v; p.k_scale = x.ks; p.v_scale = x.vs; }
    else if constexpr (MODE == 2) { p.k_q4 = (const uint8_t*) x.k; p.v_q4 = (const uint8_t*) x.v; }
    else { p.k_q = (const int8_t*) x.k; p.v_q4 = (const uint8_t*) x.v; p.k_scale = x.ks; }
    return p;
}
#if defined(__HIPCC__) || defined(STRATA_EXPERIMENTAL_SM60) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700)
#define STRATA_ATTN_GRID_CONSTANT const
#else
#define STRATA_ATTN_GRID_CONSTANT const __grid_constant__
#endif

// The same blocks for queries of different slots: query blockIdx.z reads its own slot's pools, everything else is
// attn_chunk_kernel's batched form (qsa_decode_attn_slots).
template <int KV_MODE, bool LANE_CELL>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_kernel(const float* q, QsaAttnLegacySlots ps,
                                                                   const int32_t* ids,
                                                                   const int32_t* step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* part_acc,
                                                                   float* part_m,
                                                                   float* part_l, int n_chunks, int cap,
                                                                   long long scratch_stride) {
    attn_chunk_body<KV_MODE, LANE_CELL, false, false>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                      part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

// CUDA graph captures the compact descriptor by value, not a borrowed host pointer.
template <int KV_MODE, bool LANE_CELL>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots64_kernel(const float* q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps,
        const int32_t* ids, const int32_t* step, int n_kv_heads, int page_size, float scale,
        float* part_acc, float* part_m, float* part_l, int n_chunks, int cap, long long stride) {
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[blockIdx.z], ps.storage);
    attn_chunk_body<KV_MODE, LANE_CELL, false, false>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                     part_acc, part_m, part_l, n_chunks, cap, stride);
}

