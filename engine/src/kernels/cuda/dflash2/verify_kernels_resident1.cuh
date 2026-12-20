// dflash2: verify_kernels_resident1
// dflash2 verify: the resident expert plan namespace (part 1) - the kResidentPlan constants, resident_plan_indexed_kernel (own !__HIPCC__ guard) and resident_plan_kernel.

#pragma once

// one thread per window entry: up to kVerifyNarrowT tokens x 10 routed experts (80), so 128 (#646 had 64: a window of
// 7+ tokens lost its last entries).  A window of 9..16 rows (up to 160 entries) runs the same kernel on 256 threads;
// one block size per window class, so a narrow window launches exactly the 128-thread kernel it always did.
constexpr int kResidentPlanNarrow = 128;
constexpr int kResidentPlanMax =
    (kVerifyMaxT * (int) strata::core::kCompiledGeometry.n_expert_used > 512) ? 1024
    : (kVerifyMaxT > 16 ? 512 : (kVerifyMaxT > kVerifyNarrowT ? 256 : kResidentPlanNarrow));
static_assert(kVerifyNarrowT * 10 <= kResidentPlanNarrow, "resident_plan: one thread per entry");
static_assert(kVerifyMaxT == 128 || kVerifyMaxT * (int) strata::core::kCompiledGeometry.n_expert_used <= kResidentPlanMax, "resident_plan: one thread per entry");
// the parallel scan keeps one partial sum per warp in s_wsum[NT / 32] and packs (entries << 16 | groups) in an int
static_assert(kResidentPlanMax <= 1024 && kResidentPlanMax % 32 == 0, "resident_plan: at most 32 warps");
static_assert(kResidentPlanMax < 32768, "resident_plan: the packed entry count must stay below 2^15");
#if !defined(__HIPCC__)
// Expert-indexed plan, preserving row order within each expert. The 40-word mask
// covers 1280 entries and keeps total static shared memory below 48 KiB (44,036 B).
template <bool Partial>
__global__ void __launch_bounds__(256) resident_plan_indexed_kernel(
        const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
        int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
        long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
        uint32_t ring, volatile uint32_t* plan_err, int mode) {
    __shared__ uint32_t mask[256][40];
    __shared__ int first[256], count[256], offset[256], bad;
    const int tid = threadIdx.x;
    for (int i = tid; i < 256 * 40; i += 256) mask[i / 40][i % 40] = 0;
    first[tid] = 0x7fffffff;
    if (tid == 0) bad = 0;
    __syncthreads();
    for (int i = tid; i < n; i += 256) {
        const int e = ids[i];
        const int slot = e >= 0 && e < n_expert ? res[e] : -1;
        if (slot >= 0) {
            atomicMin(&first[e], i);
            atomicOr(&mask[e][i >> 5], 1u << (i & 31));
        } else if constexpr (!Partial) atomicOr(&bad, 1);
    }
    __syncthreads();
    if constexpr (!Partial) {
        if (bad) {
            if (tid == 0 && skip) *skip = 0;
            if (tid == 0 && !skip) {
                pl[0] = pl[1] = pl[2] = 0;
                if (plan_err) { *plan_err = 1; __threadfence_system(); }
            }
            return;
        }
    }
    int c = 0;
    const int nw = (n + 31) >> 5;
    for (int w = 0; w < nw; ++w) c += __popc(mask[tid][w]);
    count[tid] = c;
    __syncthreads();
    int g = 0, off = 0;
    if (c) for (int e = 0; e < n_expert; ++e) {
        const int other = count[e];
        const bool before = other && (mode == 2 ?
            (other > c || (other == c && first[e] < first[tid])) : first[e] < first[tid]);
        if (before) { ++g; off += other; }
    }
    offset[tid] = off;
    __syncthreads();
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    auto* ptr = reinterpret_cast<unsigned long long*>(pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (c) {
        const int slot = res[tid];
        ptr[g] = (unsigned long long)(cache_base + (slot_off ? (size_t)slot_off[slot] : (size_t)slot * (size_t)blob));
        start[g] = off;
    }
    if (tid == 0) {
        int groups = 0, entries = 0;
        for (int e = 0; e < n_expert; ++e) { groups += count[e] != 0; entries += count[e]; }
        start[groups] = entries; start2[0] = entries;
        pl[0] = groups; pl[1] = entries; pl[2] = 0;
    }
    for (int i = tid; i < n; i += 256) {
        const int e = ids[i];
        if (e < 0 || e >= n_expert || res[e] < 0) continue;
        const int word = i >> 5, bit = i & 31;
        int rank = __popc(mask[e][word] & ((1u << bit) - 1u));
        for (int w = 0; w < word; ++w) rank += __popc(mask[e][w]);
        const int pos = offset[e] + rank;
        dst[pos] = i; tok[pos] = i / k;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0 && skip) *skip = ring;
}

inline int resident_plan_fast_mode() {
    const char* value = std::getenv("STRATA_RESIDENT_PLAN_FAST");
    return value && value[0] == '1' && !value[1] ? 1 : value && value[0] == '2' && !value[1] ? 2 : 0;
}
#endif
template <int NT, bool AllowPartial = false>
__global__ void __launch_bounds__(NT) resident_plan_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                     int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                     long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                     uint32_t ring, volatile uint32_t* plan_err) {
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_excl[NT];
    __shared__ int32_t s_wsum[NW];
    __shared__ int s_bad;
    const int tid = threadIdx.x;
    if (tid == 0) s_bad = 0;
    __syncthreads();

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if constexpr (!AllowPartial) {
            if (slot < 0) atomicOr(&s_bad, 1);
        }
    }
    __syncthreads();
    if constexpr (!AllowPartial) {
        if (s_bad) {
            if (tid == 0 && skip != nullptr) *skip = 0;
            if (tid == 0 && skip == nullptr) {   // #871: the all-resident graph has no host plan to fall back on
                pl[0] = 0; pl[1] = 0; pl[2] = 0;   // an empty plan: no expert runs on a stale pointer
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
            return;
        }
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (tid < n && first_j == tid && slot >= 0);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    s_excl[tid] = pref - my_pack;
    if (lane == 31) {
        s_wsum[warp] = pref;
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (tid < n && (!AllowPartial || slot >= 0)) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int groups = 0, entries = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            groups += (s_wsum[w] & 0xffff);
            entries += (s_wsum[w] >> 16);
        }
        const int final_entries = AllowPartial ? entries : n;
        start[groups] = final_entries;
        start2[0] = final_entries;
        counts[0] = groups;
        counts[1] = final_entries;
        counts[2] = 0;
        if (skip != nullptr) {
            __threadfence();
            *skip = ring;
        }
    }
}
