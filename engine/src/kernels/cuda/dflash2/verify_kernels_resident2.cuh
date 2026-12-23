// dflash2: verify_kernels_resident2
// dflash2 verify: the resident expert plan namespace (part 2) - resident_hits_plan_kernel, route_tail_renorm_kernel, resident_plan_par_kernel, wait_flag_ge_or and the copy kernels.

#pragma once

template <int NT>
__global__ void __launch_bounds__(NT) resident_hits_plan_kernel(const int32_t* __restrict__ ids, int n, int k,
                                                                const int32_t* __restrict__ res, int n_expert,
                                                                const uint8_t* cache_base,
                                                                const unsigned long long* slot_off, long long blob,
                                                                int32_t* __restrict__ pl, long long capx) {
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_excl[NT];
    __shared__ int32_t s_wsum[NW];
    const int tid = threadIdx.x;

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = ids[tid];
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        s_ids[tid] = slot >= 0 ? eid : -1;
    } else {
        s_ids[tid] = -1;
    }
    __syncthreads();

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    const bool hit = (tid < n && slot >= 0);
    if (hit) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (hit && first_j == tid);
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
    if (lane == 31) s_wsum[warp] = pref;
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
    if (hit) {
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
        int tot = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) tot += s_wsum[w];
        const int groups = tot & 0xffff;
        const int entries = tot >> 16;
        start[groups] = entries;
        start2[0] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = 0;
    }
}

template <int NT>
__global__ void __launch_bounds__(NT) route_tail_renorm_kernel(const int32_t* __restrict__ ids, float* __restrict__ w,
                                                               const int32_t* __restrict__ res, int n_tok, int k,
                                                               int n_expert, int tail_rank) {
    __shared__ int32_t s_ids[NT];
    __shared__ uint8_t s_skip[NT];
    const int tid = threadIdx.x;
    const int n = n_tok * k;

    int32_t eid = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
    } else {
        s_ids[tid] = -1;
    }
    __syncthreads();

    uint8_t sk = 0;
    if (tid < n && eid >= 0 && eid < n_expert && res[eid] < 0) {
        int min_r = k;
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                const int rj = j % k;
                if (rj < min_r) min_r = rj;
            }
        }
        if (min_r >= tail_rank) sk = 1;
    }
    s_skip[tid] = sk;
    __syncthreads();

    if (tid < n_tok) {
        float orig_sum = 0.0f;
        float kept_sum = 0.0f;
        for (int r = 0; r < k; ++r) {
            const float wr = w[tid * k + r];
            orig_sum += wr;
            if (!s_skip[tid * k + r]) kept_sum += wr;
        }
        if (kept_sum > 0.0f && kept_sum < orig_sum) {
            const float scale = orig_sum / kept_sum;
            for (int r = 0; r < k; ++r) {
                w[tid * k + r] = s_skip[tid * k + r] ? 0.0f : (w[tid * k + r] * scale);
            }
        }
    }
}
// The same plan in one block of 128 threads (n <= 128): thread i owns entry i. Groups are the distinct experts in
// order of first occurrence; group g's entries are its occurrences in increasing i - exactly the loop above
// (S26: the one-thread loop took ~44 us per call on gfx1151, 48 per window).
__global__ void resident_plan_par_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                         int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                         long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                         uint32_t ring) {
    __shared__ int32_t s_id[128];
    __shared__ int s_first[128], s_size[128];
    __shared__ int s_bad;
    const int i = threadIdx.x;
    if (i == 0) s_bad = 0;
    __syncthreads();
    int32_t e = -1;
    if (i < n) {
        e = ids[i];
        s_id[i] = e;
        if (e < 0 || e >= n_expert || res[e] < 0) s_bad = 1;
    }
    __syncthreads();
    if (s_bad) { if (i == 0) *skip = 0; return; }
    int first = i, rank = 0, size = 0;
    if (i < n) {
        for (int j = 0; j < n; ++j) {
            const bool same = s_id[j] == e;
            if (same && j < first) first = j;
            if (same && j < i) ++rank;
            size += same;
        }
    }
    if (i < n) { s_first[i] = first; s_size[i] = size; }
    __syncthreads();
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (i < n) {
        // group of entry i = the number of first occurrences before `first`; its start = their sizes' sum
        int group = 0, gstart = 0;
        for (int j = 0; j < first; ++j)
            if (s_first[j] == j) { ++group; gstart += s_size[j]; }
        if (i == first) {
            const int32_t slot = res[e];
            ptr[group] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[group] = gstart;
        }
        dst[gstart + rank] = i;
        tok[gstart + rank] = i / k;
        if (i == 0) {
            int groups = 0;
            for (int j = 0; j < n; ++j) groups += s_first[j] == j;
            start[groups] = n;
            start2[0] = n;
            counts[0] = groups;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __threadfence();
    __syncthreads();
    if (i == 0) *skip = ring;
}
__global__ void wait_flag_ge_or_kernel(const volatile uint32_t* flag, uint32_t value, const volatile uint32_t* skip) {
    if (*skip == value) return;
    while (*flag < value) strata_spin_pause();
    __threadfence_system();
}
__global__ void copy_i32_unless_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n,
                                       const uint32_t* skip, uint32_t value) {
    if (*skip == value) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
__global__ void copy_or_zero_kernel(float4* __restrict__ dst, const volatile float4* src, long long n4,
                                    const uint32_t* skip, uint32_t value) {
    const bool zero = *skip == value;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long) gridDim.x * blockDim.x)
        dst[i] = zero ? make_float4(0.f, 0.f, 0.f, 0.f) : const_cast<const float4*>(src)[i];
}
__global__ void resident_plan_pcie_fallback_kernel(uint32_t* skip, uint32_t* dev_skip_host) {
    if (skip != nullptr) *skip = 0;
    if (dev_skip_host != nullptr) {
        *(volatile uint32_t*) dev_skip_host = 0u;
        __threadfence_system();
    }
}
template <int NT>
__global__ void __launch_bounds__(NT) resident_plan_pcie_kernel(
    const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res, int n_expert,
    const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
    const unsigned long long* __restrict__ host_alias, int max_m,
    int32_t* __restrict__ pl, long long capx, long long dst2_off,
    uint32_t* skip, uint32_t ring, uint32_t* dev_skip_host) {
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_hit_excl[NT];
    __shared__ int32_t s_miss_excl[NT];
    __shared__ int32_t s_hit_wsum[NW];
    __shared__ int32_t s_miss_wsum[NW];
    __shared__ int s_bad;
    const int tid = threadIdx.x;
    if (tid == 0) s_bad = 0;
    __syncthreads();

    int32_t eid = -1;
    int32_t slot = -1;
    unsigned long long alias = 0ull;
    bool is_hit = false;
    bool is_miss = false;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
        if (eid < 0 || eid >= n_expert) {
            atomicOr(&s_bad, 1);
        } else {
            slot = res[eid];
            if (slot >= 0) {
                is_hit = true;
            } else {
                alias = host_alias[eid];
                if (alias == 0ull) atomicOr(&s_bad, 1);
                else is_miss = true;
            }
        }
    } else {
        s_ids[tid] = -1;
    }
    __syncthreads();
    if (s_bad) {
        if (tid == 0) {
            if (skip != nullptr) *skip = 0;
            if (dev_skip_host != nullptr) {
                *(volatile uint32_t*) dev_skip_host = 0u;
                __threadfence_system();
            }
        }
        return;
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
    const bool is_first = (tid < n && first_j == tid);
    const int hit_pack = (is_first && is_hit) ? ((count_same << 16) | 1) : 0;
    const int miss_pack = (is_first && is_miss) ? ((count_same << 16) | 1) : 0;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int hpref = hit_pack;
    int mpref = miss_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int hup = __shfl_up_sync(0xffffffffu, hpref, d);
        const int mup = __shfl_up_sync(0xffffffffu, mpref, d);
        if (lane >= d) { hpref += hup; mpref += mup; }
    }
    s_hit_excl[tid] = hpref - hit_pack;
    s_miss_excl[tid] = mpref - miss_pack;
    if (lane == 31) {
        s_hit_wsum[warp] = hpref;
        s_miss_wsum[warp] = mpref;
    }
    __syncthreads();

    int hit_tot_all = 0;
    int miss_tot_all = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        hit_tot_all += s_hit_wsum[w];
        miss_tot_all += s_miss_wsum[w];
    }
    const int hit_groups = hit_tot_all & 0xffff;
    const int hit_entries = hit_tot_all >> 16;
    const int miss_groups = miss_tot_all & 0xffff;
    if (miss_groups > max_m) {
        if (tid == 0) {
            if (skip != nullptr) *skip = 0;
            if (dev_skip_host != nullptr) {
                *(volatile uint32_t*) dev_skip_host = 0u;
                __threadfence_system();
            }
        }
        return;
    }

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    auto* ptr = reinterpret_cast<unsigned long long*>(pl + ptr_off);
    auto* ptr2 = ptr + capx;
    int32_t* start2 = pl + ptr_off + 4 * capx;
    auto* dst2 = reinterpret_cast<unsigned long long*>(pl + dst2_off);

    if (is_first) {
        if (is_hit) {
            int tot = s_hit_excl[tid];
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                if (w < warp) tot += s_hit_wsum[w];
            }
            const int grp_idx = tot & 0xffff;
            const int ent_start = tot >> 16;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        } else {
            int tot = s_miss_excl[tid];
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                if (w < warp) tot += s_miss_wsum[w];
            }
            const int grp_idx = tot & 0xffff;
            const int ent_start = hit_entries + (tot >> 16);
            ptr2[grp_idx] = alias;
            start2[grp_idx] = ent_start;
            dst2[grp_idx] = 0ull;   // fixed placement: staging slot only, never a VRAM cache slot
        }
    }
    if (tid < n) {
        const int fj_warp = first_j >> 5;
        int fj_tot = is_hit ? s_hit_excl[first_j] : s_miss_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < fj_warp) fj_tot += is_hit ? s_hit_wsum[w] : s_miss_wsum[w];
        }
        const int out_idx = (is_hit ? 0 : hit_entries) + (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        start[hit_groups] = hit_entries;
        start2[miss_groups] = n;
        counts[0] = hit_groups;
        counts[1] = n;
        counts[2] = miss_groups;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        if (skip != nullptr) *skip = ring;
        if (dev_skip_host != nullptr) {
            *(volatile uint32_t*) dev_skip_host = 1u;
            __threadfence_system();
        }
    }
}
