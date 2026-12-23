// dflash2: verify_kernels_q4_w64
// dflash2 verify: qwen4-opt - route_and_plan_256x8_w64_kernel inside its own STRATA_VERIFY_MAX_T >= 16 guard.

#pragma once

#if STRATA_VERIFY_MAX_T >= 16
// Wide-64 fused router top-8 (256 experts) + exact 64-bin O(n) descending-count LPT all-resident plan
// (n_tok in 9..64). Launched with dim3(32, 16) so threadIdx.x is always lane (0..31) matching topk_256x8_warp.
// Ordering active expert groups by descending token count schedules heavy experts in wave 0 of MoE instead of
// straggling in the tail. Clean PDL ordering: pdl_wait() before reading logits, pdl_trigger() after all writes.
template <bool FAST_MATH>
__global__ void __launch_bounds__(512) route_and_plan_256x8_w64_kernel(
    const float* logits_, int32_t* ids_, float* weights_, int n_tok,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    pdl_wait();
    const float* STRATA_PDL_RESTRICT logits = logits_;
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;
    const int32_t* STRATA_PDL_RESTRICT res = res_;
    int32_t* STRATA_PDL_RESTRICT pl = pl_;
    __shared__ int32_t s_ids[512];
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_grp_start[256];
    __shared__ int32_t s_bin_cnt[64];
    __shared__ int32_t s_bin_grp_base[64];
    __shared__ int32_t s_bin_ent_base[64];
    __shared__ int32_t s_w0_tot;
    __shared__ int32_t s_err;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid = warp * 32 + lane;
    if (tid < 256) s_cnt[tid] = 0;
    if (tid < 64) s_bin_cnt[tid] = 0;
    if (tid == 0) s_err = 0;

    for (int tk = warp; tk < n_tok; tk += 16) {
        const int32_t sel_eid = topk_256x8_warp<FAST_MATH>(logits + (size_t) tk * 256u, ids + (size_t) tk * 8u, weights + (size_t) tk * 8u);
        if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    }
    __syncthreads();

    const int n = n_tok * 8;
    int32_t eid = -1;
    int32_t rank_in_grp = 0;
    if (tid < n) {
        eid = s_ids[tid];
        const int32_t slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
        if (slot < 0) atomicExch(&s_err, 1);
        else rank_in_grp = atomicAdd(&s_cnt[eid], 1);
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        __syncthreads();
        pdl_trigger();
        return;
    }

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    // Exact 64-bin descending count sort: bin b = 64 - cnt puts cnt=64 first (b=0) and cnt=1 last (b=63).
    int my_cnt = 0;
    int my_bin = 0;
    int rank_in_bin = 0;
    if (tid < 256) {
        my_cnt = s_cnt[tid];
        if (my_cnt > 64) {
            atomicExch(&s_err, 1);
            my_cnt = 0;
        } else if (my_cnt > 0) {
            my_bin = 64 - my_cnt;
            rank_in_bin = atomicAdd(&s_bin_cnt[my_bin], 1);
        }
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        __syncthreads();
        pdl_trigger();
        return;
    }

    int b_pack = 0;
    int b_pref = 0;
    if (tid < 64) {
        const int bg = s_bin_cnt[tid];
        const int be = bg * (64 - tid);
        b_pack = (be << 16) | bg;
        b_pref = b_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, b_pref, d);
            if (lane >= d) b_pref += up;
        }
        if (tid == 31) s_w0_tot = b_pref;
    }
    __syncthreads();

    if (tid < 64) {
        if (warp == 1) b_pref += s_w0_tot;
        const int excl = b_pref - b_pack;
        s_bin_grp_base[tid] = excl & 0xffff;
        s_bin_ent_base[tid] = excl >> 16;
        if (tid == 63) {
            const int n_grp = b_pref & 0xffff;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __syncthreads();

    if (tid < 256 && my_cnt > 0) {
        const int grp_idx = s_bin_grp_base[my_bin] + rank_in_bin;
        const int ent_start = s_bin_ent_base[my_bin] + rank_in_bin * my_cnt;
        const int32_t slot = res[tid];
        s_grp_start[tid] = ent_start;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = s_grp_start[eid] + rank_in_grp;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
    __syncthreads();
    pdl_trigger();
#else
    (void) logits_; (void) ids_; (void) weights_; (void) n_tok; (void) res_; (void) cache_base;
    (void) slot_off; (void) blob; (void) pl_; (void) capx; (void) plan_err;
#endif
}
#if STRATA_VERIFY_MAX_T > 64
// Wide-128 fused router top-8 (256 experts) + exact 128-bin O(n) descending-count LPT all-resident plan
// (n_tok in 65..128, n <= 1024). Launched with dim3(32, 16) = 512 threads (each thread handles 2 entries).
template <bool FAST_MATH = false>
__global__ void __launch_bounds__(512) route_and_plan_256x8_w128_kernel(
    const float* logits_, int32_t* ids_, float* weights_, int n_tok,
    const int32_t* res_, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    pdl_wait();
    const float* STRATA_PDL_RESTRICT logits = logits_;
    int32_t* STRATA_PDL_RESTRICT ids = ids_;
    float* STRATA_PDL_RESTRICT weights = weights_;
    const int32_t* STRATA_PDL_RESTRICT res = res_;
    int32_t* STRATA_PDL_RESTRICT pl = pl_;
    __shared__ int32_t s_ids[1024];
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_grp_start[256];
    __shared__ int32_t s_bin_cnt[128];
    __shared__ int32_t s_bin_grp_base[128];
    __shared__ int32_t s_bin_ent_base[128];
    __shared__ int32_t s_wsum[4];
    __shared__ int32_t s_err;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid = warp * 32 + lane;
    if (tid < 256) s_cnt[tid] = 0;
    if (tid < 128) s_bin_cnt[tid] = 0;
    if (tid == 0) s_err = 0;

    for (int tk = warp; tk < n_tok; tk += 16) {
        const int32_t sel_eid = topk_256x8_warp<FAST_MATH>(logits + (size_t) tk * 256u, ids + (size_t) tk * 8u, weights + (size_t) tk * 8u);
        if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    }
    __syncthreads();

    const int n = n_tok * 8;
    int32_t eid0 = -1, eid1 = -1;
    int32_t rank0 = 0, rank1 = 0;
    if (tid < n) {
        eid0 = s_ids[tid];
        const int32_t slot0 = (eid0 >= 0 && eid0 < 256) ? res[eid0] : -1;
        if (slot0 < 0) atomicExch(&s_err, 1);
        else rank0 = atomicAdd(&s_cnt[eid0], 1);
    }
    if (tid + 512 < n) {
        eid1 = s_ids[tid + 512];
        const int32_t slot1 = (eid1 >= 0 && eid1 < 256) ? res[eid1] : -1;
        if (slot1 < 0) atomicExch(&s_err, 1);
        else rank1 = atomicAdd(&s_cnt[eid1], 1);
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        __syncthreads();
        pdl_trigger();
        return;
    }

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    int my_cnt = 0;
    int my_bin = 0;
    int rank_in_bin = 0;
    if (tid < 256) {
        my_cnt = s_cnt[tid];
        if (my_cnt > 128) {
            atomicExch(&s_err, 1);
            my_cnt = 0;
        } else if (my_cnt > 0) {
            my_bin = 128 - my_cnt;
            rank_in_bin = atomicAdd(&s_bin_cnt[my_bin], 1);
        }
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        __syncthreads();
        pdl_trigger();
        return;
    }

    int b_pack = 0;
    int b_pref = 0;
    if (tid < 128) {
        const int bg = s_bin_cnt[tid];
        const int be = bg * (128 - tid);
        b_pack = (be << 16) | bg;
        b_pref = b_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, b_pref, d);
            if (lane >= d) b_pref += up;
        }
        if (lane == 31) s_wsum[warp] = b_pref;
    }
    __syncthreads();

    if (tid < 128) {
        int carry = 0;
        for (int w = 0; w < warp; ++w) carry += s_wsum[w];
        b_pref += carry;
        const int excl = b_pref - b_pack;
        s_bin_grp_base[tid] = excl & 0xffff;
        s_bin_ent_base[tid] = excl >> 16;
        if (tid == 127) {
            const int n_grp = b_pref & 0xffff;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __syncthreads();

    if (tid < 256 && my_cnt > 0) {
        const int grp_idx = s_bin_grp_base[my_bin] + rank_in_bin;
        const int ent_start = s_bin_ent_base[my_bin] + rank_in_bin * my_cnt;
        const int32_t slot = res[tid];
        s_grp_start[tid] = ent_start;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = s_grp_start[eid0] + rank0;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
    if (tid + 512 < n) {
        const int idx = tid + 512;
        const int out_idx = s_grp_start[eid1] + rank1;
        dst[out_idx] = idx;
        tok[out_idx] = idx >> 3;
    }
    __syncthreads();
    pdl_trigger();
#else
    (void) logits_; (void) ids_; (void) weights_; (void) n_tok; (void) res_; (void) cache_base;
    (void) slot_off; (void) blob; (void) pl_; (void) capx; (void) plan_err;
#endif
}
#endif  // STRATA_VERIFY_MAX_T > 64
#endif  // STRATA_VERIFY_MAX_T >= 16
