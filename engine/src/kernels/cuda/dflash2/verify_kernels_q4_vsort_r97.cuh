// dflash2: verify_kernels_q4_vsort_r97
// dflash2 verify: qwen4-opt R9700 - route_and_plan_256x8_vsort_r97_kernel inside its own HIP guard.

#pragma once

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && (STRATA_VERIFY_MAX_T >= 16)
// R9700 (gfx1201): 0-ULP bit-exact route_and_plan_256x8 with Physical-VRAM-Address-Sorted active expert worklist!
// vsort_mode: 1 = ascending physical VRAM slot, 2 = heavy(cnt>=4)-first then ascending slot.
__global__ void __launch_bounds__(512) route_and_plan_256x8_vsort_r97_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, volatile uint32_t* plan_err, int vsort_mode) {
    __shared__ int32_t s_ids[512];
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_grp_start[256];
    __shared__ uint32_t s_key[256];
    __shared__ int32_t s_wsum[8];
    __shared__ int32_t s_err;

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int tid  = warp * 32 + lane;
    if (tid < 256) s_cnt[tid] = 0;
    if (tid == 0) s_err = 0;

    for (int tk = warp; tk < n_tok; tk += 16) {
        const int32_t sel_eid = topk_256x8_warp(logits + (size_t) tk * 256u, ids + (size_t) tk * 8u, weights + (size_t) tk * 8u);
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
        return;
    }

    int32_t* counts = pl;
    int32_t* start  = pl + 4;
    int32_t* dst    = start + capx + 1;
    int32_t* tok    = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (tid < 256) {
        const int cnt = s_cnt[tid];
        uint32_t key = 0xFFFFFFFFu;
        if (cnt > 0) {
            const uint32_t slot = (uint32_t) res[tid];
            const uint32_t bkt = (vsort_mode == 2) ? ((cnt >= 4) ? 0u : 1u) : 0u;
            key = (bkt << 24) | ((slot & 0xFFFFu) << 8) | (uint32_t) tid;
        }
        s_key[tid] = key;
    }
    __syncthreads();

    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < 256) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const uint32_t a_k = s_key[tid];
                    const uint32_t b_k = s_key[ixj];
                    const bool asc = ((tid & k) == 0);
                    if ((a_k > b_k) == asc) {
                        s_key[tid] = b_k;
                        s_key[ixj] = a_k;
                    }
                }
            }
            __syncthreads();
        }
    }

    int pref = 0, pack = 0, eid_s = 0;
    bool active = false;
    if (tid < 256) {
        const uint32_t sk = s_key[tid];
        active = (sk != 0xFFFFFFFFu);
        eid_s = active ? (int) (sk & 0xFFu) : 0;
        const int c_val = active ? s_cnt[eid_s] : 0;
        const int g_val = active ? 1 : 0;
        pack = (c_val << 16) | g_val;
        pref = pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        if (lane == 31) s_wsum[warp] = pref;
    }
    __syncthreads();
    if (tid < 32) {
        int wp = (lane < 8) ? s_wsum[lane] : 0;
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, wp, d);
            if (lane >= d) wp += up;
        }
        if (lane < 8) s_wsum[lane] = wp;
    }
    __syncthreads();
    if (tid < 256) {
        const int w_off = (warp > 0) ? s_wsum[warp - 1] : 0;
        const int excl = (pref + w_off) - pack;
        const int ent_start = excl >> 16;
        if (active) {
            const int32_t slot = res[eid_s];
            s_grp_start[eid_s] = ent_start;
            ptr[tid] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[tid] = ent_start;
        }
        if (tid == 255) {
            const int tot_pack = pref + w_off;
            const int n_grp = tot_pack & 0xFFFF;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = s_grp_start[eid] + rank_in_grp;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
}
#endif
