// iq: iq_amd_nvfp4_fused_gud.cuh - NVFP4 fused GUD helpers

#pragma once

#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
// Opt-in 0-ULP persistent single-launch GU->SwiGLU->Q8_1->Down for NVFP4 decode (STRATA_IQ_NVFP4_FUSED_GUD=1,
// default 0, STACK:0 LOCAL:0, compatible with STRATA_IQ_NVFP4_FAST_UNPACK=1).
// Eliminates 40 GU->Down grid barriers per window using per-expert atomic completion counters and a
// completion-order ready queue. Provably deadlock-free for any grid size (all GU units are claimed and executed
// unconditionally before any CTA enters the Down phase) AND capped at max resident blocks on the device.
constexpr int kNvfp4FusedGudMaxGroups = 256;

bool iq_nvfp4_fused_gud_on() {
    const char* v = std::getenv("STRATA_IQ_NVFP4_FUSED_GUD");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

__device__ __forceinline__ unsigned gud_ld_acq_u32(const unsigned* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    const unsigned v = *reinterpret_cast<const volatile unsigned*>(p);
    __threadfence();
    return v;
#endif
}

__device__ __forceinline__ void gud_st_rel_u32(unsigned* p, unsigned v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    __threadfence();
    *reinterpret_cast<volatile unsigned*>(p) = v;
#endif
}

__device__ __forceinline__ unsigned gud_atom_add_acq_rel_u32(unsigned* p, unsigned val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(val) : "memory");
    return old;
#else
    __threadfence();
    const unsigned old = atomicAdd(p, val);
    __threadfence();
    return old;
#endif
}

template <int XB, int KITEMS_GU, bool NVFP4_FAST, int NTC>
__device__ __forceinline__ void nvfp4_fused_gud_gu_pass(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    const block_q8_1* __restrict__ sx, int t16, int i0, int i1, float (&res)[LDS_NT][64]) {
    int off[NTC];
#pragma unroll
    for (int j = 0; j < NTC; ++j) off[j] = j * XB;
    float s0[NTC], s1[NTC];
    row_dot2_80_sub16<40, NTC, true, NVFP4_FAST, KITEMS_GU>(w0, w1, sx, off, NTC, t16, s0, s1, nullptr);
    if (t16 == 0) {
#pragma unroll
        for (int j = 0; j < NTC; ++j) { res[j][i0] = s0[j]; res[j][i1] = s1[j]; }
    }
}

template <int N_EMBD, int HB, int KITEMS_DN, bool NVFP4_FAST, int NTC>
__device__ __forceinline__ void nvfp4_fused_gud_dn_pass(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ sx,
    const int32_t* __restrict__ ent_dst_c0, int r, int slane, float sd, float* __restrict__ out) {
    int off[NTC];
#pragma unroll
    for (int j = 0; j < NTC; ++j) off[j] = j * HB;
    float s[NTC];
    row_dot_20_sub8<40, NTC, true, KITEMS_DN, NVFP4_FAST>(w, sx, off, NTC, slane, s, nullptr);
    if (slane == 0) {
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            out[(size_t) ent_dst_c0[j] * N_EMBD + r] = s[j] * sd;
        }
    }
}

template <int N_EMBD, int N_FF, bool NVFP4_FAST>
__global__ void __launch_bounds__(256, 2) native_nvfp4_fused_gud_kernel(
    const unsigned long long* grp_ptr_, const int32_t* grp_start_, const int32_t* n_groups_,
    const int32_t* ent_dst_, const int32_t* ent_tok_, const block_q8_1* xq_, NativeExpertLayout L,
    block_q8_1* hq_, float* out_, unsigned* ctrl_, int cap_g) {
    static_assert((N_EMBD == 2048 && N_FF == 512) || (N_EMBD == 2560 && N_FF == 640),
                  "native_nvfp4_fused_gud_kernel: supported NVFP4 decode geometries");
    constexpr int XB = N_EMBD / 32;
    constexpr int HB = N_FF / 32;
    constexpr int N_GU_TILES = N_FF / 32;
    constexpr int N_DN_TILES = (N_EMBD + LDS_RB - 1) / LDS_RB;
    constexpr int KITEMS_GU = (N_EMBD / 64) * 2;
    constexpr int KITEMS_DN = (N_FF / 64) * 2;

    pdl_wait();
    const int tid = threadIdx.x;

    __shared__ alignas(16) int s_act[LDS_NT * XB * 9];
    __shared__ float res[LDS_NT][64];
    __shared__ int s_n_active;
    __shared__ int s_g;
    __shared__ int s_tile;
    __shared__ int s_e0;
    __shared__ int s_e1;
    __shared__ const uint8_t* s_blob;
    __shared__ float s_sc0;
    __shared__ float s_sc1;
    __shared__ int s_last_cta;

    if (tid == 0) s_n_active = min(*n_groups_, cap_g);
    __syncthreads();
    if (s_n_active <= 0) {
        pdl_trigger();
        return;
    }

    const block_q8_1* const sx = reinterpret_cast<const block_q8_1*>(s_act);

    // Phase 1: Gate/Up + SwiGLU + Q8_1 (unconditional, zero cross-CTA waits -> guarantees forward progress).
    {
        int cached_gu_g = -1;
        for (;;) {
            if (tid == 0) {
                const unsigned u = atomicAdd(&ctrl_[0], 1u);
                const unsigned n_gu = (unsigned) s_n_active * (unsigned) N_GU_TILES;
                if (u >= n_gu) {
                    s_g = -1;
                } else {
                    const int g = (int) (u / (unsigned) N_GU_TILES);
                    const int gx = (int) (u - (unsigned) g * (unsigned) N_GU_TILES);
                    const int e0 = grp_start_[g];
                    const int e1 = grp_start_[g + 1];
                    s_g = g;
                    s_tile = gx;
                    s_e0 = e0;
                    s_e1 = e1;
                    if (e0 < e1) {
                        const uint8_t* b = (const uint8_t*) grp_ptr_[g];
                        s_blob = b;
                        s_sc0 = L.tail_off ? ld_tail_f32(b, L.tail_off, 0) : 1.0f;
                        s_sc1 = L.tail_off ? ld_tail_f32(b, L.tail_off, 1) : 1.0f;
                    }
                }
            }
            __syncthreads();
            if (s_g < 0) break;

            if (s_e0 < s_e1) {
                const int e0 = s_e0;
                const int e1 = s_e1;
                const bool fit_one = (e1 - e0) <= LDS_NT;

                for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
                    const int cn = min(LDS_NT, e1 - c0);
                    if (!(fit_one && cached_gu_g == s_g)) {
                        if (c0 > e0) __syncthreads();
                        const block_q8_1* STRATA_PDL_RESTRICT xq = xq_;
                        const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
                        for (int j = 0; j < cn; ++j) {
                            const int* src = (const int*) (xq + (size_t) ent_tok[c0 + j] * XB);
                            int* dst = s_act + j * XB * 9;
                            for (int i = tid; i < XB * 9; i += 256) dst[i] = src[i];
                        }
                        __syncthreads();
                        cached_gu_g = fit_one ? s_g : -1;
                    }
                    const uint8_t* const blob = s_blob;
                    const int r0 = s_tile * 32;
                    const int sub = tid >> 4;
                    const int t16 = tid & 15;
#pragma unroll 1
                    for (int p = 0; p < 2; ++p) {
                        const int i0 = p * 16 + sub;
                        const int i1 = 32 + i0;
                        const uint8_t* w0 = blob + (size_t) (r0 + i0) * L.gu_row;
                        const uint8_t* w1 = blob + L.up_off + (size_t) (r0 + i0) * L.gu_row;
                        switch (cn) {
                            case 1: nvfp4_fused_gud_gu_pass<XB, KITEMS_GU, NVFP4_FAST, 1>(w0, w1, sx, t16, i0, i1, res); break;
                            case 2: nvfp4_fused_gud_gu_pass<XB, KITEMS_GU, NVFP4_FAST, 2>(w0, w1, sx, t16, i0, i1, res); break;
                            case 3: nvfp4_fused_gud_gu_pass<XB, KITEMS_GU, NVFP4_FAST, 3>(w0, w1, sx, t16, i0, i1, res); break;
                            default: nvfp4_fused_gud_gu_pass<XB, KITEMS_GU, NVFP4_FAST, 4>(w0, w1, sx, t16, i0, i1, res); break;
                        }
                    }
                    __syncthreads();
                    const int warp = tid >> 5;
                    if (warp < cn) {
                        const int lane = tid & 31;
                        const float gg = res[warp][lane] * s_sc0;
                        const float uu = res[warp][32 + lane] * s_sc1;
                        const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
                        const float amax = warp_max(fabsf(xi));
                        const float sum = warp_sum(xi);
                        const float d = q8_1_finite(amax / 127.0f);
                        const int8_t q = q8_1_quant(xi, d, amax);
                        block_q8_1* y = hq_ + (size_t) (c0 + warp) * HB + s_tile;
                        y->qs[lane] = q;
                        if (lane == 0) y->ds = q8_1_ds(d, sum);
                    }
                }
                __threadfence();
            }
            __syncthreads();
            // Release all hq writes of this GU tile; last GU tile for expert g publishes g into ready_grp[].
            if (tid == 0) {
                unsigned* const gu_done = ctrl_ + 4;
                unsigned* const ready_grp = ctrl_ + 4 + kNvfp4FusedGudMaxGroups;
                const unsigned prev = gud_atom_add_acq_rel_u32(&gu_done[s_g], 1u);
                if (prev == (unsigned) (N_GU_TILES - 1)) {
                    const unsigned slot = atomicAdd(&ctrl_[2], 1u);
                    gud_st_rel_u32(&ready_grp[slot], (unsigned) (s_g + 1));
                }
            }
        }
    }
    __syncthreads();

    // Phase 2: Down projection. Reached only once all n_gu GU units are already assigned to resident Phase-1 CTAs.
    {
        int cached_dn_g = -1;
        for (;;) {
            if (tid == 0) {
                const unsigned v = atomicAdd(&ctrl_[1], 1u);
                const unsigned n_dn = (unsigned) s_n_active * (unsigned) N_DN_TILES;
                if (v >= n_dn) {
                    s_g = -1;
                } else {
                    const unsigned slot = v / (unsigned) N_DN_TILES;
                    const int dx = (int) (v - slot * (unsigned) N_DN_TILES);
                    const unsigned* const ready_grp = ctrl_ + 4 + kNvfp4FusedGudMaxGroups;
                    unsigned rg_plus1 = gud_ld_acq_u32(&ready_grp[slot]);
                    while (rg_plus1 == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                        __nanosleep(32);
#endif
                        rg_plus1 = gud_ld_acq_u32(&ready_grp[slot]);
                    }
                    const int g = (int) rg_plus1 - 1;
                    const int e0 = grp_start_[g];
                    const int e1 = grp_start_[g + 1];
                    s_g = g;
                    s_tile = dx;
                    s_e0 = e0;
                    s_e1 = e1;
                    if (e0 < e1) {
                        const uint8_t* b = (const uint8_t*) grp_ptr_[g];
                        s_blob = b;
                        s_sc0 = L.tail_off ? ld_tail_f32(b, L.tail_off, 2) : 1.0f;
                    }
                }
            }
            __syncthreads();
            if (s_g < 0) break;

            if (s_e0 < s_e1) {
                const int e0 = s_e0;
                const int e1 = s_e1;
                const bool fit_one = (e1 - e0) <= LDS_NT;

                for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
                    const int cn = min(LDS_NT, e1 - c0);
                    if (!(fit_one && cached_dn_g == s_g)) {
                        if (c0 > e0) __syncthreads();
                        const int* src = (const int*) (hq_ + (size_t) c0 * HB);
                        const int words = cn * HB * 9;
                        for (int i = tid; i < words; i += 256) s_act[i] = __ldcg(src + i);
                        __syncthreads();
                        cached_dn_g = fit_one ? s_g : -1;
                    }
                    const uint8_t* const blob = s_blob;
                    const int dx = s_tile;
                    const int sub_row = tid >> 3;
                    const int slane = tid & 7;
                    const int32_t* const ent_dst_c0 = ent_dst_ + c0;
#pragma unroll 1
                    for (int p = 0; p < 2; ++p) {
                        const int r = dx * LDS_RB + p * 32 + sub_row;
                        if (r >= N_EMBD) break;
                        const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                        switch (cn) {
                            case 1: nvfp4_fused_gud_dn_pass<N_EMBD, HB, KITEMS_DN, NVFP4_FAST, 1>(w, sx, ent_dst_c0, r, slane, s_sc0, out_); break;
                            case 2: nvfp4_fused_gud_dn_pass<N_EMBD, HB, KITEMS_DN, NVFP4_FAST, 2>(w, sx, ent_dst_c0, r, slane, s_sc0, out_); break;
                            case 3: nvfp4_fused_gud_dn_pass<N_EMBD, HB, KITEMS_DN, NVFP4_FAST, 3>(w, sx, ent_dst_c0, r, slane, s_sc0, out_); break;
                            default: nvfp4_fused_gud_dn_pass<N_EMBD, HB, KITEMS_DN, NVFP4_FAST, 4>(w, sx, ent_dst_c0, r, slane, s_sc0, out_); break;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // Last exiting CTA self-resets ctrl[] for the next layer / CUDA Graph replay (zero extra memset node).
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned prev = gud_atom_add_acq_rel_u32(&ctrl_[3], 1u);
        s_last_cta = (prev == (unsigned) (gridDim.x - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (s_last_cta) {
        unsigned* const gu_done = ctrl_ + 4;
        unsigned* const ready_grp = ctrl_ + 4 + kNvfp4FusedGudMaxGroups;
        for (int i = tid; i < kNvfp4FusedGudMaxGroups; i += 256) {
            gu_done[i] = 0u;
            ready_grp[i] = 0u;
        }
        __syncthreads();
        if (tid == 0) {
            ctrl_[0] = 0u;
            ctrl_[1] = 0u;
            ctrl_[2] = 0u;
            ctrl_[3] = 0u;
        }
        __threadfence();
    }
    pdl_trigger();
}

static unsigned* iq_nvfp4_fused_gud_ctrl(cudaStream_t st) {
    static std::mutex mu;
    static unsigned* g_ctrl[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(mu);
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    dev = strata::core::scratch_slot(dev);   // STRATA_PP_TWIN: one per prompt unit
#endif
    if (g_ctrl[dev] != nullptr) return g_ctrl[dev];
    if (st != nullptr) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return nullptr;
        }
    }
    unsigned* p = nullptr;
    constexpr size_t kCtrlWords = 1024u;
    if (cudaMalloc((void**) &p, kCtrlWords * sizeof(unsigned)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (cudaMemset(p, 0, kCtrlWords * sizeof(unsigned)) != cudaSuccess || cudaStreamSynchronize(0) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(p);
        return nullptr;
    }
    g_ctrl[dev] = p;
    return p;
}

template <int N_EMBD, int N_FF, bool NVFP4_FAST>
static int iq_nvfp4_fused_gud_max_resident() {
    static std::atomic<int> cached[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    int cur = cached[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int sm_cnt = 0, occ = 0;
        const bool ok = cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                            &occ, native_nvfp4_fused_gud_kernel<N_EMBD, N_FF, NVFP4_FAST>, 256, 0) == cudaSuccess &&
                        sm_cnt > 0 && occ > 0;
        if (!ok) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = ok ? (sm_cnt * occ) : -1;
        cached[dev].store(cur, std::memory_order_release);
    }
    return cur > 0 ? cur : 0;
}

static bool iq_nvfp4_fused_gud_try(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                   const int32_t* grp_start, const int32_t* n_groups,
                                   const int32_t* ent_dst, const int32_t* ent_tok,
                                   int64_t cap_groups, int64_t cap_entries,
                                   const block_q8_1* X, block_q8_1* hq, float* out, cudaStream_t s) {
    if (!iq_nvfp4_fused_gud_on()) return false;
    if (L.gu_type != 40 || L.d_type != 40 || L.gu_nib || L.had_block != 0) return false;
    if (cap_groups <= 0 || cap_groups > kNvfp4FusedGudMaxGroups || cap_entries <= 0) return false;
    const bool is_q4l = (L.n_embd == 2048 && L.n_ff == 512);
    const bool is_fn  = (L.n_embd == 2560 && L.n_ff == 640);
    if (!is_q4l && !is_fn) return false;
    static const bool sub16_ok = [] { const char* v = std::getenv("STRATA_NVFP4_GU_SUB16"); return !v || v[0] != '0'; }();
    static const bool sub8_ok  = [] { const char* v = std::getenv("STRATA_NVFP4_DOWN_SUB8"); return !v || v[0] != '0'; }();
    if (!sub16_ok || !sub8_ok) return false;
    unsigned* ctrl = iq_nvfp4_fused_gud_ctrl(s);
    if (ctrl == nullptr) return false;
    const bool fast = iq_nvfp4_fast_unpack_on();
    auto launch_shape = [&](auto n_embd_c, auto n_ff_c, auto fast_c) -> bool {
        constexpr int NE = decltype(n_embd_c)::value;
        constexpr int NF = decltype(n_ff_c)::value;
        constexpr bool FT = decltype(fast_c)::value;
        const int max_res = iq_nvfp4_fused_gud_max_resident<NE, NF, FT>();
        if (max_res <= 0) return false;
        const int max_phase_units = (int) cap_groups * std::max(NF / 32, (NE + LDS_RB - 1) / LDS_RB);
        const int grid_x = std::max(1, std::min(max_phase_units, max_res));
        launch_pdl(native_nvfp4_fused_gud_kernel<NE, NF, FT>, dim3((unsigned) grid_x), dim3(256), 0, s,
                   grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, L, hq, out, ctrl, (int) cap_groups);
        return cudaGetLastError() == cudaSuccess;
    };
    if (is_q4l) {
        return fast ? launch_shape(std::integral_constant<int, 2048>{}, std::integral_constant<int, 512>{}, std::true_type{})
                    : launch_shape(std::integral_constant<int, 2048>{}, std::integral_constant<int, 512>{}, std::false_type{});
    }
    return fast ? launch_shape(std::integral_constant<int, 2560>{}, std::integral_constant<int, 640>{}, std::true_type{})
                : launch_shape(std::integral_constant<int, 2560>{}, std::integral_constant<int, 640>{}, std::false_type{});
}
#endif

