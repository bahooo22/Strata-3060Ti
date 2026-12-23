// q4s: part of the Q4S expert monolith: the host-side per-device tables and prefill workspace (monolith lines 1426-1731)
// q4s_prefill.cuh - part of the Q4S expert monolith: the host-side per-device tables and prefill workspace (monolith lines 1426-1731)

#pragma once


// -----------------------------------------------------------------------------
// Host-side per-device lookup tables and prefill workspace
// -----------------------------------------------------------------------------

struct Q4sDevTables {
    std::atomic<const uint32_t*> e8p{nullptr};
    std::atomic<const uint32_t*> trit{nullptr};
    std::atomic<int> cc{0};          // major * 10 + minor
    std::atomic<int> max_smem{0};    // opt-in max dynamic SMEM bytes
};

std::mutex g_init_mu;
Q4sDevTables g_dev[kMaxDevices];

bool q4s_force_exact_env() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4S_EXACT");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

void get_tables_for_current(int& dev_out, const uint32_t*& e8p_out, const uint32_t*& trit_out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const int slot = dev & (kMaxDevices - 1);
    const uint32_t* e = g_dev[slot].e8p.load(std::memory_order_acquire);
    const uint32_t* t = g_dev[slot].trit.load(std::memory_order_acquire);
    if (!e || !t) {
        q4s_init(dev);
        e = g_dev[slot].e8p.load(std::memory_order_acquire);
        t = g_dev[slot].trit.load(std::memory_order_acquire);
    }
    dev_out = dev;
    e8p_out = e;
    trit_out = t;
}

// Per-device prefill workspace (allocated lazily on first q4s_prefill_grouped call, never during graph capture).
struct Q4sPrefillWork {
    static constexpr int kRingSlots = 64;
    std::mutex mu;

    // Tile tables
    int32_t* tile_g = nullptr;
    int32_t* tile_j = nullptr;
    int32_t* code_ntiles = nullptr;  // 9 ints
    int32_t* ent_grp = nullptr;
    int tile_stride_cap = 0;
    int ent_grp_cap = 0;

    // Host-table upload ring (mapped pinned host -> device copy via kernel, zero copy-engine stall)
    uint32_t* d_rec = nullptr;
    size_t d_rec_words = 0;
    uint32_t* h_ring[kRingSlots] = {};
    uint32_t* m_ring[kRingSlots] = {};
    cudaEvent_t ev_ring[kRingSlots] = {};
    bool ev_live[kRingSlots] = {};
    size_t ring_words = 0;
    int ring_pos = 0;
    bool ring_mapped_ok = true;

    // (CUDA and HIP: the HIP WMMA tile uses the same split buffers)
    // Pre-split activation buffers for Tensor-Core GU (layer-wide) and DN (per-batch)
    __half* xh_gu = nullptr;
    __half* xl_gu = nullptr;
    float* xs_gu = nullptr;
    size_t gu_cap = 0;

    __half* xh_dn = nullptr;
    __half* xl_dn = nullptr;
    float* xs_dn = nullptr;
    size_t dn_cap = 0;

    // Cached cudaFuncSetAttribute max dynamic SMEM set per (code 1..8, dn 0..1)
    std::atomic<int> smem_set[9][2]{};
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    std::atomic<int> smem_hmma_set[9][2]{};
#endif
#if defined(STRATA_RTX30_CUDA) || defined(STRATA_USE_HIP) || defined(__HIPCC__)
    // INT8 TC / Wave32 INT8 WMMA prefill activation buffers (4x smaller than xh+xl)
    int8_t* xq_gu = nullptr;
    float* xqs_gu = nullptr;
    size_t gu_i8_cap = 0;

    int8_t* xq_dn = nullptr;
    float* xqs_dn = nullptr;
    size_t dn_i8_cap = 0;

    std::atomic<int> smem_i8_set[9][2]{};
#endif

    bool ensure_tiles(int need_stride, int need_entries) {
        if (need_stride > tile_stride_cap) {
            cudaFree(tile_g);
            cudaFree(tile_j);
            tile_g = tile_j = nullptr;
            tile_stride_cap = 0;
            const int cap = std::max(need_stride, 256);
            if (cudaMalloc(reinterpret_cast<void**>(&tile_g), sizeof(int32_t) * 9 * static_cast<size_t>(cap)) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&tile_j), sizeof(int32_t) * 9 * static_cast<size_t>(cap)) != cudaSuccess) {
                cudaFree(tile_g); cudaFree(tile_j);
                tile_g = tile_j = nullptr;
                (void) cudaGetLastError();
                return false;
            }
            tile_stride_cap = cap;
        }
        if (!code_ntiles) {
            if (cudaMalloc(reinterpret_cast<void**>(&code_ntiles), sizeof(int32_t) * 16) != cudaSuccess) {
                code_ntiles = nullptr;
                (void) cudaGetLastError();
                return false;
            }
        }
        if (need_entries > ent_grp_cap) {
            cudaFree(ent_grp);
            ent_grp = nullptr;
            ent_grp_cap = 0;
            const int cap = std::max(need_entries, 1024);
            if (cudaMalloc(reinterpret_cast<void**>(&ent_grp), sizeof(int32_t) * static_cast<size_t>(cap)) != cudaSuccess) {
                ent_grp = nullptr;
                (void) cudaGetLastError();
                return false;
            }
            ent_grp_cap = cap;
        }
        return true;
    }

    bool ensure_rec(size_t need_words) {
        if (need_words > d_rec_words) {
            cudaFree(d_rec);
            d_rec = nullptr;
            d_rec_words = 0;
            const size_t cap = std::max<size_t>(need_words, 1024);
            if (cudaMalloc(reinterpret_cast<void**>(&d_rec), cap * sizeof(uint32_t)) != cudaSuccess) {
                d_rec = nullptr;
                (void) cudaGetLastError();
                return false;
            }
            d_rec_words = cap;
        }
        if (ring_mapped_ok && need_words > ring_words) {
            for (int i = 0; i < kRingSlots; ++i) {
                if (ev_ring[i] && ev_live[i]) cudaEventSynchronize(ev_ring[i]);
                ev_live[i] = false;
                if (h_ring[i]) cudaFreeHost(h_ring[i]);
                h_ring[i] = m_ring[i] = nullptr;
            }
            ring_words = 0;
            const size_t cap = std::max<size_t>(need_words, 1024);
            bool ok = true;
            for (int i = 0; i < kRingSlots; ++i) {
                if (!ev_ring[i]) {
                    if (cudaEventCreateWithFlags(&ev_ring[i], cudaEventDisableTiming) != cudaSuccess) {
                        ok = false; break;
                    }
                }
                if (cudaHostAlloc(reinterpret_cast<void**>(&h_ring[i]), cap * sizeof(uint32_t), cudaHostAllocMapped) != cudaSuccess ||
                    cudaHostGetDevicePointer(reinterpret_cast<void**>(&m_ring[i]), h_ring[i], 0) != cudaSuccess) {
                    ok = false; break;
                }
            }
            if (!ok) {
                for (int i = 0; i < kRingSlots; ++i) {
                    if (h_ring[i]) cudaFreeHost(h_ring[i]);
                    h_ring[i] = m_ring[i] = nullptr;
                }
                (void) cudaGetLastError();
                ring_mapped_ok = false;
            } else {
                ring_words = cap;
            }
        }
        return true;
    }

    bool ensure_split_gu(size_t elems) {
        if (elems <= gu_cap && xh_gu && xl_gu && xs_gu) return true;
        cudaFree(xh_gu); cudaFree(xl_gu); cudaFree(xs_gu);
        xh_gu = xl_gu = nullptr; xs_gu = nullptr; gu_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&xh_gu), elems * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&xl_gu), elems * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&xs_gu), (elems / 64) * sizeof(float)) != cudaSuccess) {
            cudaFree(xh_gu); cudaFree(xl_gu); cudaFree(xs_gu);
            xh_gu = xl_gu = nullptr; xs_gu = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        gu_cap = elems;
        return true;
    }

    bool ensure_split_dn(size_t elems) {
        if (elems <= dn_cap && xh_dn && xl_dn && xs_dn) return true;
        cudaFree(xh_dn); cudaFree(xl_dn); cudaFree(xs_dn);
        xh_dn = xl_dn = nullptr; xs_dn = nullptr; dn_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&xh_dn), elems * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&xl_dn), elems * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&xs_dn), (elems / 64) * sizeof(float)) != cudaSuccess) {
            cudaFree(xh_dn); cudaFree(xl_dn); cudaFree(xs_dn);
            xh_dn = xl_dn = nullptr; xs_dn = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        dn_cap = elems;
        return true;
    }
#if defined(STRATA_RTX30_CUDA) || defined(STRATA_USE_HIP) || defined(__HIPCC__)

    bool ensure_i8_gu(size_t elems) {
        if (elems <= gu_i8_cap && xq_gu && xqs_gu) return true;
        cudaFree(xq_gu); cudaFree(xqs_gu);
        xq_gu = nullptr; xqs_gu = nullptr; gu_i8_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&xq_gu), elems * sizeof(int8_t)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&xqs_gu), (elems / 64) * sizeof(float)) != cudaSuccess) {
            cudaFree(xq_gu); cudaFree(xqs_gu);
            xq_gu = nullptr; xqs_gu = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        gu_i8_cap = elems;
        return true;
    }

    bool ensure_i8_dn(size_t elems) {
        if (elems <= dn_i8_cap && xq_dn && xqs_dn) return true;
        cudaFree(xq_dn); cudaFree(xqs_dn);
        xq_dn = nullptr; xqs_dn = nullptr; dn_i8_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&xq_dn), elems * sizeof(int8_t)) != cudaSuccess ||
            cudaMalloc(reinterpret_cast<void**>(&xqs_dn), (elems / 64) * sizeof(float)) != cudaSuccess) {
            cudaFree(xq_dn); cudaFree(xqs_dn);
            xq_dn = nullptr; xqs_dn = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        dn_i8_cap = elems;
        return true;
    }
#endif
};

Q4sPrefillWork g_pf_work[kMaxDevices];

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
#ifdef STRATA_RTX30_CUDA
inline bool q4s_prefill_i8_tc_enabled(int dev) {
    if (q4s_force_exact_env()) return false;
    static const int env = [] {
        const char* v = std::getenv("STRATA_Q4S_I8_TC");
        return (v && v[0]) ? (v[0] != '0' ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    const int slot = dev & (kMaxDevices - 1);
    const int cc = g_dev[slot].cc.load(std::memory_order_acquire);
    return cc >= 80;
}

inline bool q4s_dp4a_decode_enabled(int dev) {
    if (q4s_force_exact_env()) return false;
    static const int env = [] {
        const char* v = std::getenv("STRATA_Q4S_DP4A");
        return (v && v[0]) ? (v[0] != '0' ? 1 : 0) : -1;
    }();
    const int slot = dev & (kMaxDevices - 1);
    const int cc = g_dev[slot].cc.load(std::memory_order_acquire);
    if (cc < 61) return false;  // sm_60 (GP100) has no hardware __dp4a
    return env >= 0 ? (env != 0) : true;
}

template <int C, bool DN>
void launch_tc_i8_code(Q4sPrefillWork& w,
                       const unsigned long long* grp_ptr, const int32_t* grp_start,
                       int tile_stride, int max_tiles_tc,
                       const int32_t* ent_dst, const int32_t* ent_tok,
                       const int8_t* xq, const float* xs,
                       float* out, int rows, int K,
                       const uint32_t* e8p, const uint32_t* trit, cudaStream_t s) {
    const size_t smem = tc_i8_smem_bytes<C>();
    auto kern = k_q4s_tc_i8<C, DN>;
    const int need = static_cast<int>(smem);
    if (w.smem_i8_set[C][DN ? 1 : 0].load(std::memory_order_relaxed) < need) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, need);
        int cur = w.smem_i8_set[C][DN ? 1 : 0].load(std::memory_order_relaxed);
        while (cur < need && !w.smem_i8_set[C][DN ? 1 : 0].compare_exchange_weak(cur, need, std::memory_order_relaxed)) {}
    }
    const dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
    kern<<<grid, 128, smem, s>>>(
        grp_ptr, grp_start,
        w.tile_g + C * tile_stride, w.tile_j + C * tile_stride, w.code_ntiles + C,
        ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
}
#endif  // STRATA_RTX30_CUDA
inline bool q4s_hmma_4p8c_enabled(int dev) {
    if (q4s_force_exact_env()) return false;
    static const int env = [] {
        const char* v = std::getenv("STRATA_HMMA_GROUPED");
        return (v && v[0]) ? (v[0] != '0' ? 1 : 0) : -1;
    }();
    if (env == 0) return false;
    const int slot = dev & (kMaxDevices - 1);
    const int cc = g_dev[slot].cc.load(std::memory_order_acquire);
    const int max_sm = g_dev[slot].max_smem.load(std::memory_order_acquire);
    if (max_sm < static_cast<int>(hmma_grouped::smem_bytes<7>())) return false;
    if (env > 0) return cc >= 70;
    return cc == 70 || cc == 75;
}

template <int C, bool DN>
void launch_hmma_4p8c_code(Q4sPrefillWork& w,
                           const unsigned long long* grp_ptr, const int32_t* grp_start,
                           int tile_stride, int max_tiles_hmma,
                           const int32_t* ent_dst, const int32_t* ent_tok,
                           const float* x_f32, float* out, int rows, int K,
                           const uint32_t* e8p, const uint32_t* trit, cudaStream_t s) {
    const size_t smem = hmma_grouped::smem_bytes<C>();
    auto kern = hmma_grouped::k_q4s_hmma_4p8c<C, DN>;
    const int need = static_cast<int>(smem);
    if (w.smem_hmma_set[C][DN ? 1 : 0].load(std::memory_order_relaxed) < need) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, need);
        int cur = w.smem_hmma_set[C][DN ? 1 : 0].load(std::memory_order_relaxed);
        while (cur < need && !w.smem_hmma_set[C][DN ? 1 : 0].compare_exchange_weak(cur, need, std::memory_order_relaxed)) {}
    }
    const dim3 grid((rows + hmma_grouped::kBN - 1) / hmma_grouped::kBN, max_tiles_hmma);
    kern<<<grid, hmma_grouped::kNT, smem, s>>>(
        grp_ptr, grp_start,
        w.tile_g + C * tile_stride, w.tile_j + C * tile_stride, w.code_ntiles + C,
        ent_dst, ent_tok, x_f32, out, rows, K, e8p, trit);
}

template <int C, bool DN>
void launch_tc_code(Q4sPrefillWork& w, int cc,
                    const unsigned long long* grp_ptr, const int32_t* grp_start,
                    int tile_stride, int max_tiles_tc,
                    const int32_t* ent_dst, const int32_t* ent_tok,
                    const __half* xh, const __half* xl, const float* xs,
                    float* out, int rows, int K,
                    const uint32_t* e8p, const uint32_t* trit, cudaStream_t s) {
    const size_t volta_extra = (cc == 70) ? kVoltaCwBytes : 0;
    const size_t smem = tc_smem_bytes<C>(volta_extra);
    auto kern = k_q4s_tc<C, DN>;
    const int need = static_cast<int>(smem);
    if (w.smem_set[C][DN ? 1 : 0].load(std::memory_order_relaxed) < need) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, need);
        int cur = w.smem_set[C][DN ? 1 : 0].load(std::memory_order_relaxed);
        while (cur < need && !w.smem_set[C][DN ? 1 : 0].compare_exchange_weak(cur, need, std::memory_order_relaxed)) {}
    }
    const dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
    kern<<<grid, 128, smem, s>>>(
        grp_ptr, grp_start,
        w.tile_g + C * tile_stride, w.tile_j + C * tile_stride, w.code_ntiles + C,
        ent_dst, ent_tok, xh, xl, xs, out, rows, K, e8p, trit);
}
#endif

