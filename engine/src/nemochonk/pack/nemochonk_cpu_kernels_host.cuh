// pack: nemochonk_cpu_kernels_host.cuh - part 03 of the nemochonk_cpu_kernels split. CPU affinity/topology helpers, sysfs reads, mxFP4 bench
        if (!half_sb_nz.empty()) {
            for (uint32_t sb = 0; sb < n_sb; ++sb) {
                uint8_t nz0 = 0u;
                uint8_t nz1 = 0u;
                for (uint32_t t = 0; t < m_tile; ++t) {
                    if (x_rows[t][sb * 4u + 0u].d > 0.0f || x_rows[t][sb * 4u + 1u].d > 0.0f) {
                        nz0 = 1u;
                    }
                    if (x_rows[t][sb * 4u + 2u].d > 0.0f || x_rows[t][sb * 4u + 3u].d > 0.0f) {
                        nz1 = 1u;
                    }
                }
                half_sb_nz[2u * sb + 0u] = nz0;
                half_sb_nz[2u * sb + 1u] = nz1;
            }
        }
        gemm_sk_tile(
            weight_bytes,
            code_id,
            x_rows,
            half_sb_nz.empty() ? nullptr : half_sb_nz.data(),
            m_tile,
            N_out,
            K_in,
            tab,
            y_out + static_cast<size_t>(t0) * N_out,
            N_out);
    }
    return true;
}

// -----------------------------------------------------------------------------
// Linux Hybrid P-Core / E-Core Topology Detection
// -----------------------------------------------------------------------------
#if defined(__linux__)
std::vector<int> query_allowed_cpus() {
    std::vector<int> cpus;
    for (int cap = CPU_SETSIZE; cap <= 16384; cap *= 2) {
        const size_t bytes = CPU_ALLOC_SIZE(cap);
        cpu_set_t* set = CPU_ALLOC(cap);
        if (!set) {
            break;
        }
        CPU_ZERO_S(bytes, set);
        if (pthread_getaffinity_np(pthread_self(), bytes, set) == 0) {
            for (int c = 0; c < cap; ++c) {
                if (CPU_ISSET_S(c, bytes, set)) {
                    cpus.push_back(c);
                }
            }
            CPU_FREE(set);
            return cpus;
        }
        CPU_FREE(set);
    }
    const unsigned hw = std::thread::hardware_concurrency();
    for (unsigned c = 0; c < hw; ++c) {
        cpus.push_back(static_cast<int>(c));
    }
    return cpus;
}

long read_sysfs_long(const char* path) noexcept {
    std::FILE* f = std::fopen(path, "r");
    if (!f) {
        return -1;
    }
    long v = -1;
    if (std::fscanf(f, "%ld", &v) != 1) {
        v = -1;
    }
    std::fclose(f);
    return v;
}

bool read_sysfs_cpulist(const char* path, std::vector<int>& out) {
    out.clear();
    std::FILE* f = std::fopen(path, "r");
    if (!f) {
        return false;
    }
    char buf[1024]{};
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1u, f);
    std::fclose(f);
    buf[n] = '\0';
    for (const char* p = buf; *p;) {
        char* end = nullptr;
        const long lo = std::strtol(p, &end, 10);
        if (end == p) {
            break;
        }
        long hi = lo;
        if (*end == '-') {
            p  = end + 1;
            hi = std::strtol(p, &end, 10);
        }
        for (long c = lo; c <= hi && c < 4096; ++c) {
            out.push_back(static_cast<int>(c));
        }
        p = end;
        while (*p == ',' || *p == ' ' || *p == '\n' || *p == '\r') {
            ++p;
        }
    }
    return !out.empty();
}

void pin_current_thread_to_cpu(int cpu_id) noexcept {
    if (cpu_id < 0) {
        return;
    }
    const int sz = (cpu_id < CPU_SETSIZE) ? CPU_SETSIZE : (cpu_id + 1);
    const size_t bytes = CPU_ALLOC_SIZE(sz);
    cpu_set_t* set = CPU_ALLOC(sz);
    if (!set) {
        return;
    }
    CPU_ZERO_S(bytes, set);
    CPU_SET_S(cpu_id, bytes, set);
    (void)pthread_setaffinity_np(pthread_self(), bytes, set);
    CPU_FREE(set);
}
#endif

void detect_topology(HybridCpuTuningResult& res) {
#if defined(__linux__)
    const std::vector<int> allowed = query_allowed_cpus();
    struct CpuDesc {
        int  cpu        = -1;
        long pkg        = -1;
        long core       = -1;
        long cap        = -1;
        bool is_sibling = false;
        bool is_e       = false;
    };

    std::vector<int> pmu_core, pmu_atom, pmu_lowpower;
    const bool has_pmu = read_sysfs_cpulist("/sys/devices/cpu_core/cpus", pmu_core) &&
                         read_sysfs_cpulist("/sys/devices/cpu_atom/cpus", pmu_atom);
    read_sysfs_cpulist("/sys/devices/cpu_lowpower/cpus", pmu_lowpower);

    auto in_list = [](const std::vector<int>& v, int c) {
        return std::find(v.begin(), v.end(), c) != v.end();
    };

    std::vector<CpuDesc> descs;
    descs.reserve(allowed.size());
    std::vector<std::pair<long, long>> seen_phys;
    long max_cap = 0;

    for (int cpu : allowed) {
        char path[128]{};
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/online", cpu);
        const long online = read_sysfs_long(path);
        if (online == 0) {
            continue;
        }
        CpuDesc d{};
        d.cpu = cpu;
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
        d.pkg = read_sysfs_long(path);
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
        d.core = read_sysfs_long(path);
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", cpu);
        d.cap = read_sysfs_long(path);
        if (d.cap > 0) {
            max_cap = std::max(max_cap, d.cap);
        }
        if (d.pkg >= 0 && d.core >= 0) {
            const std::pair<long, long> key{d.pkg, d.core};
            if (std::find(seen_phys.begin(), seen_phys.end(), key) != seen_phys.end()) {
                d.is_sibling = true;
            } else {
                seen_phys.push_back(key);
            }
        }
        descs.push_back(d);
    }

    for (auto& d : descs) {
        if (has_pmu) {
            d.is_e = in_list(pmu_atom, d.cpu) || in_list(pmu_lowpower, d.cpu);
        } else if (max_cap > 0 && d.cap > 0) {
            d.is_e = (d.cap * 10L < max_cap * 9L);
        }
    }

    std::vector<int> p_ids;
    std::vector<int> e_ids;
    for (const auto& d : descs) {
        if (d.is_sibling) {
            continue;
        }
        if (d.is_e) {
            e_ids.push_back(d.cpu);
        } else {
            p_ids.push_back(d.cpu);
        }
    }

    if (p_ids.empty() && e_ids.empty()) {
        for (const auto& d : descs) {
            p_ids.push_back(d.cpu);
        }
    }

    res.p_cores            = static_cast<int>(p_ids.size());
    res.e_cores            = static_cast<int>(e_ids.size());
    res.is_hybrid_topology = (res.p_cores > 0 && res.e_cores > 0);

    // Reserve 1 P-core for the GPU launch / host coordinator thread when >= 2 P-cores exist
    if (p_ids.size() > 1u) {
        for (size_t i = 1u; i < p_ids.size(); ++i) {
            res.worker_core_ids.push_back(p_ids[i]);
        }
    } else if (!p_ids.empty() && e_ids.empty()) {
        res.worker_core_ids.push_back(p_ids[0]);
    }
    for (int ec : e_ids) {
        res.worker_core_ids.push_back(ec);
    }
#else
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    res.p_cores            = std::max(1, hw);
    res.e_cores            = 0;
    res.is_hybrid_topology = false;
#endif

    const int p_workers = (res.p_cores > 1) ? (res.p_cores - 1) : (res.e_cores > 0 ? 0 : 1);
    res.cand_all_e_threads  = std::max(1, p_workers + res.e_cores);
    res.cand_half_e_threads = res.is_hybrid_topology
        ? std::max(1, p_workers + (res.e_cores / 2))
        : std::max(1, res.cand_all_e_threads / 2);
}

double bench_mxfp4_4tok(
    int                  num_threads,
    const uint8_t*       w_mxfp4,
    const float*         x_in,
    uint32_t             M,
    uint32_t             N_out,
    uint32_t             K_in
) {
    constexpr int kBenchTasks = 8;
    constexpr int kIters      = 4;
    std::vector<float> y_buf(static_cast<size_t>(kBenchTasks) * M * N_out, 0.0f);

    auto run_once = [&]() {
        std::atomic<int> next_idx{0};
        std::vector<std::thread> threads;
        const int nt = std::max(1, std::min(num_threads, kBenchTasks));
        threads.reserve(static_cast<size_t>(nt));
        for (int t = 0; t < nt; ++t) {
            threads.emplace_back([&]() {
                for (;;) {
                    const int i = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= kBenchTasks) {
                        break;
                    }
                    cpu_gemm_quant(
                        w_mxfp4,
                        CODEC_MXFP4,
                        x_in,
                        y_buf.data() + static_cast<size_t>(i) * M * N_out,
                        M,
                        N_out,
                        K_in,
                        nullptr);
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
    };

    // 1 warmup pass
    run_once();

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        run_once();
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return ms / static_cast<double>(kIters);
}

} // namespace

// -----------------------------------------------------------------------------
// Public API Implementations
// -----------------------------------------------------------------------------
const char* active_cpu_simd_isa() noexcept {
#if defined(STRATA_NC_AVX512)
#if defined(__AVX512VNNI__)
    return "avx512-vnni";
#else
    return "avx512-bw";
#endif
#elif defined(STRATA_NC_AVX2)
#if defined(__AVXVNNI__)
    return "avx2-vnni";
#else
    return "avx2";
#endif
#elif defined(STRATA_NC_NEON)
#if defined(__ARM_FEATURE_DOTPROD)
    return "arm64-neon-dotprod";
#else
    return "arm64-neon";
#endif
#else
    return "scalar";
#endif
}

bool cpu_gemm_quant(
    const uint8_t* weight_bytes,
    uint8_t        code_id,
    const float*   x_in,
    float*         y_out,
    uint32_t       M,
    uint32_t       N_out,
    uint32_t       K_in,
    const uint8_t  e8p_tab[256][8]
) noexcept {
    return cpu_gemm_quant_impl(weight_bytes, code_id, x_in, y_out, M, N_out, K_in, e8p_tab, false);
}

bool cpu_moe_expert_forward(
    const uint8_t*              slab_ptr,
    const StrataExpertEntryV11& entry,
    const float*                z_in_batch,
    const uint32_t*             token_rows,
    const float*                gate_weights,
    uint32_t                    n_assigned_rows,
    uint32_t                    latent_dim,
    uint32_t                    expert_hidden_dim,
    float                       clamp_scale,
    float*                      z_out_accum,
    const uint8_t               e8p_tab[256][8]
) noexcept {
    if (n_assigned_rows == 0u) {
        return true;
    }
    if (!slab_ptr || !z_in_batch || !token_rows || !gate_weights || !z_out_accum ||
        latent_dim == 0u || expert_hidden_dim == 0u) {
        return false;
    }

    const uint64_t expected_w1 = encoded_matrix_bytes(expert_hidden_dim, latent_dim, entry.w1_code_id);
    if (expected_w1 == 0ull || entry.w2_offset < expected_w1) {
        return false;
    }

    const uint8_t (*tab)[8] = e8p_tab ? e8p_tab : default_e8p_table();

    std::vector<float> z_gathered(static_cast<size_t>(n_assigned_rows) * latent_dim);
    for (uint32_t i = 0; i < n_assigned_rows; ++i) {
        std::memcpy(
            z_gathered.data() + static_cast<size_t>(i) * latent_dim,
            z_in_batch + static_cast<size_t>(token_rows[i]) * latent_dim,
            static_cast<size_t>(latent_dim) * sizeof(float));
    }
    if (entry.w1_fwht128()) {
        fwht128_inplace(z_gathered.data(), z_gathered.size());
    }

    std::vector<float> h_buf(static_cast<size_t>(n_assigned_rows) * expert_hidden_dim);
    if (!cpu_gemm_quant_impl(
            slab_ptr,
            entry.w1_code_id,
            z_gathered.data(),
            h_buf.data(),
            n_assigned_rows,
            expert_hidden_dim,
            latent_dim,
            tab,
            false)) {
        return false;
    }

    // Clamped-ReLU^2: max(0, clamp_scale * tanh(x / clamp_scale))^2
    const bool  use_clamp = (clamp_scale > 0.0f);
    const float inv_c     = use_clamp ? (1.0f / clamp_scale) : 0.0f;
    for (float& v : h_buf) {
        const float clamped = use_clamp ? (clamp_scale * std::tanh(v * inv_c)) : v;
        const float r       = (clamped > 0.0f) ? clamped : 0.0f;
        v = r * r;
    }

    if (entry.w2_fwht128()) {
        fwht128_inplace(h_buf.data(), h_buf.size());
    }

    std::vector<float> y_buf(static_cast<size_t>(n_assigned_rows) * latent_dim);
    if (!cpu_gemm_quant_impl(
            slab_ptr + entry.w2_offset,
            entry.w2_code_id,
            h_buf.data(),
            y_buf.data(),
            n_assigned_rows,
            latent_dim,
            expert_hidden_dim,
            tab,
            true)) {
        return false;
    }

    for (uint32_t i = 0; i < n_assigned_rows; ++i) {
        const float  gw  = gate_weights[i];
        const float* src = y_buf.data() + static_cast<size_t>(i) * latent_dim;
        float*       dst = z_out_accum + static_cast<size_t>(token_rows[i]) * latent_dim;
        for (uint32_t d = 0; d < latent_dim; ++d) {
            dst[d] += gw * src[d];
        }
    }

    return true;
}

HybridCpuTuningResult auto_tune_hybrid_cpu_workers() {
    HybridCpuTuningResult res{};
    detect_topology(res);

    // Synthetic MXFP4 4-token micro-kernel benchmark
    constexpr uint32_t kM = 4u;
    constexpr uint32_t kN = 512u;
    constexpr uint32_t kK = 768u;
    std::vector<float>   w_f32(static_cast<size_t>(kN) * kK);
    std::vector<float>   x_f32(static_cast<size_t>(kM) * kK);
    std::vector<uint8_t> w_mxfp4(static_cast<size_t>(encoded_matrix_bytes(kN, kK, CODEC_MXFP4)));

    for (size_t i = 0; i < w_f32.size(); ++i) {
        w_f32[i] = static_cast<float>(static_cast<int>((i * 17u) % 13u) - 6) * 0.125f;
    }
    for (size_t i = 0; i < x_f32.size(); ++i) {
        x_f32[i] = static_cast<float>(static_cast<int>((i * 31u) % 11u) - 5) * 0.25f;
    }
    encode_matrix(w_f32.data(), kN, kK, CODEC_MXFP4, w_mxfp4.data(), nullptr);

    res.all_e_ms = bench_mxfp4_4tok(res.cand_all_e_threads, w_mxfp4.data(), x_f32.data(), kM, kN, kK);
    if (res.cand_half_e_threads != res.cand_all_e_threads) {
        res.half_e_ms = bench_mxfp4_4tok(res.cand_half_e_threads, w_mxfp4.data(), x_f32.data(), kM, kN, kK);
    } else {
        res.half_e_ms = res.all_e_ms;
    }

    // Keep all E-cores unless fewer workers win by > 2.0%
    if (res.cand_half_e_threads != res.cand_all_e_threads &&
        res.half_e_ms < res.all_e_ms * 0.98) {
        res.recommended_threads = res.cand_half_e_threads;
        res.kept_all_e_cores    = false;
    } else {
        res.recommended_threads = res.cand_all_e_threads;
        res.kept_all_e_cores    = true;
    }
    return res;
}

// -----------------------------------------------------------------------------
// CpuExpertThreadPool Implementation
