// ncx: ncx_main_entry.cuh - part 10 of the ncx_main split. k_vmm_fill, ncx_vmmtest and main: argv, serve, image, short commands
#if defined(STRATA_USE_HIP)
__global__ void k_vmm_fill(uint32_t* p, size_t n, uint32_t tag) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = tag ^ (uint32_t)(i * 2654435761u);
}
static int ncx_vmmtest() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const size_t bytes = 2u << 20;
    constexpr int NB = 6;
    ncx::ElasticBuf eb[NB];
    for (int i = 0; i < NB; ++i) {
        if (!eb[i].reserve(0, bytes) || !eb[i].ensure(bytes)) { std::printf("buffer %d: reserve/ensure failed\n", i); return 1; }
        std::printf("buffer %d base %p\n", i, (void*)eb[i].base());
    }
    std::printf("mapped; launching fill kernels\n");
    for (int i = 0; i < NB; ++i) k_vmm_fill<<<256, 256>>>((uint32_t*)eb[i].base(), bytes / 4, 0x1000u * (i + 1));
    CK(cudaDeviceSynchronize());
    std::printf("kernels done\n");
    int bad = 0;
    for (int i = 0; i < NB; ++i) {
        std::vector<uint32_t> h(bytes / 4);
        CK(cudaMemcpy(h.data(), eb[i].base(), bytes, cudaMemcpyDeviceToHost));
        size_t nbad = 0;
        for (size_t k = 0; k < h.size(); ++k) if (h[k] != ((0x1000u * (i + 1)) ^ (uint32_t)(k * 2654435761u))) ++nbad;
        std::printf("buffer %d: %zu of %zu words wrong after kernel fill + D2H copy\n", i, nbad, h.size());
        bad += nbad != 0;
    }
    uint32_t* pa = nullptr;
    CK(cudaMalloc(&pa, bytes));
    k_vmm_fill<<<256, 256>>>(pa, bytes / 4, 0x77u);
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> h(bytes / 4);
    CK(cudaMemcpy(h.data(), pa, bytes, cudaMemcpyDeviceToHost));
    size_t nbad = 0;
    for (size_t k = 0; k < h.size(); ++k) if (h[k] != (0x77u ^ (uint32_t)(k * 2654435761u))) ++nbad;
    std::printf("plain cudaMalloc: %zu wrong\n", nbad);
    std::printf(bad ? "VMMTEST FAIL\n" : "VMMTEST OK\n");
    return bad;
}
#endif

#include "ncx_pptest.inc"

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ncx s5check|run|golden|dumptaps --model PACK ...\n"); return 1; }
    {   // host wake-up policy of the per-layer router sync (NCX_SCHED=auto|spin|yield|block; spin measured no faster on the 3090 box)
        const char* sv = std::getenv("NCX_SCHED");
        const std::string sm = sv ? sv : "auto";
        unsigned fl = cudaDeviceScheduleAuto;
        if (sm == "spin") fl = cudaDeviceScheduleSpin; else if (sm == "yield") fl = cudaDeviceScheduleYield; else if (sm == "block") fl = cudaDeviceScheduleBlockingSync;
        cudaSetDeviceFlags(fl);
    }
    int cpu_experts_arg = -1, prefix_cache_arg = 1, max_ckpts_arg = 12;
    int conv_cache_mib_arg = -1, conv_cache_slots_arg = 12, conv_cache_min_tokens_arg = 1024;  // P09: -1 = auto (40% of free RAM up to 8 GiB, smaller on UMA); --conversation-cache-mib 0 disables
    std::string predict_arg;
    int spec_arg = -1;
    bool no_mtp_arg = false, no_look_arg = false, no_pred_arg = false;
    // strata-nemochonk compatible entry points: --version, --info FILE [--kv], --serve (flags in any order)
    if (std::string(argv[1]) == "--version" || std::string(argv[1]) == "-v") {
#if defined(STRATA_USE_HIP)
        std::printf("strata-nemochonk %s (ncx runtime, NemoChonk .strata v3.1, HIP)\n", NCX_VERSION);
#else
        std::printf("strata-nemochonk %s (ncx runtime, NemoChonk .strata v3.1, CUDA)\n", NCX_VERSION);
#endif
        return 0;
    }
    int arg_start = 2;
    std::string cmd = argv[1];
    if (cmd.rfind("--", 0) == 0) {
        arg_start = 1;
        cmd = "";
        for (int i = 1; i < argc; ++i) {
            if (std::string(argv[i]) == "--serve") cmd = "serve";
            else if (std::string(argv[i]) == "--info" && cmd.empty()) cmd = "info";
        }
        if (cmd.empty()) { std::fprintf(stderr, "ncx: no command (use serve / --serve, --info FILE, --version)\n"); return 1; }
    }
    if (cmd == "pptest") return cmd_pptest();  // sp-pp-trunk: INT8 MMA trunk prefill GEMM unit test (no model)
    if (cmd == "gbench") return ncx::gemv_bench_main();  // trunk GEMV microbench (no model)
#if defined(STRATA_USE_HIP)
    if (cmd == "vmmtest") return ncx_vmmtest();  // elastic KV buffers: independence + kernel write / read-back
#endif
    std::string model, ids_s, prompts, out, taps, teacher_dir, dmtp_path, vision_pack, vision_mode = "auto", image_path, ids_file, gpu_ids_arg;
    bool info_kv = false;
    bool vision_gpu = false;
    bool kv_arg_set = false;
    NcKvType kv_arg = NcKvType::BF16;
    int gpus_arg = -1;
    int gen = 0, max_prompts = 1 << 30, ctx = 8192, tmax = -1, first = 0;
    int kv_resident_cli = -1, kv_grow_cli = -1;
    bool tmax_arg_set = false;
    double vram_cap = 0, ram_gib_arg = -1, plan_total = 0, vram_cap1 = 0, peer_share0_arg = -1;
    int peer_dev_arg = -1;
    bool peer_staged_arg = false;
    const char* pool_env = std::getenv("NCX_PEER_POOL");
    bool peer_pool_arg = pool_env && std::strcmp(pool_env, "1") == 0;
    for (int i = arg_start; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
        if (a == "--model" || a == "--info") model = nx();
        else if (a == "--kv") {
            NcKvType parsed = NcKvType::BF16;
            if (i + 1 < argc && parse_kv_type_str(argv[i + 1], parsed)) {
                kv_arg = parsed;
                kv_arg_set = true;
                ++i;
            } else {
                info_kv = true;
            }
        }
        else if (a == "--gpus") gpus_arg = std::atoi(nx().c_str());
        else if (a == "--gpu-ids") gpu_ids_arg = nx();
        else if (a == "--ids") ids_s = nx();
        else if (a == "--gen") gen = std::atoi(nx().c_str());
        else if (a == "--prompts") prompts = nx();
        else if (a == "--out") out = nx();
        else if (a == "--teacher-dir") teacher_dir = nx();
        else if (a == "--dmtp5") dmtp_path = nx();
        else if (a == "--cpu-experts") cpu_experts_arg = std::atoi(nx().c_str());
        else if (a == "--prefix-cache") prefix_cache_arg = std::atoi(nx().c_str());
        else if (a == "--max-ckpts") max_ckpts_arg = std::atoi(nx().c_str());
        else if (a == "--conversation-cache-mib") conv_cache_mib_arg = std::atoi(nx().c_str());
        else if (a == "--conversation-cache-slots") conv_cache_slots_arg = std::atoi(nx().c_str());
        else if (a == "--conversation-cache-min-tokens") conv_cache_min_tokens_arg = std::atoi(nx().c_str());
        else if (a == "--vision") vision_pack = nx();
        else if (a == "--vision-mode") vision_mode = nx();
        else if (a == "--image") image_path = nx();
        else if (a == "--ids-file") ids_file = nx();
        else if (a == "--taps") taps = nx();
        else if (a == "--max-prompts") max_prompts = std::atoi(nx().c_str());
        else if (a == "--first-prompt") first = std::atoi(nx().c_str());
        else if (a == "--ctx") ctx = std::atoi(nx().c_str());
        else if (a == "--kv-resident") kv_resident_cli = std::atoi(nx().c_str());
        else if (a == "--kv-grow") kv_grow_cli = 1;
        else if (a == "--no-kv-grow") kv_grow_cli = 0;
        else if (a == "--tmax") { tmax = std::atoi(nx().c_str()); tmax_arg_set = true; }
        else if (a == "--vram-gib") vram_cap = std::atof(nx().c_str());
        else if (a == "--gpu-total-gib") plan_total = std::atof(nx().c_str());
        else if (a == "--ram-gib") ram_gib_arg = std::atof(nx().c_str());
        else if (a == "--vram-reserve-mib") g_vram_reserve_mib = std::atof(nx().c_str());
        else if (a == "--vram-reserve") g_vram_reserve_mib = std::atof(nx().c_str()) * 1024.0;
        else if (a == "--predict") predict_arg = nx();
        else if (a == "--spec") spec_arg = std::atoi(nx().c_str());
        else if (a == "--no-mtp") no_mtp_arg = true;
        else if (a == "--no-look") no_look_arg = true;
        else if (a == "--no-pred") no_pred_arg = true;
        else if (a == "--peer-device") peer_dev_arg = std::atoi(nx().c_str());
        else if (a == "--peer-auto") peer_dev_arg = -2;
        else if (a == "--peer-pool") peer_pool_arg = true;
        else if (a == "--peer-staged") peer_staged_arg = true;
        else if (a == "--peer-share0") peer_share0_arg = std::atof(nx().c_str());
        else if (a == "--vram-gib1") vram_cap1 = std::atof(nx().c_str());
    }
    if (!gpu_ids_arg.empty() || gpus_arg > 0) {
        std::vector<int> req_ids = gpu_ids_arg.empty() ? std::vector<int>{} : parse_ids(gpu_ids_arg);
        const int req_n = std::max(gpus_arg, (int)req_ids.size());
        if (req_n > 2) {
            std::fprintf(stderr,
                         "[ncx] error: --gpus %d / --gpu-ids '%s' requests %d GPUs, but the ncx runtime supports 1-2 GPUs "
                         "(--peer-auto / --peer-device / --peer-pool). Select 1-2 GPUs via CUDA_VISIBLE_DEVICES and --peer-auto.\n",
                         gpus_arg, gpu_ids_arg.c_str(), req_n);
            return 2;
        }
        if (req_n == 2 && peer_dev_arg == -1) {
            if (req_ids.size() == 2 && req_ids[0] == 0) peer_dev_arg = req_ids[1];
            else {
                peer_dev_arg = -2;
                if (!req_ids.empty() && req_ids[0] != 0)
                    std::fprintf(stderr, "[ncx] note: --gpu-ids '%s' mapped to --peer-auto (set CUDA_VISIBLE_DEVICES=%s to pin lead GPU order)\n",
                                 gpu_ids_arg.c_str(), gpu_ids_arg.c_str());
            }
        }
    }
    if (peer_dev_arg == -2) {  // --peer-auto: the next visible CUDA device (the primary is the first one CUDA lists = the fastest)
        int nd = 0;
        cudaGetDeviceCount(&nd);
        peer_dev_arg = nd >= 2 ? 1 : -1;
    }
    if (tmax <= 0) {
        ncx::ArchInfo ai0;
        tmax = 512;
        if (cudaSetDevice(0) == cudaSuccess && ncx::detect_arch(0, ai0)) { ncx::ArchConfig ac0 = ncx::arch_table(ai0.cls); ncx::arch_vram_rules(ac0, ai0, vram_cap); ncx::arch_apply_env(ac0); tmax = ac0.default_tmax; const double eff_v = vram_cap > 0 ? std::min((double)ai0.vram_bytes / 1073741824.0, vram_cap) : (double)ai0.vram_bytes / 1073741824.0; if (!std::getenv("NCX_TMAX") && eff_v < 10.0) tmax = std::min(tmax, 512); }  // a big prefill chunk costs scratch VRAM: cards under 10 GiB keep 512 at most (nc-vast: 5080 15.5 GiB prefill 402 -> 430 tok/s at 1024, decode unchanged)
    }
    if (cmd == "s5check") return cmd_s5check(model);
    if (cmd == "info") return cmd_info(model, info_kv);
    if (cmd == "plan") {
        Engine pe;
        std::string err;
        if (!pe.pack.open(model, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        pe.max_ctx = ctx;
        pe.Tmax = tmax;
        pe.want_golden = (taps == "golden");
        pe.want_hist = spec_arg > 0 || !dmtp_path.empty();  // DMTP loads history even with --spec 0; a plain dry-run stays unchanged
        if (!dmtp_path.empty()) {
            const double p_bud = vram_cap > 0 ? std::min(plan_total > 0 ? plan_total : 94.97, vram_cap) : (plan_total > 0 ? plan_total : 94.97);
            pe.mtp_gib_plan = mtp_plan_gib(p_bud, dmtp_path);  // excludes GDP rollback history (counted in want_hist)
        }
        Engine::Plan p = pe.plan(plan_total > 0 ? plan_total : 94.97, vram_cap);
        std::printf("{\"context_gib\":%.3f,\"trunk_gib\":%.3f,\"state_gib\":%.3f,\"kv_max_gib\":%.3f,\"kv_elastic\":%s,\"scratch_gib\":%.3f,\"experts_gib\":%.3f,\"expert_mode\":\"%s\",\"pool_slots\":%d,\"planned_start_vram_gib\":%.3f,\"budget_gib\":%.2f}\n",
                    p.ctx_gib, p.trunk, p.state, p.kv_max, p.elastic_kv ? "true" : "false", p.scratch, p.experts, p.full ? "full" : "pool", p.nslots, p.total, p.budget);
        return 0;
    }
    Engine e;
    e.kv_resident_arg = kv_resident_cli;
    e.kv_grow_arg = kv_grow_cli;
    if (kv_arg_set) {
        e.kv_type = kv_arg;
        e.kv_pinned = true;
        e.kv_source = "from --kv";
    }
    e.taps_dir = taps;
    e.cpu_threads = cpu_experts_arg;
    e.prof = std::getenv("NCX_PROF") != nullptr;
    g_prof_engine = &e;
    if (e.prof) ncx::g_probe = [](const char* t) { g_prof_engine->pmark(t); };
#if defined(STRATA_USE_HIP) && defined(_WIN32)
    // Windows APU (Strix Halo / 890M): the GPU memory is system memory. A VRAM cap below what the pack needs sent the engine into POOL mode there and the first pool copy
    // failed ("unspecified launch failure", --vram-gib 30 on a 36 GiB pack); the engine takes the whole UMA budget instead (NCX_UMA_CAP=1 keeps the cap).
    if (vram_cap > 0 && !std::getenv("NCX_UMA_CAP")) {
        ncx::ArchInfo uai;
        if (ncx::detect_arch(0, uai) && uai.integrated) { std::fprintf(stderr, "[ncx] integrated GPU (unified memory): --vram-gib %.1f ignored (NCX_UMA_CAP=1 keeps it)\n", vram_cap); vram_cap = 0; }
    }
#endif
    e.vram_cap_gib = vram_cap;
    e.peer_dev = (cmd == "plan" ? -1 : peer_dev_arg);
    e.peer_staged = peer_staged_arg;
    e.peer_pool = e.peer_dev >= 0 && peer_pool_arg;
    e.peer_share0 = peer_share0_arg;
    e.vram_cap1_gib = vram_cap1;
    e.ram_gib = ram_gib_arg;
    e.want_golden = (cmd == "golden");
    if (cmd == "image" && (vision_pack.empty() || image_path.empty() || ids_file.empty())) {
        std::fprintf(stderr, "image needs --vision, --image, --ids-file\n");
        return 1;
    }
    e.want_hist = (cmd == "serve" && spec_arg != 0) || cmd == "spec2" || !dmtp_path.empty();  // load_dmtp allocates history even with --spec 0
    NcxVision vision_enc;
    double vision_load_s = 0;
    {
        // Universal ALL-GPU Dynamic Elastic Vision (v0.2.47+):
        // Trunk + Drafter + Hot Experts get 100% of VRAM first (0.00 GiB reserved for Vision -> fixes #12150).
        // When --vision-mode is auto/gpu, prepare the pack with 0 idle VRAM and decide Warm-Keep vs on-demand
        // elastic GPU after e.load() + load_dmtp() finish. --vision-mode cpu loads CPU vision capped at 70% threads.
        CK(cudaSetDevice(0));
        std::string vwhy;
        vision_gpu = ncx_vision_pick_gpu(vision_mode, 0, &vwhy);
        if (!vision_pack.empty() && (cmd == "serve" || cmd == "image")) {
            std::string verr;
            if (vision_gpu) {
                if (!vision_enc.prepare_ondemand(vision_pack, true, verr)) {
                    std::fprintf(stderr, "vision prepare: %s\n", verr.c_str());
                    return 1;
                }
                e.vision_ondemand_gpu = true;
                e.vision_loaded_gpu = false;
                e.vision_gib_plan = 0.0;
                if (cmd == "serve")
                    std::fprintf(stderr, "[ncx] vision encoder: %s (0.00 GiB idle VRAM, lazy elastic load)\n", vwhy.c_str());
            } else {
                const double tl = now_s();
                if (!vision_enc.load(vision_pack, false, verr)) {
                    std::fprintf(stderr, "vision load: %s\n", verr.c_str());
                    return 1;
                }
                vision_load_s = now_s() - tl;
                e.vision_loaded_cpu = true;
                e.vision_gib_plan = 0.0;
                if (cmd == "serve")
                    std::fprintf(stderr, "[ncx] vision encoder on CPU (70%% cap): VRAM 0.00 GiB, RAM %.2f GiB (%.1fs)\n",
                                 vision_enc.ram_bytes() / 1073741824.0, vision_load_s);
            }
        }
    }
    if (!dmtp_path.empty()) {
        size_t fb_m = 0, tb_m = 0;
        ncx_mem_info(&fb_m, &tb_m);
        const double m_bud = (vram_cap > 0 ? std::min(vram_cap, tb_m / 1073741824.0) : tb_m / 1073741824.0);
        // Adaptive MTP: all-512 (~1.07 GiB) on >=22 GiB cards; Hot-64 (~0.36 GiB) on <=16 GiB cards.
        // GDP verify-window history (~9 MiB ver_fused) is reserved separately via want_hist / history_reserve.
        e.mtp_gib_plan = mtp_plan_gib(m_bud, dmtp_path);
    }
    if (cmd == "longctx") {
        // Reserve decode headroom when a requested checkpoint size equals --ctx (e.g. --ids 524288,1048576 --ctx 1048576 --gen 32).
        const int gen_need = gen > 0 ? gen : 32;
        int ctx_need = ctx;
        for (int sz : parse_ids(ids_s.empty() ? "131072" : ids_s))
            if (sz <= ctx && sz + gen_need > ctx_need) ctx_need = sz + gen_need;
        ctx = ctx_need;
    }
    e.tmax_explicit = tmax_arg_set;
    if (!e.load(model, ctx, tmax)) return 1;
    tmax = e.Tmax;  // propagate any tight-VRAM long-context Tmax clamp (e.g., 512 -> 256 at 128K, #11238)
    if (!dmtp_path.empty() && !e.load_dmtp(dmtp_path)) {
        std::fprintf(stderr, "[ncx] WARNING: drafter failed to load (%s); continuing without speculative drafting\n", dmtp_path.c_str());
        e.mtp.loaded = false;
        e.mtp.pack.close();
    }
    if (!vision_pack.empty() && vision_enc.is_ondemand_gpu() && (cmd == "serve" || cmd == "image")) {
        size_t fb_v = 0, tb_v = 0;
        ncx_mem_info(&fb_v, &tb_v);
        const size_t warm_thresh = vision_enc.estimated_weight_bytes() + (1ull << 30);
        // Auto Warm-Keep ONLY when 100% of experts already fit in VRAM AND >= ViT + 1 GiB remains free.
        if (e.tier.full && fb_v >= warm_thresh) {
            std::string verr;
            const double tl = now_s();
            if (vision_enc.ensure_gpu_loaded(verr)) {
                vision_load_s = now_s() - tl;
                vision_enc.set_warm_keep(true);
                e.vision_loaded_gpu = true;
                std::fprintf(stderr, "[ncx] vision encoder: GPU Warm-Keep (100%% experts resident, %.2f GiB free; VRAM %.2f GiB, %.1fs)\n",
                             fb_v / 1073741824.0, vision_enc.vram_bytes() / 1073741824.0, vision_load_s);
            } else {
                std::fprintf(stderr, "[ncx] vision encoder: Dynamic Elastic GPU on-demand (Warm-Keep skipped: %s; 0.00 GiB idle VRAM)\n", verr.c_str());
            }
        } else {
            std::fprintf(stderr, "[ncx] vision encoder: Dynamic Elastic GPU on-demand (0.00 GiB idle VRAM, %.2f GiB free, pool_elastic=%d; CPU fallback cap 70%%)\n",
                         fb_v / 1073741824.0, e.pool_elastic ? 1 : 0);
        }
    }
    if (cmd == "serve") {
        // greedy requests are decoded speculatively (draft from the request's predicted output and the history) when expected hit mass in VRAM reaches 40% (below that the CPU experts matter more and are kept); --spec 0|1 overrides.
        // In --peer-pool mode GPU0's local hot pool determines synchronous verify misses, so gate auto spec on local expected-hit coverage (#10765).
        const double covered = e.tier.full ? 1.0 : (double)(e.tier.nslots - e.tier.nscratch + e.peer_expert_count) / (double)std::max<size_t>(1, e.pack.experts.size());
        const size_t local_total = e.pack.experts.size() > (size_t)e.peer_expert_count ? (e.pack.experts.size() - (size_t)e.peer_expert_count) : 1;
        const double local_covered = e.tier.full ? 1.0 : (double)e.tier.nhot / (double)local_total;
        double covered_hit = covered;
        double local_covered_hit = local_covered;
        if (!e.tier.full) {
            double tot_p = 0.0, res_p = 0.0, loc_tot_p = 0.0, loc_res_p = 0.0;
            for (size_t g = 0; g < e.pack.experts.size(); ++g) {
                const double p = e.pack.experts[g].p_hit > 0.f ? (double)e.pack.experts[g].p_hit : 0.0;
                tot_p += p;
                const bool on_peer = e.peer_pool && g < e.peer_own1.size() && e.peer_own1[g] != 0;
                const bool in_vram = (g < e.tier.res.size() && e.tier.res[g] >= 0 && e.tier.res[g] < e.tier.nhot);
                if (on_peer || in_vram) res_p += p;
                if (!on_peer) {
                    loc_tot_p += p;
                    if (in_vram) loc_res_p += p;
                }
            }
            if (tot_p > 0.0) covered_hit = res_p / tot_p;
            if (loc_tot_p > 0.0) local_covered_hit = loc_res_p / loc_tot_p;
        }
        g_serve_spec = spec_arg >= 0 ? spec_arg : (e.peer_pool ? (local_covered_hit >= 0.40 ? 1 : 0) : ((covered_hit >= 0.40 || (!e.cpool && e.acfg.spec_mtp)) ? 1 : 0));
        if (g_serve_spec) gdp_hist_setup(e);
        if (conv_cache_mib_arg < 0) {
            // P09: auto RAM conversation cache (matching core/conversation_memory.hpp:140-148: 40% of free RAM up to 8 GiB, smaller on UMA, off below 1 GiB).
            ncx_trim_working_set();
            const double avail_b = ncx_host_avail_bytes();
            const int64_t avail_mib = (int64_t)(avail_b / 1048576.0);
            const int64_t floor_mib = (e.arch.integrated ? 4096 : 2048) + (e.vision_loaded_cpu ? 2048 : 0);
            const int64_t usable = avail_mib - floor_mib;
            int64_t mib = 0;
            if (usable > 0) {
                mib = e.arch.integrated ? std::min<int64_t>(usable / 5, 4096) : std::min<int64_t>(usable * 2 / 5, 8192);
                mib -= mib % 256;
                if (mib < 1024) mib = 0;
            }
            conv_cache_mib_arg = (int)mib;
            if (conv_cache_mib_arg > 0)
                std::fprintf(stderr, "[ncx] serve: auto conversation cache = %d MiB (free RAM %.1f GiB%s)\n",
                             conv_cache_mib_arg, avail_b / 1073741824.0, e.arch.integrated ? ", UMA" : "");
        }
        std::fprintf(stderr, "[ncx] serve: speculative decode %s (experts in VRAM %.0f%%, expected hit mass %.0f%%)\n", g_serve_spec ? "on" : "off", 100.0 * covered, 100.0 * covered_hit);
        return run_serve_ncx(e, tmax, prefix_cache_arg != 0, max_ckpts_arg, vision_pack.empty() ? nullptr : &vision_enc,
                             conv_cache_mib_arg, conv_cache_slots_arg, conv_cache_min_tokens_arg);
    }
    if (cmd == "image") {
        // image --vision VPACK [--vision-mode auto|gpu|cpu] --image PATH --ids-file F (prompt ids with the [IMG]=10 placeholders) --gen N
        std::ifstream f(ids_file);
        std::stringstream ss;
        ss << f.rdbuf();
        std::vector<int> ids = parse_ids(ss.str());
        std::string err;
        std::vector<float> chw;
        int ih = 0, iw = 0;
        if (!ncx_load_image_rgb(image_path, 0, 0, chw, &ih, &iw)) { std::fprintf(stderr, "cannot read image %s\n", image_path.c_str()); return 1; }
        int gh = 0, gw = 0;
        double te = now_s();
        size_t vis_vram_peak = 0;
        {
            Engine::VisionElasticScope vscope(e, vision_enc);
            if (!e.encode_image_elastic(vision_enc, chw.data(), ih, iw, e.img_emb, gh, gw, err, {}, &vscope)) {
                std::fprintf(stderr, "vision encode: %s\n", err.c_str());
                return 1;
            }
            vis_vram_peak = std::max(vscope.peak_vram_bytes, vision_enc.vram_bytes());
            vscope.release();
        }
        size_t n10 = 0;
        for (int t : ids) n10 += (t == 10);
        std::fprintf(stderr, "[ncx] vision %s: image %dx%d -> %dx%d merged grid = %d tokens in %.3fs (load %.1fs); vision VRAM %.2f GiB (peak %.2f GiB) RAM %.2f GiB; prompt has %zu [IMG] tokens\n",
                     vision_enc.on_gpu() ? "GPU" : "CPU", ih, iw, gh, gw, gh * gw, now_s() - te, vision_load_s, vision_enc.vram_bytes() / 1073741824.0, vis_vram_peak / 1073741824.0, vision_enc.ram_bytes() / 1073741824.0, n10);
        if (n10 != (size_t)gh * gw) { std::fprintf(stderr, "prompt [IMG] count %zu != %d image tokens\n", n10, gh * gw); return 1; }
        e.img_count = (size_t)gh * gw;
        e.img_next = 0;
        e.img_active = true;
        e.reset();
        const int img_chunk = std::max(1, e.Tmax);
        double t0 = now_s();
        for (size_t o = 0; o < ids.size(); o += (size_t)img_chunk) {
            int T = (int)std::min<size_t>((size_t)img_chunk, ids.size() - o);
            e.forward(ids.data() + o, T);
            if (o + T == ids.size()) e.logits(T - 1, 1);
        }
        e.img_active = false;
        int last = e.argmax_row0();
        std::printf("prefill %zu tokens %.3fs\nIMGGEN:", ids.size(), now_s() - t0);
        for (int g = 0; g < gen; ++g) {
            std::printf(" %d", last);
            if (last == 2) break;
            e.forward(&last, 1);
            e.logits(0, 1);
            last = e.argmax_row0();
        }
        std::printf("\n");
        std::fflush(stdout);
        std::fflush(stderr);
        return 0;
    }
    if (cmd == "tkbench") return cmd_tkbench(e);
    if (cmd == "ident") return cmd_ident(e, prompts, first, gen > 0 ? gen : 4);
    if (cmd == "tprof") return cmd_tprof(e, prompts, gen > 0 ? gen : 1);
#if defined(STRATA_USE_HIP)
    if (cmd == "colw2bench") {
        // Real-weight HIP P24 column-ordered W2 zero-skip kernel A/B & bit-exact parity benchmark.
        // Tests every unique (c1, c2) GGUF MoE layer on T=1, 2, 4, 8 with realistic ~87.5% sparse W1 activations.
        if (!e.pack.is_gguf) { std::fprintf(stderr, "colw2bench requires a GGUF model\n"); return 1; }
        std::vector<int> uniq_layers;
        std::vector<std::pair<int, int>> seen;
        const int n_moe = (int)e.pack.moe_ids.size();
        for (int ms = 0; ms < n_moe; ++ms) {
            const auto& x0 = e.pack.expert(ms, 0);
            if (ncx::hip_colw2_expert_bytes(x0.c2) == 0) continue;
            std::pair<int, int> key{x0.c1, x0.c2};
            if (std::find(seen.begin(), seen.end(), key) == seen.end()) {
                seen.push_back(key);
                uniq_layers.push_back(ms);
            }
        }
        std::printf("COLW2BENCH model=%s arch=%s unique_layer_types=%zu\n", e.pack.path.c_str(), e.arch.name.c_str(), uniq_layers.size());
        for (int ms : uniq_layers) {
            const auto& x0 = e.pack.expert(ms, 0);
            const size_t col_eb = ncx::hip_colw2_expert_bytes(x0.c2);
            const int NUSE = 256;  // 256 distinct experts (~320-410 MB > L3 cache!) for cold-VRAM timing
            size_t raw_tot = 0;
            std::vector<size_t> offs(NUSE);
            for (int ex = 0; ex < NUSE; ++ex) {
                offs[ex] = raw_tot;
                raw_tot += (e.pack.expert(ms, ex).bytes + 255u) & ~size_t{255};
            }
            uint8_t* d_raw = nullptr;
            uint8_t* d_col = nullptr;
            ncx::ExpDesc* d_tab = nullptr;
            const uint8_t** d_cptrs = nullptr;
            CK(cudaMalloc(&d_raw, raw_tot));
            CK(cudaMalloc(&d_col, (size_t)NUSE * col_eb));
            CK(cudaMalloc(&d_tab, (size_t)NEXP * sizeof(ncx::ExpDesc)));
            CK(cudaMalloc(&d_cptrs, (size_t)NEXP * sizeof(const uint8_t*)));
            std::vector<ncx::ExpDesc> h_tab((size_t)NEXP, ncx::ExpDesc{nullptr, 0, 0, 0, 0});
            std::vector<const uint8_t*> h_cptrs((size_t)NEXP, nullptr);
            std::vector<uint8_t> hb;
            for (int ex = 0; ex < NUSE; ++ex) {
                const auto& x = e.pack.expert(ms, ex);
                hb.resize(x.bytes);
                if (!e.pack.pread_expert(x, hb.data())) { std::fprintf(stderr, "colw2bench read failed\n"); return 1; }
                CK(cudaMemcpy(d_raw + offs[ex], hb.data(), x.bytes, cudaMemcpyHostToDevice));
                h_tab[ex] = e.h_tab_meta[(size_t)ms * NEXP + (size_t)ex];
                h_tab[ex].base = d_raw + offs[ex];
                h_cptrs[ex] = d_col + (size_t)ex * col_eb;
                ncx::launch_repack_iq_to_colw2_hip(x.c2, d_raw + offs[ex] + x.w2off, d_col + (size_t)ex * col_eb, e.st);
            }
            CK(cudaMemcpy(d_tab, h_tab.data(), (size_t)NEXP * sizeof(ncx::ExpDesc), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_cptrs, h_cptrs.data(), (size_t)NEXP * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
            CK(cudaStreamSynchronize(e.st));

            // Prepare realistic 87.5% sparse NemoChonk W1 outputs (matching measured 87.5%-88.0% ReLU^2 zeros)
            // and rotate expert IDs across 256 experts so timing measures true VRAM bandwidth (not L2/L3 cache!).
            std::vector<float> y_t1_col(10 * 768, 0.0f);
            for (int Tk : {1, 2, 4, 8}) {
                const int np = Tk * TOPK;
                const int NROT = 32;  // 32 rotating ID sets cycling through all 256 experts
                int32_t* d_rot_ids = nullptr;
                CK(cudaMalloc(&d_rot_ids, (size_t)NROT * (size_t)np * 4));
                std::vector<int32_t> h_rot((size_t)NROT * (size_t)np);
                for (int r = 0; r < NROT; ++r)
                    for (int i = 0; i < np; ++i) h_rot[(size_t)r * np + i] = (r * 37 + i * 3) % NUSE;
                CK(cudaMemcpy(d_rot_ids, h_rot.data(), h_rot.size() * 4, cudaMemcpyHostToDevice));

                std::vector<bf16> z((size_t)Tk * LAT);
                for (int t = 0; t < Tk; ++t)
                    for (int k = 0; k < LAT; ++k) {
                        uint16_t b = f2bf(0.25f * std::sin(0.37f * (float)k + 0.13f * (float)t));
                        std::memcpy(&z[(size_t)t * LAT + k], &b, 2);
                    }
                CK(cudaMemcpy(e.d_latent, z.data(), z.size() * 2, cudaMemcpyHostToDevice));
                ncx::set_expert_rows(Tk);
                ncx::launch_expert_prep(e.d_latent, Tk, e.xs, e.st);

                // Run real W1 (fills xs.h with quantized ReLU^2 activations), then mask to exact 87.5% independent Bernoulli sparsity!
                ncx::g_expert_mode = 1;
                ncx::set_gguf_iq_layer_codes(x0.c1, x0.c2, nullptr);
                ncx::launch_expert_pairs(d_tab, d_rot_ids, nullptr, np, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaStreamSynchronize(e.st));

                std::vector<float> h_hbuf((size_t)np * 4096);
                CK(cudaMemcpy(h_hbuf.data(), e.xs.h, h_hbuf.size() * 4, cudaMemcpyDeviceToHost));
                size_t zcnt = 0, tot = (size_t)np * 4096;
                for (int p = 0; p < np; ++p) {
                    int8_t* aq = reinterpret_cast<int8_t*>(h_hbuf.data() + (size_t)p * 4096);
                    uint32_t rng = 0x9E3779B9u ^ static_cast<uint32_t>(p * 2654435761u + ms * 17u);
                    for (int k = 0; k < 4096; ++k) {
                        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
                        if ((rng & 7u) != 0u) aq[k] = 0;  // exact 87.5% independent zero mask (1.00x clustering ratio!)
                        else if (aq[k] == 0) aq[k] = static_cast<int8_t>(1 + (rng >> 25));
                        if (aq[k] == 0) ++zcnt;
                    }
                }
                CK(cudaMemcpy(e.xs.h, h_hbuf.data(), h_hbuf.size() * 4, cudaMemcpyHostToDevice));
                const double zpct = 100.0 * (double)zcnt / (double)tot;

                // Parity check: dense W2 vs colw2 W2 on exact same xs.h
                ncx::g_expert_mode = 2;
                std::vector<float> y_dense((size_t)np * 768), y_col((size_t)np * 768);
                ncx::set_gguf_iq_layer_codes(x0.c1, x0.c2, nullptr);
                ncx::launch_expert_pairs(d_tab, d_rot_ids, nullptr, np, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaStreamSynchronize(e.st));
                CK(cudaMemcpy(y_dense.data(), e.xs.y, y_dense.size() * 4, cudaMemcpyDeviceToHost));

                ncx::set_gguf_iq_layer_codes(x0.c1, x0.c2, d_cptrs);
                ncx::launch_expert_pairs(d_tab, d_rot_ids, nullptr, np, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaStreamSynchronize(e.st));
                CK(cudaMemcpy(y_col.data(), e.xs.y, y_col.size() * 4, cudaMemcpyDeviceToHost));

                double max_abs = 0.0, nd = 0.0, nr = 0.0;
                for (size_t i = 0; i < y_dense.size(); ++i) {
                    const double d = std::fabs((double)y_dense[i] - (double)y_col[i]);
                    if (d > max_abs) max_abs = d;
                    nd += d * d;
                    nr += (double)y_dense[i] * (double)y_dense[i];
                }
                const double rel_l2 = std::sqrt(nd / std::max(1e-30, nr));
                double t1_t4_diff = 0.0;
                if (Tk == 1) y_t1_col.assign(y_col.begin(), y_col.begin() + 10 * 768);
                else if (Tk == 4) {
                    for (size_t i = 0; i < 10 * 768; ++i)
                        t1_t4_diff = std::max(t1_t4_diff, std::fabs((double)y_t1_col[i] - (double)y_col[i]));
                }

                // Cold-VRAM rotating benchmark (64 iterations cycling across 256 experts > 320 MB!)
                cudaEvent_t a, b;
                CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
                const int it = 64;
                ncx::set_gguf_iq_layer_codes(x0.c1, x0.c2, nullptr);
                for (int w = 0; w < 8; ++w) ncx::launch_expert_pairs(d_tab, d_rot_ids + (size_t)(w % NROT) * np, nullptr, np, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaEventRecord(a, e.st));
                for (int w = 0; w < it; ++w) ncx::launch_expert_pairs(d_tab, d_rot_ids + (size_t)(w % NROT) * np, nullptr, np, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaEventRecord(b, e.st));
                CK(cudaEventSynchronize(b));
                float ms_dense = 0; CK(cudaEventElapsedTime(&ms_dense, a, b));

                ncx::set_gguf_iq_layer_codes(x0.c1, x0.c2, d_cptrs);
                for (int w = 0; w < 8; ++w) ncx::launch_expert_pairs(d_tab, d_rot_ids + (size_t)(w % NROT) * np, nullptr, np, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaEventRecord(a, e.st));
                for (int w = 0; w < it; ++w) ncx::launch_expert_pairs(d_tab, d_rot_ids + (size_t)(w % NROT) * np, nullptr, np, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                CK(cudaEventRecord(b, e.st));
                CK(cudaEventSynchronize(b));
                float ms_col = 0; CK(cudaEventElapsedTime(&ms_col, a, b));
                CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
                CK(cudaFree(d_rot_ids));
                ncx::g_expert_mode = 0;

                const double us_d = 1000.0 * ms_dense / it;
                const double us_c = 1000.0 * ms_col / it;
                std::printf("  layer=%2d c1=%2d c2=%2d T=%d zeros=%.1f%% | dense=%.1f us colw2=%.1f us (%.2fx, save %.2f ms/28L) | vs_dense max=%.2e relL2=%.2e%s\n",
                            ms, (int)x0.c1, (int)x0.c2, Tk, zpct, us_d, us_c, us_d / std::max(1e-3, us_c),
                            (us_d - us_c) * 28.0 / 1000.0, max_abs, rel_l2,
                            Tk == 4 ? (t1_t4_diff == 0.0 ? " | T1==T4 EXACT(0)" : " | T1!=T4 DRIFT!") : "");
            }
            CK(cudaFree(d_raw)); CK(cudaFree(d_col)); CK(cudaFree(d_tab)); CK(cudaFree(d_cptrs));
        }
        return 0;
    }
#endif
    if (cmd == "ident2") return cmd_ident2(e, prompts, first, gen > 0 ? gen : 60);
    if (cmd == "spec2") return cmd_spec2(e, prompts, first, max_prompts, gen > 0 ? gen : 128, predict_arg, no_mtp_arg, no_look_arg, no_pred_arg);
