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

static int ncx_main_impl(int argc, char** argv) {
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
#if !defined(STRATA_USE_HIP)
    strata::cuda::HeadLoRA::Files head_files;
#endif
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
    int gpus_arg = -1, slots = 1;
    int gen = 0, max_prompts = 1 << 30, ctx = 8192, tmax = -1, first = 0;
    int kv_resident_cli = -1, kv_grow_cli = -1;
    bool tmax_arg_set = false;
    double vram_cap = 0, ram_gib_arg = -1, plan_total = 0, vram_cap1 = 0, peer_share0_arg = -1;
    int peer_dev_arg = -1;
    bool peer_staged_arg = false;
    const char* pool_env = std::getenv("NCX_PEER_POOL");
    bool peer_pool_arg = pool_env && std::strcmp(pool_env, "1") == 0;
    int split_k = 0, split_dev = 1;
    double split_vram_gib = 0;
    int tp_arg = -1;  // -1 = auto (enabled on matched 2-GPU CUDA), 1 = force 1-GPU / disable TP, 2 = force TP=2
    int tp_dev = 1;
    bool tp_staged_arg = false;
    bool tp_explicit = false;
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
        else if (a == "--parallel" || a == "--batch") {
            const auto n = nx();
            if (n.size() != 1 || n[0] < '1' || n[0] > '0' + NCX_MAX_SLOTS) {
                std::fprintf(stderr, "ncx: --parallel expects 1 to %d requests\n", NCX_MAX_SLOTS);
                return 2;
            }
            slots = n[0] - '0';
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
        else if (a == "--head-lora" || a == "--head-loras") {
#if defined(STRATA_USE_HIP)
            refuse_head_lora("--head-lora requires CUDA");
            return 2;
#else
            if (cmd != "serve" || !head_files.append(nx(), a == "--head-loras")) {
                refuse_head_lora("with --serve use --head-lora FILE repeatedly or one --head-loras A,B (max 8), not both");
                return 2;
            }
#endif
        }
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
        else if (a == "--layer-split") { split_k = std::atoi(nx().c_str()); if (split_k < 1) { std::fprintf(stderr, "--layer-split takes the number of blocks on the first GPU\n"); return 2; } }
        else if (a == "--split-device") split_dev = std::atoi(nx().c_str());
        else if (a == "--split-vram-gib") split_vram_gib = std::atof(nx().c_str());
        else if (a == "--tp") {
            std::string tv = nx();
            tp_explicit = true;
            if (tv == "auto") tp_arg = -1;
            else if (tv == "1" || tv == "off" || tv == "0") tp_arg = 1;
            else if (tv == "2") tp_arg = 2;
            else { std::fprintf(stderr, "--tp expects auto|1|2 (got '%s')\n", tv.c_str()); return 2; }
        }
        else if (a == "--tp-device") tp_dev = std::atoi(nx().c_str());
        else if (a == "--tp-staged") tp_staged_arg = true;
    }
    if (split_k > 0) {
        const char* no = (cmd != "serve" && cmd != "bench" && cmd != "spec2" && cmd != "run") ? "another command than serve/bench/spec2/run" : peer_dev_arg != -1 ? "--peer-device" : !vision_pack.empty() ? "--vision"
                       : conv_cache_mib_arg > 0 ? "--conversation-cache-mib" : nullptr;
#if defined(STRATA_USE_HIP)
        no = "the HIP build";
#endif
        if (no) { std::fprintf(stderr, "--layer-split does not support %s\n", no); return 2; }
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
        if (req_n == 1 && !tp_explicit) tp_arg = 1;  // --gpus 1 pins single-GPU execution
        if (req_n == 2 && peer_dev_arg == -1 && split_k == 0) {  // --layer-split picks the second card itself
            if (req_ids.size() == 2 && req_ids[0] == 0) tp_dev = req_ids[1];
            if (tp_arg == 1) {
                if (req_ids.size() == 2 && req_ids[0] == 0) peer_dev_arg = req_ids[1];
                else peer_dev_arg = -2;
            }
        }
    }
    // Reject a requested peer/split/tp before auto discovery can collapse it to a single device.
    if (slots > 1 && (peer_dev_arg != -1 || peer_pool_arg || split_k > 0 || tp_arg == 2)) {
        std::fprintf(stderr, "ncx: --parallel requires a single GPU without peer routing\n");
        return 2;
    }
    // E13 TP=2 auto-selection on matched 2-GPU CUDA (0 user env vars), with automatic fallback to peer on asymmetric GPUs
    bool use_tp2 = false;
#if !defined(STRATA_USE_HIP)
    {
        const bool cmd_tp_ok = (cmd == "serve" || cmd == "bench" || cmd == "spec2" || cmd == "spec" || cmd == "run" || cmd == "gen" || cmd == "golden" || cmd == "longctx" || cmd == "ident2");
        const bool env_tp_off = std::getenv("NCX_TP_AUTO") && std::atoi(std::getenv("NCX_TP_AUTO")) == 0;
        const bool user_wants_multi = (tp_arg == 2) || (tp_explicit && tp_arg == -1) || (gpus_arg == 2);
        const bool peer_or_split_explicit = (peer_dev_arg >= 0) || peer_pool_arg || (split_k > 0);
        if (cmd_tp_ok && slots <= 1 && !peer_or_split_explicit && vision_pack.empty() && tp_arg != 1 && (!env_tp_off || user_wants_multi)) {
            int nd = 0;
            if (cudaGetDeviceCount(&nd) == cudaSuccess && nd >= 2 && tp_dev >= 0 && tp_dev < nd && tp_dev != 0) {
                ncx::ArchInfo a0, a1;
                if (ncx::detect_arch(0, a0) && ncx::detect_arch(tp_dev, a1)) {
                    const double v0 = (vram_cap > 0) ? std::min(vram_cap * 1073741824.0, (double)a0.vram_bytes) : (double)a0.vram_bytes;
                    const double v1 = (vram_cap1 > 0) ? std::min(vram_cap1 * 1073741824.0, (double)a1.vram_bytes) : (double)a1.vram_bytes;
                    const double vratio = (std::max(v0, v1) > 0) ? (std::min(v0, v1) / std::max(v0, v1)) : 0.0;
                    const bool matched = (a0.cls == a1.cls) && (vratio >= 0.85) && !a0.integrated && !a1.integrated;
                    if (matched) {
                        use_tp2 = true;
                        peer_dev_arg = -1;  // TP=2 supersedes --peer-auto on matched GPUs
                        std::fprintf(stderr, "[ncx-tp2] %s TP=2 on matched dual-GPU CUDA (dev0 %s %.1f GiB + dev%d %s %.1f GiB)\n",
                                     tp_arg == 2 ? "enabled" : "auto-enabled",
                                     a0.name.c_str(), v0 / 1073741824.0, tp_dev, a1.name.c_str(), v1 / 1073741824.0);
                    } else if (user_wants_multi || peer_dev_arg == -2) {
                        std::fprintf(stderr, "[ncx-tp2] asymmetric dual-GPU detected (dev0 %s %.1f GiB vs dev%d %s %.1f GiB, ratio=%.2f); falling back automatically to --peer-device %d\n",
                                     a0.name.c_str(), v0 / 1073741824.0, tp_dev, a1.name.c_str(), v1 / 1073741824.0, vratio, tp_dev);
                        peer_dev_arg = tp_dev;
                    }
                }
            } else if (tp_arg == 2) {
                std::fprintf(stderr, "[ncx-tp2] --tp 2 requested but %d CUDA device(s) visible; running single-GPU\n", nd);
            }
        }
    }
#endif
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
    if (kv_resident_cli < 0) {
        if (const char* kr = std::getenv("NCX_KV_RESIDENT")) kv_resident_cli = std::atoi(kr);
    }
    if (kv_grow_cli < 0) {
        if (const char* kg = std::getenv("NCX_KV_GROW")) kv_grow_cli = std::atoi(kg) != 0 ? 1 : 0;
    }
    // Text batches can borrow larger scratch. Exclusive image GEN cannot,
    // so keep its original chunk boundaries for vision-enabled launches.
    if (slots > 1 && vision_pack.empty() && !tmax_arg_set && !std::getenv("NCX_TMAX"))
        tmax = std::min(tmax, ncx::BATCH_PREFILL_ROWS);
    if (slots > 1) {
#if defined(STRATA_USE_HIP)
        std::fprintf(stderr, "ncx: parallel requests require the CUDA engine\n");
        return 2;
#endif
        if ((cmd != "serve" && cmd != "plan") || ctx < slots || tmax < slots) {
            std::fprintf(stderr, "ncx: --parallel needs single-GPU serve or plan, with ctx and tmax >= slots\n");
            return 2;
        }
        // Host streaming has a single page table. Each parallel sequence needs its own VMM arena.
        if (kv_resident_cli > 0 || kv_grow_cli == 0) {
            std::fprintf(stderr, "ncx: --parallel requires --kv-grow and cannot use --kv-resident > 0\n");
            return 2;
        }
        kv_grow_cli = 1;
        std::fprintf(stderr, "[ncx] %d request slots, drafting off%s\n", slots,
                     conv_cache_mib_arg > 0 ? "" : ", conversation parking off");
        dmtp_path.clear();
        spec_arg = 0;
        if (conv_cache_mib_arg < 0) conv_cache_mib_arg = 0;
    }
    if (cmd == "s5check") return cmd_s5check(model);
    if (cmd == "info") return cmd_info(model, info_kv);
    if (cmd == "plan") {
        Engine pe;
        std::string err;
        if (!pe.pack.open(model, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        pe.max_ctx = ctx;
        pe.batch_slots = slots;
        pe.kv_grow_arg = kv_grow_cli;
        if (kv_arg_set) pe.kv_type = kv_arg;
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
#if !defined(STRATA_USE_HIP)
    e.head_lora_paths = std::move(head_files.paths);
#endif
    e.kv_grow_arg = kv_grow_cli;
    e.batch_slots = slots;
    // A replay captured for one slot would retain its recurrence pointers.
    if (slots > 1) e.use_graph = false;
    if (kv_arg_set) {
        e.kv_type = kv_arg;
        e.kv_pinned = true;
        e.kv_source = "from --kv";
    }
    e.taps_dir = taps;
    e.cpu_threads = cpu_experts_arg;
    e.prof = std::getenv("NCX_PROF") != nullptr && split_k == 0 && !use_tp2;  // the profiler follows one engine on one thread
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
    if (split_k > 0) e.stage_le = split_k;
#if !defined(STRATA_USE_HIP)
    if (use_tp2) {
        e.tp_size = 2;
        e.tp_rank = 0;
        e.tp_staged = tp_staged_arg;
        e.defer_setup_experts = true;
        e.keep_full_lm_head = !dmtp_path.empty() || (cmd == "tkbench");
    }
#endif
    if (!e.load(model, ctx, tmax)) return 1;
    if (e.Tmax < slots) { std::fprintf(stderr, "ncx: insufficient scratch for --parallel\n"); return 2; }
    tmax = e.Tmax;  // propagate any tight-VRAM long-context Tmax clamp (e.g., 512 -> 256 at 128K, #11238)
#if !defined(STRATA_USE_HIP)
    if (use_tp2) {
        auto comm = std::make_shared<ncx::Tp2Comm>();
        std::string terr;
        if (!comm->init(0, tp_dev, tmax, tp_staged_arg, terr)) {
            std::fprintf(stderr, "[ncx-tp2] FATAL: comm init failed (%s)\n", terr.c_str());
            return 1;
        }
        e.tp_comm = comm;
        // Pin drafter FIRST on GPU 0 (Standing Rule: Trunk + Drafter before filling remaining VRAM with experts!)
        if (!dmtp_path.empty() && !e.load_dmtp(dmtp_path)) {
            std::fprintf(stderr, "[ncx] WARNING: drafter failed to load (%s); continuing without speculative drafting\n", dmtp_path.c_str());
            e.mtp.loaded = false;
            e.mtp.pack.close();
        }
        // Load Rank 1 on dev1 (shares Rank 0's host embedding table to save ~786 MiB RAM)
        Engine* p1 = new Engine();
        p1->dev = tp_dev;
        p1->tp_size = 2;
        p1->tp_rank = 1;
        p1->tp_staged = tp_staged_arg;
        p1->tp_comm = comm;
        p1->defer_setup_experts = true;
        p1->shared_emb_host = e.emb_host.data();
        p1->vram_cap_gib = vram_cap1;
        p1->ram_gib = ram_gib_arg;
        p1->cpu_threads = cpu_experts_arg;
        p1->want_hist = e.want_hist;
        p1->kv_type = e.kv_type;
        p1->kv_pinned = e.kv_pinned;
        p1->kv_source = e.kv_source;
        p1->kv_resident_arg = kv_resident_cli;
        p1->kv_grow_arg = kv_grow_cli;
        p1->tmax_explicit = tmax_arg_set;
        e.tp_w = std::make_unique<SplitWorker>(tp_dev);
        bool ok1 = false;
        e.tp_w->run([&] { ok1 = p1->load(model, ctx, tmax); });
        if (!ok1) return 1;
        e.tp_peer = p1;

        // Compute exact remaining VRAM on BOTH GPUs after trunk + KV + drafter, and plan 50/50 disjoint EP-2 experts!
        size_t fb0 = 0, tb0 = 0, fb1 = 0, tb1 = 0;
        CK(cudaSetDevice(0));
        ncx_mem_info(&fb0, &tb0);
        e.tp_w->run([&] { ncx_mem_info(&fb1, &tb1); });
        CK(cudaSetDevice(0));
        size_t ngdp = 0;
        for (const auto& l : e.L) if (l.mixer == 1) ++ngdp;
        const size_t hist_res = e.want_hist ? gdp_history_bytes(ngdp) / 2u : 0u;
        const size_t res0 = (size_t)(e.acfg.reserve_gib * 1073741824.0) + hist_res + (96ull << 20);
        const size_t res1 = (size_t)(p1->acfg.reserve_gib * 1073741824.0) + hist_res + (96ull << 20);
        const size_t bud0 = (vram_cap > 0) ? std::min(tb0, (size_t)(vram_cap * 1073741824.0)) : tb0;
        const size_t bud1 = (vram_cap1 > 0) ? std::min(tb1, (size_t)(vram_cap1 * 1073741824.0)) : tb1;
        const size_t used0 = tb0 - fb0, used1 = tb1 - fb1;
        uint64_t cap[2];
        cap[0] = std::min(bud0 > used0 + res0 ? bud0 - used0 - res0 : 0, fb0 > res0 ? fb0 - res0 : 0);
        cap[1] = std::min(bud1 > used1 + res1 ? bud1 - used1 - res1 : 0, fb1 > res1 ? fb1 - res1 : 0);
        ncx::PeerPlan pp;
        std::string perr;
        if (ncx::peer_plan_owner(e.pack, cap, 0.50, pp, perr)) {
            bool ok_e0 = false, ok_e1 = false;
            auto f1 = e.tp_w->submit([&] { ok_e1 = p1->setup_experts_tp2_full(pp.owner); });
            ok_e0 = e.setup_experts_tp2_full(pp.owner);
            f1.get();
            if (!ok_e0 || !ok_e1) { std::fprintf(stderr, "[ncx-tp2] FATAL: FULL disjoint EP-2 expert upload failed\n"); return 8; }
            std::fprintf(stderr, "[ncx-tp2] READY FULL EP-2 (%s): GPU0 %.2f GiB + GPU%d %.2f GiB experts (heat share %.3f/%.3f)\n",
                         comm->transport_name(), pp.bytes[0] / 1073741824.0, tp_dev, pp.bytes[1] / 1073741824.0, pp.heat[0], pp.heat[1]);
        } else {
            // Elastic Whole-PC Priority Law: combined VRAM < all experts -> partition 50/50 by prior heat and fill 100% remaining VRAM on BOTH GPUs -> Host RAM -> SSD!
            uint64_t vcap[2] = {1ull << 50, 1ull << 50};
            if (!ncx::peer_plan_owner(e.pack, vcap, 0.50, pp, perr)) {
                std::fprintf(stderr, "[ncx-tp2] FATAL: 50/50 expert partition failed (%s)\n", perr.c_str());
                return 6;
            }
            std::fprintf(stderr, "[ncx-tp2] experts (%.2f GiB) > combined free VRAM (%.2f + %.2f GiB); engaging dual-card POOL -> RAM -> SSD\n",
                         e.pack.sec_len[4] / 1073741824.0, cap[0] / 1073741824.0, cap[1] / 1073741824.0);
            auto f1 = e.tp_w->submit([&] { p1->setup_experts_tp2_pool(pp.owner); });
            e.setup_experts_tp2_pool(pp.owner);
            f1.get();
        }
        e.reset();
        if (e.mtp.loaded) e.tp_w->run([&] { gdp_hist_setup(*e.tp_peer); });
    }
#endif
    if (split_k > 0) {
        int nd = 0;
        cudaGetDeviceCount(&nd);
        if (split_dev < 0 || split_dev >= nd) { std::fprintf(stderr, "--split-device %d: only %d CUDA device(s)\n", split_dev, nd); return 2; }
        Engine* n = new Engine();
        n->dev = split_dev;
        n->stage_lb = split_k;
        n->vram_cap_gib = split_vram_gib;
        n->ram_gib = ram_gib_arg;
        n->cpu_threads = cpu_experts_arg;
        n->want_hist = e.want_hist;
        n->kv_type = e.kv_type;
        n->kv_pinned = e.kv_pinned;
        n->kv_source = e.kv_source;
        e.nxt_w = std::make_unique<SplitWorker>(split_dev);
        bool ok = false;
        e.nxt_w->run([&] { ok = n->load(model, ctx, tmax); });
        if (!ok) return 1;
        if (n->arch.cls != e.arch.cls) { std::fprintf(stderr, "--layer-split needs two GPUs of the same architecture (the kernel choice is per process)\n"); return 2; }
        for (float*& h : e.h_hand) CK(cudaHostAlloc((void**)&h, (size_t)tmax * R * H * 4, cudaHostAllocPortable));
        if (!dmtp_path.empty()) {
            for (uint16_t*& h : e.h_fin) CK(cudaHostAlloc((void**)&h, (size_t)tmax * H * 2, cudaHostAllocPortable));
            e.d_fin = e.dalloc<bf16>((size_t)tmax * H);
        }
        e.nxt = n;
        if (conv_cache_mib_arg < 0) conv_cache_mib_arg = 0;  // --layer-split does not support conversation cache
    }
    if (!use_tp2 && !dmtp_path.empty() && !e.load_dmtp(dmtp_path)) {
        std::fprintf(stderr, "[ncx] WARNING: drafter failed to load (%s); continuing without speculative drafting\n", dmtp_path.c_str());
        e.mtp.loaded = false;
        e.mtp.pack.close();
    }
    if (!vision_pack.empty() && vision_enc.is_ondemand_gpu() && (cmd == "serve" || cmd == "image")) {
        size_t fb_v = 0, tb_v = 0;
        const size_t eff_fb_v = e.budget_free_vram(&fb_v, &tb_v);
        const size_t warm_thresh = vision_enc.estimated_weight_bytes() + (1ull << 30);
        // Auto Warm-Keep ONLY when 100% of experts already fit in VRAM AND >= ViT + 1 GiB remains free inside budget.
        if (e.tier.full && eff_fb_v >= warm_thresh) {
            std::string verr;
            const double tl = now_s();
            if (vision_enc.ensure_gpu_loaded(verr)) {
                vision_load_s = now_s() - tl;
                vision_enc.set_warm_keep(true);
                e.vision_loaded_gpu = true;
                std::fprintf(stderr, "[ncx] vision encoder: GPU Warm-Keep (100%% experts resident, %.2f GiB budget-free / %.2f GiB raw-free; VRAM %.2f GiB, %.1fs)\n",
                             eff_fb_v / 1073741824.0, fb_v / 1073741824.0, vision_enc.vram_bytes() / 1073741824.0, vision_load_s);
            } else {
                std::fprintf(stderr, "[ncx] vision encoder: Dynamic Elastic GPU on-demand (Warm-Keep skipped: %s; 0.00 GiB idle VRAM)\n", verr.c_str());
            }
        } else {
            std::fprintf(stderr, "[ncx] vision encoder: Dynamic Elastic GPU on-demand (0.00 GiB idle VRAM, %.2f GiB budget-free / %.2f GiB raw-free, pool_elastic=%d; CPU fallback cap 70%%)\n",
                         eff_fb_v / 1073741824.0, fb_v / 1073741824.0, e.pool_elastic ? 1 : 0);
        }
    }
    if (cmd == "serve") {
        // greedy requests are decoded speculatively (draft from the request's predicted output and the history) when expected hit mass in VRAM reaches 40% (below that the CPU experts matter more and are kept); --spec 0|1 overrides.
        // In --peer-pool mode GPU0's local hot pool determines synchronous verify misses, so gate auto spec on local expected-hit coverage (#10765).
        const double covered = e.nxt ? (double)(e.vram_experts() + e.nxt->vram_experts()) / (double)std::max<size_t>(1, e.pack.experts.size())
                             : e.tp_peer ? (e.tier.full && e.tp_peer->tier.full ? 1.0 : (double)(e.vram_experts() + e.tp_peer->vram_experts()) / (double)std::max<size_t>(1, e.pack.experts.size()))
                             : e.tier.full ? 1.0 : (double)(e.tier.nslots - e.tier.nscratch + e.peer_expert_count) / (double)std::max<size_t>(1, e.pack.experts.size());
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
        if (g_serve_spec && e.nxt) e.nxt_w->run([&] { gdp_hist_setup(*e.nxt); });
        if (g_serve_spec && e.tp_peer) e.tp_w->run([&] { gdp_hist_setup(*e.tp_peer); });
        if (conv_cache_mib_arg < 0) {
            // P09: auto RAM conversation cache (matching core/conversation_memory.hpp:140-148: 40% of free RAM up to 8 GiB, smaller on UMA, off below 1 GiB).
            ncx_trim_working_set(&e.pack);
            double avail_b = ncx_host_avail_bytes();
            const double commit_usable_gib = ncx_host_commit_usable_gib(e.vision_loaded_cpu);
            if (commit_usable_gib >= 0.0) avail_b = std::min(avail_b, commit_usable_gib * 1073741824.0);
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
