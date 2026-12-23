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
    int conv_cache_mib_arg = 0, conv_cache_slots_arg = 12, conv_cache_min_tokens_arg = 1024;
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
    double vram_cap = 0, ram_gib_arg = -1, plan_total = 0, vram_cap1 = 0, peer_share0_arg = -1;
    int peer_dev_arg = -1;
    bool peer_staged_arg = false;
#if !defined(STRATA_USE_HIP)
    const char* pool_env = std::getenv("NCX_PEER_POOL");
    bool peer_pool_arg = pool_env && std::strcmp(pool_env, "1") == 0;
#endif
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
        else if (a == "--tmax") tmax = std::atoi(nx().c_str());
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
#if !defined(STRATA_USE_HIP)
        else if (a == "--peer-pool") peer_pool_arg = true;
#endif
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
        if (cudaSetDevice(0) == cudaSuccess && ncx::detect_arch(0, ai0)) { ncx::ArchConfig ac0 = ncx::arch_table(ai0.cls); ncx::arch_vram_rules(ac0, ai0); ncx::arch_apply_env(ac0); tmax = ac0.default_tmax; if (!std::getenv("NCX_TMAX") && ai0.vram_bytes < (size_t)10 << 30) tmax = std::min(tmax, 512); }  // a big prefill chunk costs scratch VRAM: cards under 10 GiB keep 512 at most (nc-vast: 5080 15.5 GiB prefill 402 -> 430 tok/s at 1024, decode unchanged)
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
            const int hot_req = default_mtp_hot_experts(p_bud);
            pe.mtp_gib_plan = (hot_req > 0 && hot_req < NEXP) ? 0.36 : 1.07;  // excludes GDP rollback history (counted in want_hist)
        }
        Engine::Plan p = pe.plan(plan_total > 0 ? plan_total : 94.97, vram_cap);
        std::printf("{\"context_gib\":%.3f,\"trunk_gib\":%.3f,\"state_gib\":%.3f,\"kv_max_gib\":%.3f,\"kv_elastic\":%s,\"scratch_gib\":%.3f,\"experts_gib\":%.3f,\"expert_mode\":\"%s\",\"pool_slots\":%d,\"planned_start_vram_gib\":%.3f,\"budget_gib\":%.2f}\n",
                    p.ctx_gib, p.trunk, p.state, p.kv_max, p.elastic_kv ? "true" : "false", p.scratch, p.experts, p.full ? "full" : "pool", p.nslots, p.total, p.budget);
        return 0;
    }
    Engine e;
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
#if !defined(STRATA_USE_HIP)
    e.peer_pool = e.peer_dev >= 0 && peer_pool_arg;
#endif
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
        // owner rule: the vision encoder runs on the CPU below 24 GB of VRAM (22 GiB cut: a 24 GB card reports ~23.5 GiB), on the GPU above
        size_t fb = 0, tb = 0;
        CK(cudaSetDevice(0));
        cudaMemGetInfo(&fb, &tb);
        const double budget = (vram_cap > 0 ? std::min(vram_cap, tb / 1073741824.0) : tb / 1073741824.0);
        vision_gpu = vision_mode == "gpu" || (vision_mode == "auto" && budget >= 22.0);
        if (!vision_pack.empty() && (cmd == "serve" || cmd == "image")) {
            // PR #10403: load vision before e.load() so setup_experts() sizes the pool against its real GPU footprint.
            std::string verr;
            size_t vf0 = 0, vt0 = 0, vf1 = 0, vt1 = 0;
            ncx_mem_info(&vf0, &vt0);
            const double tl = now_s();
            if (!vision_enc.load(vision_pack, vision_gpu, verr)) { std::fprintf(stderr, "vision load: %s\n", verr.c_str()); return 1; }
            vision_load_s = now_s() - tl;
            ncx_mem_info(&vf1, &vt1);
            if (vision_enc.on_gpu()) {
                e.vision_loaded_gpu = true;
                const size_t vused = std::max(vf0 > vf1 ? vf0 - vf1 : (size_t)0, vision_enc.vram_bytes());
                e.vision_gib_plan = (double)vused / 1073741824.0;
            } else {
                e.vision_loaded_cpu = true;
            }
            if (cmd == "serve")
                std::fprintf(stderr, "[ncx] vision encoder on %s: VRAM %.2f GiB, RAM %.2f GiB (%.1fs)\n", vision_enc.on_gpu() ? "GPU" : "CPU", vision_enc.vram_bytes() / 1073741824.0, vision_enc.ram_bytes() / 1073741824.0, vision_load_s);
        } else if (!vision_pack.empty() && vision_gpu) {
            e.vision_gib_plan = 1.9;
        }
    }
    if (!dmtp_path.empty()) {
        size_t fb_m = 0, tb_m = 0;
        ncx_mem_info(&fb_m, &tb_m);
        const double m_bud = (vram_cap > 0 ? std::min(vram_cap, tb_m / 1073741824.0) : tb_m / 1073741824.0);
        const int hot_req = default_mtp_hot_experts(m_bud);
        // Adaptive MTP: all-512 (~1.07 GiB) on >=22 GiB cards; Hot-64 (~0.36 GiB) on <=16 GiB cards.
        // GDP verify-window history (~9 MiB ver_fused) is reserved separately via want_hist / history_reserve.
        e.mtp_gib_plan = (hot_req > 0 && hot_req < NEXP) ? 0.36 : 1.07;
    }
    if (cmd == "longctx") {
        // Reserve decode headroom when a requested checkpoint size equals --ctx (e.g. --ids 524288,1048576 --ctx 1048576 --gen 32).
        const int gen_need = gen > 0 ? gen : 32;
        int ctx_need = ctx;
        for (int sz : parse_ids(ids_s.empty() ? "131072" : ids_s))
            if (sz <= ctx && sz + gen_need > ctx_need) ctx_need = sz + gen_need;
        ctx = ctx_need;
    }
    if (!e.load(model, ctx, tmax)) return 1;
    if (!dmtp_path.empty() && !e.load_dmtp(dmtp_path)) return 1;
    if (cmd == "serve") {
        // greedy requests are decoded speculatively (draft from the request's predicted output and the history) when at least 40% of the experts are in the VRAM pool (below that the CPU experts matter more and are kept); --spec 0|1 overrides.
        // In --peer-pool mode GPU0's local hot pool determines synchronous verify misses, so gate auto spec on local pool coverage (#10765).
        const double covered = e.tier.full ? 1.0 : (double)(e.tier.nslots - e.tier.nscratch + e.peer_expert_count) / (double)std::max<size_t>(1, e.pack.experts.size());
        const size_t local_total = e.pack.experts.size() > (size_t)e.peer_expert_count ? (e.pack.experts.size() - (size_t)e.peer_expert_count) : 1;
        const double local_covered = e.tier.full ? 1.0 : (double)e.tier.nhot / (double)local_total;
        g_serve_spec = spec_arg >= 0 ? spec_arg : (e.peer_pool ? (local_covered >= 0.40 ? 1 : 0) : ((covered >= 0.40 || (!e.cpool && e.acfg.spec_mtp)) ? 1 : 0));
        if (g_serve_spec) gdp_hist_setup(e);
        std::fprintf(stderr, "[ncx] serve: speculative decode %s (experts in VRAM %.0f%%)\n", g_serve_spec ? "on" : "off", 100.0 * covered);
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
        if (!vision_enc.encode(chw.data(), ih, iw, e.img_emb, gh, gw, err)) { std::fprintf(stderr, "vision encode: %s\n", err.c_str()); return 1; }
        size_t n10 = 0;
        for (int t : ids) n10 += (t == 10);
        std::fprintf(stderr, "[ncx] vision %s: image %dx%d -> %dx%d merged grid = %d tokens in %.3fs (load %.1fs); vision VRAM %.2f GiB RAM %.2f GiB; prompt has %zu [IMG] tokens\n",
                     vision_enc.on_gpu() ? "GPU" : "CPU", ih, iw, gh, gw, gh * gw, now_s() - te, vision_load_s, vision_enc.vram_bytes() / 1073741824.0, vision_enc.ram_bytes() / 1073741824.0, n10);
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
    if (cmd == "ident2") return cmd_ident2(e, prompts, first, gen > 0 ? gen : 60);
    if (cmd == "spec2") return cmd_spec2(e, prompts, first, max_prompts, gen > 0 ? gen : 128, predict_arg, no_mtp_arg, no_look_arg, no_pred_arg);
