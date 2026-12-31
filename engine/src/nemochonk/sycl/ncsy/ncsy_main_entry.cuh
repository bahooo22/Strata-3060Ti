// ncsy: ncsy_main_entry.cuh - part 02 of the ncsy_main split. bench_launch, cmd_info, auto_find_dmtp5, strata_entry, main

static int bench_launch() {
    bench_graph();
    namespace sp = sycl::property;
    { sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sp::queue::in_order()}); bench_launch_q("in_order", q); }
    { sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sp::queue::in_order(), sycl::ext::oneapi::property::queue::discard_events()}); bench_launch_q("in_order+discard_events", q); }
    { sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sp::queue::in_order(), sycl::ext::intel::property::queue::immediate_command_list()}); bench_launch_q("in_order+immediate_cl", q); }
    { sycl::queue q(sycl::gpu_selector_v, sycl::property_list{sp::queue::in_order(), sycl::ext::oneapi::property::queue::discard_events(), sycl::ext::intel::property::queue::immediate_command_list()}); bench_launch_q("in_order+discard+immediate", q); }
    return 0;
}

#ifndef NCSY_VERSION
#define NCSY_VERSION "0.1.85"
#endif

// --info FILE [--kv]: what the pack is (section sizes, experts); --kv adds the manifest JSON (Section 0)
static int cmd_info(const std::string& model, bool kv) {
    ncx::Pack p;
    std::string err;
    if (model.empty() || !p.open(model, err)) { std::fprintf(stderr, "info: %s\n", err.empty() ? "no pack given (--info FILE)" : err.c_str()); return 1; }
    if (p.is_gguf) {
        std::printf("file:        %s\nformat:      NemoChonk GGUF (GSQ-RCO)\nsize:        %.2f GiB\n", model.c_str(), p.size / 1073741824.0);
    } else {
        std::printf("file:        %s\nformat:      NemoChonk .strata v3.1 (profile %u)\nsize:        %.2f GiB\n", model.c_str(), static_cast<unsigned>(p.profile), p.size / 1073741824.0);
        for (int s = 0; s < 6; ++s) std::printf("section %d:   %.3f GiB\n", s, p.sec_len[s] / 1073741824.0);
    }
    std::printf("tensors:     %zu\nmoe layers:  %zu\nexperts:     %d per layer (%zu slabs)\n", p.tensors.size(), p.moe_ids.size(), p.n_experts, p.experts.size());
    if (kv) std::printf("%s\n", p.manifest_text.c_str());
    return 0;
}

static std::string auto_find_dmtp5(const std::string& model_path) {
    if (model_path.empty()) return {};
    const size_t pos = model_path.find_last_of("/\\");
    const std::string dir = (pos == std::string::npos) ? std::string() : model_path.substr(0, pos + 1);
    const std::string cand = dir + "NemoChonk-Nano-95B-A7B-DMTP5.strata";
    std::FILE* f = std::fopen(cand.c_str(), "rb");
    if (f) { std::fclose(f); return cand; }
    return {};
}

static void print_help() {
    std::printf(
        "strata-nemochonk %s (ncsy SYCL runtime for NemoChonk-Nano-95B-A7B)\n"
        "Usage:\n"
        "  strata-nemochonk --serve --model PACK [options]\n"
        "  strata-nemochonk --info PACK [--kv]\n"
        "  strata-nemochonk --pack PACK [--prompts FILE] [--gen N] [options]\n"
        "Options:\n"
        "  --ctx N               Max context length (default: 32768)\n"
        "  --chunk N / --tmax N  Prefill chunk size (default: 1024 / 2048 serve)\n"
        "  --kv-resident N       Streamed host-pinned DSA KV with N VRAM-resident hot cells (floor 4096; 0=off; omit=auto)\n"
        "  --kv-grow             Elastic chunked VRAM DSA KV (starts at 4096 cells, shrinks on reset)\n"
        "  --no-kv-grow          Disable elastic VRAM DSA KV (allocate full --ctx eagerly)\n"
        "  --dmtp5 PACK          Path to DMTP-5 drafter pack (auto-detected if beside model)\n"
        "  --spec 0|1            Enable/disable speculative drafting (default: 1 when drafter found)\n"
        "  --mtp-depth N         Chained MTP depth 1..3\n"
        "  --dcut F              MTP chaining confidence threshold\n"
        "  --vram-gib X          Total VRAM cap in GiB (0 = whole card)\n"
        "  --pool-gib X          Expert VRAM pool cap in GiB (-1 = auto)\n"
        "  --ram-gib X           Pinned host RAM tier cap in GiB (-1 = auto)\n"
        "  --reserve-gib X       VRAM headroom reserved beside expert pool (default: 1.0)\n"
        "  --prefix-cache 0|1    Enable/disable serve prefix cache\n"
        "  --max-ckpts N         Max serve prefix checkpoints\n"
        "  --prof                Enable per-phase timing breakdown\n"
        "  --version / -v        Print version\n"
        "  --help / -h           Show this help\n"
        "Diagnostics:\n"
        "  --spills              Audit .ze_info register spill bytes for every compiled kernel\n"
        "  --selftest-iq         Test all GGUF SOA-16 / R4_SOA16 kernels vs CPU reference\n"
        "  --selftest-gemm2-jobs Test Wave-3 fused gemm2_jobs across all 8 formats + M=1/4/8 parity\n"
        "  --selftest-kv         Test --kv-resident & --kv-grow bit-exact parity + rewind\n"
        "  --selftest-topk       Test Lightning indexer top-2048 kernel\n"
        "Environment switches (A/B & tuning):\n"
        "  NCSY_XE2_GEMM2_JOBS=1|0  Fused multi-matrix narrow GEMV job lists (default: 0)\n"
        "  NCSY_XE2_IQX=1|0         Wave-3 compact Xe2 IQ trunk kernels (default: 0)\n"
        "  NCSY_XE2_ROUTER=1|0      Wave-3 1-launch fused F32 MoE router (default: 1)\n"
        "  NCSY_KV_RESIDENT=N       Override --kv-resident cells\n"
        "  NCSY_KV_GROW=1|0         Override --kv-grow\n"
        "  NCSY_KV_HOST_DMA=1|0     Bulk VRAM-staged D2H prompt unstage (default: 1)\n"
        "  NCSY_KV_HOST_LAZY=1|0    Lazy host USM pinning until ctx > resident (default: 1)\n"
        "  NCSY_KV_GROW_INIT=N      Initial cell count for --kv-grow (default: 4096)\n",
        NCSY_VERSION);
}

// strata-nemochonk compatible entry points: --version, --info FILE [--kv], --serve (flags in any order)
static int strata_entry(int argc, char** argv) {
    bool serve = false, info = false, kv = false, spec_set = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--help" || a == "-h") { print_help(); return 0; }
        if (a == "--serve") serve = true;
        else if (a == "--info") info = true;
        else if (a == "--kv") kv = true;
    }
    std::string model;
    Opts o;
    o.chunk = 2048;
    ServeOpts so;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nx = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--model") model = nx();
        else if (a == "--info") { if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) model = nx(); }
        else if (a == "--serve" || a == "--kv") {}
        else if (a == "--ctx") o.max_ctx = std::atoi(nx().c_str());
        else if (a == "--chunk" || a == "--tmax") o.chunk = std::atoi(nx().c_str());
        else if (a == "--kv-resident") o.kv_resident = std::atoi(nx().c_str());
        else if (a == "--kv-grow") o.kv_grow = 1;
        else if (a == "--no-kv-grow") o.kv_grow = 0;
        else if (a == "--ram-gib") o.ram_gib = std::atof(nx().c_str());
        else if (a == "--vram-gib") o.vram_gib = std::atof(nx().c_str());
        else if (a == "--reserve-gib") o.reserve_gib = std::atof(nx().c_str());
        else if (a == "--pool-gib") o.pool_gib = std::atof(nx().c_str());
        else if (a == "--prefix-cache") so.prefix_cache = std::atoi(nx().c_str()) != 0;
        else if (a == "--max-ckpts") so.max_ckpts = std::max(1, std::atoi(nx().c_str()));
        else if (a == "--parallel") o.parallel = std::max(1, std::min(Engine::kMaxParallel, std::atoi(nx().c_str())));
        else if (a == "--dmtp5") { o.dmtp5 = nx(); o.spec = true; spec_set = true; }
        else if (a == "--spec") { o.spec = std::atoi(nx().c_str()) != 0; spec_set = true; }
        else if (a == "--vision") o.vision = nx();
        else if (a == "--vision-mode") o.vision_gpu = (nx() == "gpu");
        else if (a == "--mtp-depth") o.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--dcut") o.dcut = static_cast<float>(std::atof(nx().c_str()));
        else if (a == "--prof") o.prof = true;
        else {
            // flags of the CUDA engine that this one has no use for (drafter flags beyond --dmtp5/--spec, second card, CPU experts ...): accepted and ignored, said on stderr
            std::string val;
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) val = argv[++i];
            std::fprintf(stderr, "[ncsy] ignoring %s %s (not used by the SYCL engine)\n", a.c_str(), val.c_str());
        }
    }
    if (info && !serve) return cmd_info(model, kv);
    if (!serve) { std::fprintf(stderr, "strata-nemochonk: no command (use --serve --model PACK, --info FILE [--kv], --version, --help)\n"); return 1; }
    if (model.empty()) { std::fprintf(stderr, "strata-nemochonk: --serve needs --model PACK\n"); return 1; }
    if (o.chunk < 64 || o.chunk > 8192) o.chunk = 2048;
    o.pack = model;
    if (o.dmtp5.empty() && !spec_set) {
        const std::string found = auto_find_dmtp5(o.pack);
        if (!found.empty()) { o.dmtp5 = found; o.spec = true; std::fprintf(stderr, "[ncsy] auto-detected drafter %s (DMTP-5 ON by default; pass --spec 0 to disable)\n", found.c_str()); }
    }
    try {
        auto gpus = Engine::enumerate_l0_gpus();
        if (gpus.size() >= 2 && std::getenv("NCSY_SINGLE_GPU") == nullptr) {
            const int split = std::getenv("NCSY_SPLIT") ? std::atoi(std::getenv("NCSY_SPLIT")) : 20;
            Opts o0 = o; o0.dev_idx = 0; o0.layer_begin = 0; o0.layer_end = split; o0.spec = false; o0.dmtp5.clear();
            o0.alloc_rb = (o.spec && !o.dmtp5.empty());
            Opts o1 = o; o1.dev_idx = 1; o1.layer_begin = split; o1.layer_end = 40;
            Engine E0(gpus[0], 0, 0, split);
            Engine E1(gpus[1], 1, split, 40);
            std::fprintf(stderr, "[ncsy] dual-GPU layer split: GPU0 %s [0..%d), GPU1 %s [%d..40)\n",
                         gpus[0].get_info<sycl::info::device::name>().c_str(), split,
                         gpus[1].get_info<sycl::info::device::name>().c_str(), split);
            E0.load(o0);
            E1.load(o1);
            const int eff_slots = std::min(E0.num_slots, E1.num_slots);
            if (eff_slots > 1) return run_serve_multi(E0, &E1, so, eff_slots);
            return run_serve_dual(E0, E1, so);
        }
        Engine E;
        std::fprintf(stderr, "[ncsy] device %s\n", E.q.get_device().get_info<sycl::info::device::name>().c_str());
        E.load(o);
        if (E.num_slots > 1) return run_serve_multi(E, nullptr, so, E.num_slots);
        return run_serve(E, so);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ncsy error: %s\n", e.what());
        return 1;
    }
}

int main(int argc, char** argv) {
    if (argc >= 2 && (std::string(argv[1]) == "--version" || std::string(argv[1]) == "-v")) {
        std::printf("strata-nemochonk %s (ncsy runtime, NemoChonk .strata v3.1, SYCL)\n", NCSY_VERSION);
        return 0;
    }
    for (int i = 1; i < argc; ++i) { const std::string a = argv[i]; if (a == "--help" || a == "-h") { print_help(); return 0; } }
    for (int i = 1; i < argc; ++i) { const std::string a = argv[i]; if (a == "--serve" || a == "--info" || a == "--model") return strata_entry(argc, argv); }
    for (int i = 1; i + 2 < argc; ++i) if (std::string(argv[i]) == "--decode-check") return decode_check(argv[i + 1], argv[i + 2]);
    for (int i = 1; i + 3 < argc; ++i) if (std::string(argv[i]) == "--bench-i8") return bench_i8(std::atoi(argv[i + 1]), std::atoi(argv[i + 2]), std::atoi(argv[i + 3]));
    for (int i = 1; i + 3 < argc; ++i) if (std::string(argv[i]) == "--bench-s4") return bench_s4(std::atoi(argv[i + 1]), std::atoi(argv[i + 2]), std::atoi(argv[i + 3]));
    for (int i = 1; i + 4 < argc; ++i) if (std::string(argv[i]) == "--bench-xmx") return bench_xmx(std::atoi(argv[i + 1]), std::atoi(argv[i + 2]), std::atoi(argv[i + 3]), std::atoi(argv[i + 4]));
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--selftest-topk") return selftest_topk() ? 1 : 0;
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--selftest-iq") return selftest_iq() ? 1 : 0;
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--selftest-gemm2-jobs") return selftest_gemm2_jobs() ? 1 : 0;
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--selftest-kv") return selftest_kv() ? 1 : 0;
    for (int i = 1; i + 4 < argc; ++i) if (std::string(argv[i]) == "--bench-gemv") return bench_gemv(std::atoi(argv[i + 1]), std::atoi(argv[i + 2]), std::atoi(argv[i + 3]), std::atoi(argv[i + 4]));
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--spills") return report_spills();
    for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--bench-launch") return bench_launch();
    Opts o;
    std::string prompts, dump;
    int gen = 16, bench_prefill = 0, bench_decode = 0;
    bool golden = false, golden_decode = false, spec_set = false;
    std::vector<int> speed_sizes;
    int speed_decode = 64;
    std::string speed_tokens;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--pack") o.pack = nx();
        else if (a == "--idx") o.idx = nx();
        else if (a == "--dmtp5") { o.dmtp5 = nx(); o.spec = true; spec_set = true; }
        else if (a == "--spec") { o.spec = std::atoi(nx().c_str()) != 0; spec_set = true; }
        else if (a == "--vision") o.vision = nx();
        else if (a == "--vision-mode") o.vision_gpu = (nx() == "gpu");
        else if (a == "--mtp-depth") o.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--dcut") o.dcut = static_cast<float>(std::atof(nx().c_str()));
        else if (a == "--prompts") prompts = nx();
        else if (a == "--gen") gen = std::atoi(nx().c_str());
        else if (a == "--dump") dump = nx();
        else if (a == "--chunk") o.chunk = std::atoi(nx().c_str());
        else if (a == "--ctx") o.max_ctx = std::atoi(nx().c_str());
        else if (a == "--kv-resident") o.kv_resident = std::atoi(nx().c_str());
        else if (a == "--kv-grow") o.kv_grow = 1;
        else if (a == "--no-kv-grow") o.kv_grow = 0;
        else if (a == "--pool-gib") o.pool_gib = std::atof(nx().c_str());
        else if (a == "--vram-gib") o.vram_gib = std::atof(nx().c_str());
        else if (a == "--reserve-gib") o.reserve_gib = std::atof(nx().c_str());
        else if (a == "--ram-gib") o.ram_gib = std::atof(nx().c_str());
        else if (a == "--prof") o.prof = true;
        else if (a == "--golden") golden = true;
        else if (a == "--golden-decode") golden = golden_decode = true;
        else if (a == "--bench-prefill") bench_prefill = std::atoi(nx().c_str());
        else if (a == "--speed") { std::istringstream ss(nx()); std::string t; while (std::getline(ss, t, '_')) { std::istringstream s2(t); std::string u; while (std::getline(s2, u, ',')) speed_sizes.push_back(std::atoi(u.c_str())); } }
        else if (a == "--speed-decode") speed_decode = std::atoi(nx().c_str());
        else if (a == "--speed-tokens") speed_tokens = nx();
        else if (a == "--bench-decode") bench_decode = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (o.dmtp5.empty() && !spec_set && !golden && !bench_prefill) {
        const std::string found = auto_find_dmtp5(o.pack);
        if (!found.empty()) { o.dmtp5 = found; o.spec = true; std::fprintf(stderr, "[ncsy] auto-detected drafter %s (DMTP-5 ON by default; pass --spec 0 to disable)\n", found.c_str()); }
    }
    try {
        Engine E;
        std::fprintf(stderr, "[ncsy] device %s\n", E.q.get_device().get_info<sycl::info::device::name>().c_str());
        E.load(o);
        const int V = E.V;
        std::FILE* df = dump.empty() ? nullptr : std::fopen(dump.c_str(), "wb");
        if (!prompts.empty()) {
            std::ifstream f(prompts);
            std::string line;
            while (std::getline(f, line)) {
                std::istringstream ss(line);
                std::string name;
                ss >> name;
                std::vector<int32_t> ids;
                int x;
                while (ss >> x) ids.push_back(x);
                if (ids.empty()) continue;
                E.reset();
                if (golden) {  // teacher-forced: top-64 + logsumexp of every position
                    const double g0 = now_s();
                    int32_t hdr[3] = {static_cast<int32_t>(name.size()), static_cast<int32_t>(ids.size()), static_cast<int32_t>(ids.size())};
                    std::fwrite(hdr, 4, 3, df);
                    std::fwrite(name.data(), 1, name.size(), df);
                    E.all_cb = [&](const float* l, int, int nr) {
                        for (int r = 0; r < nr; ++r) {
                            int32_t tid[64]; float tv[64], lse;
                            topk64(l + static_cast<size_t>(r) * V, V, tid, tv, &lse);
                            std::fwrite(tid, 4, 64, df); std::fwrite(tv, 4, 64, df); std::fwrite(&lse, 4, 1, df);
                        }
                    };
                    if (golden_decode) {  // the same positions one token at a time through the decode kernels (M=1 GEMVs, lane-contiguous experts, no-sync MoE)
                        E.all_cb = nullptr;
                        std::vector<float> l1;
                        for (size_t i = 0; i < ids.size(); ++i) {
                            E.forward(&ids[i], 1, &l1, 1);
                            int32_t tid[64]; float tv[64], lse;
                            topk64(l1.data(), V, tid, tv, &lse);
                            std::fwrite(tid, 4, 64, df); std::fwrite(tv, 4, 64, df); std::fwrite(&lse, 4, 1, df);
                        }
                    } else {
                    E.forward(ids.data(), static_cast<int>(ids.size()), nullptr, 0);
                    }
                    E.all_cb = nullptr;
                    std::printf("golden %s: %zu positions in %.1fs\n", name.c_str(), ids.size(), now_s() - g0);
                    std::fflush(stdout);
                    continue;
                }
                const double t0 = now_s();
                std::vector<int32_t> gens;
                double t1 = 0, t2 = 0, t3 = 0;
                if (E.mtp.loaded && E.o.spec && !df) {
                    E.mtp.reset_stats();
                    E.forward_prompt_mtp(ids.data(), static_cast<int>(ids.size()));
                    t1 = now_s();
                    int32_t nxt = E.next_token_greedy();
                    gens.push_back(nxt);
                    mtp_note_tokens(E, &nxt, 1);
                    t2 = now_s();
                    std::vector<int32_t> em;
                    bool stop = false;
                    while (static_cast<int>(gens.size()) < gen && nxt != 2 && !stop) {
                        const int budget = gen - static_cast<int>(gens.size());
                        mtp_spec_cycle(E, nxt, budget, em, stop);
                        for (int32_t tok : em) gens.push_back(tok);
                        if (!em.empty()) nxt = em.back();
                        else break;
                    }
                    t3 = now_s();
                    std::printf("%s prompt %zu gen", name.c_str(), ids.size());
                    for (auto g : gens) std::printf(" %d", g);
                    const double ar = E.mtp.drafted ? (100.0 * E.mtp.accepted / E.mtp.drafted) : 0.0;
                    const double tpc = E.mtp.cycles ? (static_cast<double>(E.mtp.emitted) / E.mtp.cycles) : 1.0;
                    std::printf("  | prefill %.2fs (%.1f tok/s) spec-decode %.1f tok/s (acc %.1f%% %llu/%llu [look %llu/%llu, mtp %llu/%llu], %.2f tok/cyc, draft %.1fms ver %.1fms)\n",
                                t1 - t0, ids.size() / (t1 - t0), (gens.size() > 1) ? (gens.size() - 1) / (t3 - t2) : 0.0,
                                ar, static_cast<unsigned long long>(E.mtp.accepted), static_cast<unsigned long long>(E.mtp.drafted),
                                static_cast<unsigned long long>(E.mtp.look_accepted), static_cast<unsigned long long>(E.mtp.look_drafted),
                                static_cast<unsigned long long>(E.mtp.mtp_accepted), static_cast<unsigned long long>(E.mtp.mtp_drafted),
                                tpc, E.mtp.t_draft * 1e3, E.mtp.t_verify * 1e3);
                    std::fflush(stdout);
                    continue;
                }
                std::vector<float> lg;
                const int nlog = std::min<int>(64, static_cast<int>(ids.size()));
                E.forward(ids.data(), static_cast<int>(ids.size()), &lg, nlog);
                t1 = now_s();
                // the prompt positions: top-64 per logged position
                if (df) {
                    int32_t hdr[3] = {static_cast<int32_t>(name.size()), nlog, static_cast<int32_t>(ids.size())};
                    std::fwrite(hdr, 4, 3, df);
                    std::fwrite(name.data(), 1, name.size(), df);
                    for (int r = 0; r < nlog; ++r) {
                        int32_t tid[64]; float tv[64], lse;
                        topk64(lg.data() + static_cast<size_t>(r) * V, V, tid, tv, &lse);
                        std::fwrite(tid, 4, 64, df); std::fwrite(tv, 4, 64, df); std::fwrite(&lse, 4, 1, df);
                    }
                }
                int32_t nxt = E.next_token_greedy_from(lg.data() + static_cast<size_t>(nlog - 1) * V);
                gens.push_back(nxt);
                t2 = now_s();
                for (int g = 1; g < gen; ++g) {
                    std::vector<float> l1;
                    E.forward(&nxt, 1, &l1, 1);
                    if (df) {
                        int32_t tid[64]; float tv[64], lse;
                        topk64(l1.data(), V, tid, tv, &lse);
                        std::fwrite(tid, 4, 64, df); std::fwrite(tv, 4, 64, df); std::fwrite(&lse, 4, 1, df);
                    }
                    nxt = E.next_token_greedy_from(l1.data());
                    gens.push_back(nxt);
                }
                t3 = now_s();
                std::printf("%s prompt %zu gen", name.c_str(), ids.size());
                for (auto g : gens) std::printf(" %d", g);
                std::printf("  | prefill %.2fs (%.1f tok/s) decode %.1f tok/s (incl. host argmax)\n", t1 - t0, ids.size() / (t1 - t0), (gen > 1) ? (gen - 1) / (t3 - t2) : 0.0);
                std::fflush(stdout);
            }
        }
        if (df) std::fclose(df);
        if (!speed_sizes.empty()) {
            // speed rows: real token stream (cycled), prefill at each size then a greedy decode at that context; JSON to stdout lines "SPEED {...}"
            std::vector<int32_t> pool_ids;
            {
                std::ifstream f(speed_tokens);
                std::string line;
                while (std::getline(f, line)) {
                    std::istringstream ss(line);
                    std::string nm;
                    ss >> nm;
                    int x;
                    while (ss >> x) pool_ids.push_back(x);
                }
            }
            if (pool_ids.empty()) { std::fprintf(stderr, "no --speed-tokens\n"); return 2; }
            for (int P : speed_sizes) {
                std::vector<int32_t> ids(P);
                for (int i = 0; i < P; ++i) ids[i] = pool_ids[i % pool_ids.size()];
                E.reset();
                E.n_hit = E.n_miss = E.n_ram_hit = E.n_disk_hit = 0;
                E.mtp.reset_stats();
                const bool use_spec = E.mtp.loaded && E.o.spec;
                const double t0 = now_s();
                if (use_spec) E.forward_prompt_mtp(ids.data(), P);
                else E.forward(ids.data(), P, nullptr, 1);
                const double t1 = now_s();
                E.fold_counters();
                const long h1 = E.n_hit, m1 = E.n_miss, rr1 = E.n_ram_hit, dd1 = E.n_disk_hit;
                if (o.prof) { for (auto& kv : E.prof.t) std::printf("PROF-PREFILL %-14s %8.3fs  calls %ld\n", kv.first.c_str(), kv.second, E.prof.n[kv.first]); E.prof.t.clear(); E.prof.n.clear(); }
                // decode: the first token from the prefill logits, then speed_decode steps
                int32_t tok = E.next_token_greedy();
                if (use_spec) mtp_note_tokens(E, &tok, 1);
                E.fold_counters();
                E.n_hit = E.n_miss = 0;
                int produced = 0;
                const double d0 = now_s();
                if (use_spec) {
                    std::vector<int32_t> em;
                    bool stop = false;
                    while (produced < speed_decode) {
                        const int budget = speed_decode - produced;
                        mtp_spec_cycle(E, tok, budget, em, stop);
                        produced += static_cast<int>(em.size());
                        if (!em.empty()) tok = em.back();
                        else break;
                        // In speed benchmark, if EOS is reached keep decoding with a non-EOS token so full count is timed
                        if (stop && produced < speed_decode) { tok = pool_ids[produced % pool_ids.size()]; mtp_note_tokens(E, &tok, 1); stop = false; }
                    }
                } else {
                    for (int g = 0; g < speed_decode; ++g) {
                        E.forward(&tok, 1, nullptr, 1);
                        tok = E.next_token_greedy();
                        ++produced;
                    }
                }
                const double d1 = now_s();
                E.fold_counters();
                if (use_spec) {
                    const double tpc = E.mtp.cycles ? static_cast<double>(E.mtp.emitted) / E.mtp.cycles : 1.0;
                    std::printf("SPEED {\"prefill_tokens\": %d, \"prefill_s\": %.3f, \"prefill_tok_s\": %.1f, \"decode_tokens\": %d, \"decode_s\": %.3f, \"decode_tok_s\": %.2f, "
                                "\"mtp_cycles\": %llu, \"mtp_drafted\": %llu, \"mtp_accepted\": %llu, \"look_cycles\": %llu, \"look_accepted\": %llu, \"mtp_tok_per_cyc\": %.2f, \"mtp_draft_ms\": %.1f, \"mtp_verify_ms\": %.1f, \"mtp_post_ms\": %.1f, "
                                "\"prefill_expert_layer_hits\": %ld, \"prefill_expert_layer_misses\": %ld, \"decode_expert_hits\": %ld, \"decode_expert_misses\": %ld, \"misses_from_ram_tier\": %ld, \"misses_from_pack_file\": %ld, \"vram_free_gib\": %.2f}\n",
                                P, t1 - t0, P / (t1 - t0), produced, d1 - d0, produced / (d1 - d0),
                                static_cast<unsigned long long>(E.mtp.cycles), static_cast<unsigned long long>(E.mtp.drafted), static_cast<unsigned long long>(E.mtp.accepted),
                                static_cast<unsigned long long>(E.mtp.look_cycles), static_cast<unsigned long long>(E.mtp.look_accepted),
                                tpc, E.mtp.t_draft * 1e3, E.mtp.t_verify * 1e3, E.mtp.t_post * 1e3,
                                h1, m1, E.n_hit, E.n_miss, rr1, dd1, E.free_gib());
                } else {
                    std::printf("SPEED {\"prefill_tokens\": %d, \"prefill_s\": %.3f, \"prefill_tok_s\": %.1f, \"decode_tokens\": %d, \"decode_s\": %.3f, \"decode_tok_s\": %.2f, "
                                "\"prefill_expert_layer_hits\": %ld, \"prefill_expert_layer_misses\": %ld, \"decode_expert_hits\": %ld, \"decode_expert_misses\": %ld, \"misses_from_ram_tier\": %ld, \"misses_from_pack_file\": %ld, \"vram_free_gib\": %.2f}\n",
                                P, t1 - t0, P / (t1 - t0), produced, d1 - d0, produced / (d1 - d0), h1, m1, E.n_hit, E.n_miss, rr1, dd1, E.free_gib());
                }
                std::fflush(stdout);
            }
        }
        if (std::getenv("NCSY_CACHE_VERIFY")) E.verify_cache();
        if (bench_prefill > 0) {
            std::vector<int32_t> ids(bench_prefill);
            for (int i = 0; i < bench_prefill; ++i) ids[i] = 1000 + (i * 7919) % 50000;
            E.reset();
            const double t0 = now_s();
            E.forward(ids.data(), bench_prefill, nullptr, 1);
            const double t1 = now_s();
            std::printf("BENCH prefill %d tokens: %.2fs = %.1f tok/s (expert hits %ld misses %ld)\n", bench_prefill, t1 - t0, bench_prefill / (t1 - t0), E.n_hit, E.n_miss);
            if (bench_decode > 0) {
                int32_t tok = ids.back();
                E.n_hit = E.n_miss = 0;
                if (o.prof) { for (auto& kv : E.prof.t) std::printf("PROF-PREFILL %-14s %8.3fs  calls %ld\n", kv.first.c_str(), kv.second, E.prof.n[kv.first]); E.prof.t.clear(); E.prof.n.clear(); }
                const double d0 = now_s();
                for (int g = 0; g < bench_decode; ++g) {
                    E.forward(&tok, 1, nullptr, 1);
                    tok = E.next_token_greedy();
                }
                const double d1 = now_s();
                std::printf("BENCH decode %d tokens: %.2fs = %.2f tok/s (expert hits %ld misses %ld)\n", bench_decode, d1 - d0, bench_decode / (d1 - d0), E.n_hit, E.n_miss);
            }
        }
        if (o.prof) for (auto& kv : E.prof.t) std::printf("PROF %-14s %8.3fs  calls %ld\n", kv.first.c_str(), kv.second, E.prof.n[kv.first]);
        std::printf("expert hits %ld misses %ld (from the RAM tier %ld, from the pack file %ld) resident %d ram-tier %d\n", E.n_hit, E.n_miss, E.n_ram_hit, E.n_disk_hit, E.n_resident, E.n_ram);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ncsy error: %s\n", e.what());
        return 1;
    }
    return 0;
}
