// ncsy: ncsy_serve_dual.cuh - part 02 of the ncsy_serve split. run_serve_dual: the two-GPU serve loop
// (GPU0 prompt/prefill producer + GPU1 consumer) with dual prefix-cache checkpoints.

int run_serve_dual(Engine& e0, Engine& e1, const ServeOpts& so) {
    std::printf("INFO engine=ncsy-serve-0 arch=nemochonk backend=sycl gpus=2 blocks=%d vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d expert_cache_mib=0 mtp=%d images=0 prefix_cache=%d\n",
                static_cast<int>(e0.lids.size()), e1.V, e0.CH, e0.n_resident + e1.n_resident, static_cast<int>(e0.ents.size()),
                e0.n_resident + e1.n_resident, static_cast<int>(e0.ents.size()), e1.mtp.loaded ? 1 : 0, so.prefix_cache ? 1 : 0);
    std::printf("READY %d stop\n", e0.o.max_ctx);
    std::fflush(stdout);
    struct DualCkpt { Ckpt c0, c1; uint64_t used = 0; };
    std::vector<DualCkpt> ckpts;
    std::vector<int> live;
    uint64_t tick = 0;
    auto prune = [&]() {
        ckpts.erase(std::remove_if(ckpts.begin(), ckpts.end(), [&](const DualCkpt& d) {
            return d.c0.toks.size() > live.size() || lcp(d.c0.toks, live, d.c0.toks.size()) != d.c0.toks.size();
        }), ckpts.end());
    };
    auto add_ckpt = [&]() {
        if (!so.prefix_cache || live.empty()) return;
        for (auto& d : ckpts) if (d.c0.toks.size() == live.size()) { d.used = ++tick; return; }
        if (static_cast<int>(ckpts.size()) >= std::max(1, so.max_ckpts)) {
            auto it = std::min_element(ckpts.begin(), ckpts.end(), [](const DualCkpt& a, const DualCkpt& b) { return a.used < b.used; });
            ckpts.erase(it);
        }
        DualCkpt d;
        d.c0.toks = live;
        d.c1.toks = live;
        d.used = ++tick;
        ckpt_save(e0, d.c0, false);
        ckpt_save(e1, d.c1, false);
        ckpts.push_back(std::move(d));
    };
    const bool pipe_pp = pipe_pp_enabled();
    PinnedStageBuf h_stage;
    h_stage.init(e0.q, static_cast<size_t>(std::max(e0.CH, e1.CH)) * 3 * e0.D, pipe_pp ? 2 : 1);
    if (pipe_pp) {
        std::fprintf(stderr, "[ncsy] pipelined dual-GPU prefill enabled (NCSY_PIPE_PP=1, pinned=%d)\n", h_stage.p[0] ? 1 : 0);
        std::fflush(stderr);
    }
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "QUIT" || line == "EXIT") break;
        if (line.rfind("GEN ", 0) != 0) continue;
        std::istringstream ss(line.substr(4));
        int max_new = 0;
        ss >> max_new;
        std::string tok, ids_str;
        while (ss >> tok) ids_str = tok;
        std::vector<int32_t> ids;
        std::istringstream iss(ids_str);
        std::string item;
        while (std::getline(iss, item, ',')) if (!item.empty()) ids.push_back(std::atoi(item.c_str()));
        if (ids.empty()) { std::printf("ERR empty_prompt\n"); std::fflush(stdout); continue; }
        const int n = static_cast<int>(ids.size());
        int reused = 0;
        if (so.prefix_cache && !ckpts.empty()) {
            int best = -1;
            size_t best_len = 0;
            for (size_t i = 0; i < ckpts.size(); ++i) {
                const size_t L = ckpts[i].c0.toks.size();
                if (L < static_cast<size_t>(n) && lcp(ckpts[i].c0.toks, ids, L) == L && L > best_len) {
                    best = static_cast<int>(i);
                    best_len = L;
                }
            }
            if (best >= 0) {
                ckpts[static_cast<size_t>(best)].used = ++tick;
                ckpt_restore(e0, ckpts[static_cast<size_t>(best)].c0);
                ckpt_restore(e1, ckpts[static_cast<size_t>(best)].c1);
                live.assign(ids.begin(), ids.begin() + static_cast<ptrdiff_t>(best_len));
                reused = static_cast<int>(best_len);
                std::printf("RESUME %d\n", reused);
                std::fflush(stdout);
            }
        }
        if (reused == 0) { e0.reset(); e1.reset(); live.clear(); ckpts.clear(); }
        prune();
        const double t0 = now_s();
        int done = reused;
        int next_cp = ((done / 4096) + 1) * 4096;
        if (pipe_pp && (n - done) > 256) {
            prefill_dual_pipelined(
                e0, e1, h_stage, ids, n, done, next_cp, so.prefix_cache,
                nullptr,
                [&](int done_after) {
                    auto ck = std::make_unique<Ckpt>();
                    ck->toks.assign(ids.begin(), ids.begin() + static_cast<ptrdiff_t>(done_after));
                    ckpt_save(e0, *ck, false);
                    return ck;
                },
                [&](int chunk_start, int chunk_len, bool /*last*/, std::unique_ptr<Ckpt> ck0) {
                    live.insert(live.end(), ids.begin() + chunk_start, ids.begin() + chunk_start + chunk_len);
                    done = chunk_start + chunk_len;
                    if (ck0 && so.prefix_cache) {
                        bool exists = false;
                        for (auto& d : ckpts) if (d.c0.toks.size() == ck0->toks.size()) { d.used = ++tick; exists = true; break; }
                        if (!exists) {
                            if (static_cast<int>(ckpts.size()) >= std::max(1, so.max_ckpts)) {
                                auto it = std::min_element(ckpts.begin(), ckpts.end(), [](const DualCkpt& a, const DualCkpt& b) { return a.used < b.used; });
                                ckpts.erase(it);
                            }
                            DualCkpt d;
                            d.c0 = std::move(*ck0);
                            d.c1.toks = d.c0.toks;
                            d.used = ++tick;
                            ckpt_save(e1, d.c1, false);
                            ckpts.push_back(std::move(d));
                        }
                    }
                    const double ms = (now_s() - t0) * 1000.0;
                    std::printf("PP %d %d %.2f %.2f\n", done, n, ms, ms > 0 ? (done - reused) * 1000.0 / ms : 0.0);
                    std::fflush(stdout);
                });
        } else {
            while (done < n) {
                const int c = std::min(e0.CH, n - done);
                const bool last = (done + c == n);
                e0.forward_stage0(ids.data() + done, c, h_stage.data());
                e1.forward_stage1(h_stage.data(), c, nullptr, last ? 1 : 0, last);
                live.insert(live.end(), ids.begin() + done, ids.begin() + done + c);
                done += c;
                if (!last && done >= next_cp) { add_ckpt(); next_cp = ((done / 4096) + 1) * 4096; }
                const double ms = (now_s() - t0) * 1000.0;
                std::printf("PP %d %d %.2f %.2f\n", done, n, ms, ms > 0 ? (done - reused) * 1000.0 / ms : 0.0);
                std::fflush(stdout);
            }
        }
        add_ckpt();
        const double pp_ms = (now_s() - t0) * 1000.0;
        const double tg0 = now_s();
        int next = (max_new > 0) ? e1.next_token_greedy() : 2;
        int gen_cnt = 0;
        const char* finish = "length";
        if (e1.mtp.loaded) {
            mtp_begin_request(e1, ids.data(), n);
            e1.sync();
            mtp_note_tokens(e1, &next, 1);
            std::printf("T %d\n", next); std::fflush(stdout);
            ++gen_cnt;
            bool stop = (next == 2);
            if (stop) finish = "stop";
            std::vector<int32_t> em;
            const int limit = std::min(max_new, e0.o.max_ctx - n);
            while (!stop && gen_cnt < limit) {
                em.clear();
                mtp_spec_cycle(e1, next, limit - gen_cnt, em, stop, nullptr, nullptr, &e0, h_stage.data());
                for (int32_t tk : em) {
                    live.push_back(next);
                    std::printf("T %d\n", tk);
                    ++gen_cnt;
                    next = tk;
                }
                std::fflush(stdout);
                if (stop) { finish = "stop"; break; }
            }
        } else while (gen_cnt < max_new) {
            std::printf("T %d\n", next); std::fflush(stdout);
            ++gen_cnt;
            if (next == 2) { finish = "stop"; break; }
            if (gen_cnt >= max_new || e0.past + 1 >= e0.o.max_ctx) { finish = "length"; break; }
            e0.forward_stage0(&next, 1, h_stage.data());
            e1.forward_stage1(h_stage.data(), 1, nullptr, 1, true);
            live.push_back(next);
            next = e1.next_token_greedy();
        }
        const double tg_ms = (now_s() - tg0) * 1000.0;
        add_ckpt();
        std::printf("DONE %d %d %.2f %.2f %s %llu %llu %d 0 0 0 0\n", gen_cnt, n, pp_ms, tg_ms, finish,
                    e1.mtp.loaded ? static_cast<unsigned long long>(e1.mtp.accepted) : 0ull,
                    e1.mtp.loaded ? static_cast<unsigned long long>(e1.mtp.drafted) : 0ull, reused);
        std::fflush(stdout);
    }
    return 0;
}

