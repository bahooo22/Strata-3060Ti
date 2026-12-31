// ncsy: ncsy_serve_multi.cuh - part 03 of the ncsy_serve split. run_serve_multi: multi-conversation slots on
// one or two engines (per-slot checkpoints, batched decode, dual-GPU pipelined prefill when available).

int run_serve_multi(Engine& e0, Engine* e1, const ServeOpts& so, int num_slots) {
    struct MultiQueue {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> cmds;
        std::unordered_set<long long> stop_rids;
        bool stop_all = false;
        bool quit = false;
        bool eof = false;
    };
    const std::shared_ptr<MultiQueue> qp = std::make_shared<MultiQueue>();
    MultiQueue& mq = *qp;
    std::thread rd([qp]() {
        MultiQueue& q = *qp;
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "QUIT" || ln == "EXIT") {
                { std::lock_guard<std::mutex> lk(q.mu); q.quit = true; }
                q.cv.notify_all();
                break;
            }
            if (ln == "STOP") {
                { std::lock_guard<std::mutex> lk(q.mu); q.stop_all = true; }
                q.cv.notify_all();
                continue;
            }
            if (ln.rfind("STOP ", 0) == 0) {
                char* endp = nullptr;
                const long long rid = std::strtoll(ln.c_str() + 5, &endp, 10);
                if (endp != ln.c_str() + 5) {
                    { std::lock_guard<std::mutex> lk(q.mu); q.stop_rids.insert(rid); }
                    q.cv.notify_all();
                }
                continue;
            }
            if (ln.rfind("GEN ", 0) == 0) {
                { std::lock_guard<std::mutex> lk(q.mu); q.cmds.push_back(ln); }
                q.cv.notify_all();
            }
        }
        { std::lock_guard<std::mutex> lk(q.mu); q.eof = true; }
        q.cv.notify_all();
    });
    rd.detach();

    Engine& e_out = e1 ? *e1 : e0;
    const int V = e_out.V;
    const int max_ctx = e0.o.max_ctx;
    const int n_gpus = e1 ? 2 : 1;
    const int vram_exps = e1 ? (e0.n_resident + e1->n_resident) : e0.n_resident;
    const int cache_mib = static_cast<int>(((e0.ram_bytes + e0.page_bytes) + (e1 ? (e1->ram_bytes + e1->page_bytes) : 0ull)) >> 20);
    const bool solo_mtp = solo_mtp_enabled() && e_out.mtp.loaded && e_out.mtp.rb_ready && (!e1 || e0.mtp.rb_ready);
    std::printf("INFO engine=ncsy-serve-0 arch=nemochonk backend=sycl gpus=%d blocks=%d vocab=%d chunk=%d vram_experts=%d/%d expert_slots=%d experts=%d expert_cache_mib=%d mtp=%d images=0 prefix_cache=%d\n",
                n_gpus, static_cast<int>(e0.lids.size()), V, e0.CH, vram_exps, static_cast<int>(e0.ents.size()),
                vram_exps, static_cast<int>(e0.ents.size()), cache_mib, solo_mtp ? 1 : 0, so.prefix_cache ? 1 : 0);
    std::printf("READY %d stop multi=%d\n", max_ctx, num_slots);
    std::fflush(stdout);
    if (solo_mtp) {
        std::fprintf(stderr, "[ncsy] solo-decode DMTP-5 active in multi-slot serve (default ON; NCSY_SOLO_MTP=0 to disable)\n");
        std::fflush(stderr);
    }

    struct SlotCkpt {
        Ckpt c0, c1;
        uint64_t used = 0;
    };
    struct ServeSlot {
        enum State { IDLE, PREFILL, DECODE };
        int idx = 0;
        State state = IDLE;
        std::vector<int> live;
        std::vector<SlotCkpt> ckpts;
        uint64_t last_used = 0;
        uint64_t admitted_seq = 0;

        long long rid = -1;
        int max_new = 0;
        float temp = 0.f, top_p = 1.f, min_p = 0.005f;
        int top_k = 0;
        std::mt19937_64 rng;
        std::vector<int32_t> prompt_ids;
        int reused = 0;
        int pp_done = 0;
        int next_cp = 4096;
        double t_pp0 = 0.0, t_last_pp = 0.0, pp_ms = 0.0;
        double t_tg0 = 0.0;
        int gen_cnt = 0;
        int32_t next_tok = 0;
        uint64_t mtp_accepted = 0, mtp_drafted = 0;
    };

    std::vector<ServeSlot> slots(static_cast<size_t>(num_slots));
    for (int s = 0; s < num_slots; ++s) {
        slots[static_cast<size_t>(s)].idx = s;
        e0.reset_slot(s);
        if (e1) e1->reset_slot(s);
    }
    GpuSampler gsampler;
    gsampler.init(e_out);
    const bool pipe_pp = e1 != nullptr && pipe_pp_enabled();
    PinnedStageBuf h_stage;
    if (e1) {
        h_stage.init(e0.q, static_cast<size_t>(std::max(e0.CH, e1->CH)) * 3 * e0.D, pipe_pp ? 2 : 1);
        if (pipe_pp) {
            std::fprintf(stderr, "[ncsy] pipelined dual-GPU prefill enabled (NCSY_PIPE_PP=1, pinned=%d)\n", h_stage.p[0] ? 1 : 0);
            std::fflush(stderr);
        }
    }

    uint64_t tick = 0;
    uint64_t admit_seq = 0;
    int mtp_owner_slot = -1;
    std::vector<int32_t> mtp_em;
    const int ckpt_cap_per_slot = std::max(2, std::min(so.max_ckpts, 4));

    auto prune_slot = [&](ServeSlot& sl) {
        sl.ckpts.erase(std::remove_if(sl.ckpts.begin(), sl.ckpts.end(), [&](const SlotCkpt& d) {
            return d.c0.toks.size() > sl.live.size() || lcp(d.c0.toks, sl.live, d.c0.toks.size()) != d.c0.toks.size();
        }), sl.ckpts.end());
    };
    auto add_ckpt_slot = [&](ServeSlot& sl) {
        if (!so.prefix_cache || sl.live.size() < 16) return;
        const size_t cur_past = static_cast<size_t>(e0.slots[static_cast<size_t>(sl.idx)].past);
        if (cur_past < 16 || cur_past > sl.live.size()) return;
        for (auto& d : sl.ckpts) {
            if (d.c0.toks.size() == cur_past && lcp(d.c0.toks, sl.live, cur_past) == cur_past) {
                d.used = ++tick;
                return;
            }
        }
        if (static_cast<int>(sl.ckpts.size()) >= ckpt_cap_per_slot) {
            auto it = std::min_element(sl.ckpts.begin(), sl.ckpts.end(),
                                       [](const SlotCkpt& a, const SlotCkpt& b) { return a.used < b.used; });
            sl.ckpts.erase(it);
        }
        SlotCkpt d;
        d.c0.toks.assign(sl.live.begin(), sl.live.begin() + static_cast<ptrdiff_t>(cur_past));
        ckpt_save_slot(e0, sl.idx, d.c0);
        if (e1) {
            d.c1.toks = d.c0.toks;
            ckpt_save_slot(*e1, sl.idx, d.c1);
        }
        d.used = ++tick;
        sl.ckpts.push_back(std::move(d));
    };

    auto finish_slot = [&](ServeSlot& sl, const char* reason) {
        const double tg_ms = (sl.state == ServeSlot::DECODE) ? (now_s() - sl.t_tg0) * 1000.0 : 0.0;
        if (sl.state == ServeSlot::PREFILL) {
            sl.pp_ms = (now_s() - sl.t_pp0) * 1000.0;
            sl.live.resize(static_cast<size_t>(sl.pp_done));
            prune_slot(sl);
        } else if (sl.state == ServeSlot::DECODE) {
            add_ckpt_slot(sl);
        }
        std::printf("DONE %lld %d %d %.2f %.2f %s %llu %llu %d 0 0 0 0\n",
                    sl.rid, sl.gen_cnt, static_cast<int>(sl.prompt_ids.size()),
                    sl.pp_ms, tg_ms, reason,
                    static_cast<unsigned long long>(sl.mtp_accepted),
                    static_cast<unsigned long long>(sl.mtp_drafted), sl.reused);
        std::fflush(stdout);
        if (mtp_owner_slot == sl.idx) mtp_owner_slot = -1;
        sl.state = ServeSlot::IDLE;
        sl.rid = -1;
        sl.prompt_ids.clear();
        sl.mtp_accepted = 0;
        sl.mtp_drafted = 0;
        sl.last_used = ++tick;
    };

    auto any_active = [&]() -> bool {
        for (const auto& sl : slots) if (sl.state != ServeSlot::IDLE) return true;
        return false;
    };

    auto sample_row = [&](int row, ServeSlot& sl) -> int {
        if (sl.temp <= 0.f) {
            argmax_rows(e_out.q, e_out.logits + static_cast<size_t>(row) * V, V, e_out.am_d, 1);
            int32_t tok = 0;
            e_out.q.memcpy(&tok, e_out.am_d, sizeof(int32_t)).wait();
            return tok;
        }
        return gsampler.sample_one_at(e_out, row, sl.temp, sl.top_p, sl.min_p, sl.top_k, sl.rng);
    };

    try {
        for (;;) {
            std::deque<std::string> incoming;
            std::unordered_set<long long> stops;
            bool stop_all = false;
            bool quit = false;
            {
                std::unique_lock<std::mutex> lk(mq.mu);
                if (!any_active() && mq.cmds.empty() && !mq.quit && !mq.eof) {
                    mq.cv.wait(lk, [&]() { return !mq.cmds.empty() || !mq.stop_rids.empty() || mq.stop_all || mq.quit || mq.eof; });
                }
                if (mq.quit || (mq.eof && mq.cmds.empty() && !any_active())) {
                    quit = true;
                } else {
                    incoming.swap(mq.cmds);
                    stops.swap(mq.stop_rids);
                    stop_all = mq.stop_all;
                    mq.stop_all = false;
                }
            }
            if (quit) break;

            // 1. Apply STOP / STOP <rid> to active slots
            if (stop_all) {
                for (auto& sl : slots) {
                    if (sl.state != ServeSlot::IDLE) finish_slot(sl, "stopped");
                }
            } else if (!stops.empty()) {
                for (auto& sl : slots) {
                    if (sl.state != ServeSlot::IDLE && stops.erase(sl.rid)) {
                        finish_slot(sl, "stopped");
                    }
                }
            }

            // 2. Admit incoming GEN commands into IDLE slots
            for (const std::string& line : incoming) {
                std::istringstream iss(line.substr(4));
                std::string mn;
                if (!(iss >> mn)) { std::printf("ERR invalid_max_new\n"); std::fflush(stdout); continue; }
                int max_new = std::max(0, std::atoi(mn.c_str()));
                float temp = 0.f, top_p = 1.f, min_p = 0.005f;
                int top_k = 0;
                uint64_t seed = 0;
                bool has_seed = false, prefill_only = false, has_img = false;
                long long rid = -1;
                std::string tok, csv;
                while (iss >> tok) {
                    const size_t eq = tok.find('=');
                    if (eq == std::string::npos) { csv = tok; continue; }
                    const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
                    if (k == "temperature" || k == "temp") temp = static_cast<float>(std::atof(v.c_str()));
                    else if (k == "top_p") top_p = static_cast<float>(std::atof(v.c_str()));
                    else if (k == "min_p") min_p = static_cast<float>(std::atof(v.c_str()));
                    else if (k == "top_k") top_k = std::atoi(v.c_str());
                    else if (k == "rid" && !v.empty()) {
                        char* endp = nullptr;
                        const long long rv = std::strtoll(v.c_str(), &endp, 10);
                        if (endp != v.c_str() && *endp == '\0') rid = rv;
                    }
                    else if (k == "seed" && !v.empty()) {
                        char* endp = nullptr;
                        const unsigned long long uv = std::strtoull(v.c_str(), &endp, 10);
                        if (endp != v.c_str() && *endp == '\0') { seed = static_cast<uint64_t>(uv); has_seed = true; }
                    }
                    else if (k == "prefill") prefill_only = std::atoi(v.c_str()) != 0;
                    else if (k == "image") has_img = true;
                }
                if (prefill_only) max_new = 0;
                if (rid < 0) {
                    std::printf("ERR GEN needs rid=<id>\n");
                    std::fflush(stdout);
                    continue;
                }
                std::vector<int32_t> ids;
                {
                    const char* p = csv.c_str();
                    char* endp = nullptr;
                    while (*p) {
                        const long v = std::strtol(p, &endp, 10);
                        if (endp == p) { ids.clear(); break; }
                        ids.push_back(static_cast<int32_t>(v));
                        p = endp;
                        if (*p == ',') ++p;
                    }
                }
                auto emit_req_err = [&](const char* code) {
                    std::printf("ERR %lld %s\n", rid, code);
                    std::printf("DONE %lld 0 %d 0.00 0.00 cancel 0 0 0 0 0 0 0\n", rid, static_cast<int>(ids.size()));
                    std::fflush(stdout);
                };
                if (ids.empty()) { emit_req_err("empty_prompt"); continue; }
                bool bad = false;
                for (int t : ids) if (t < 0 || t >= V) { bad = true; break; }
                if (bad) { emit_req_err("bad_token"); continue; }
                if (has_img) { emit_req_err("images_not_enabled"); continue; }
                if (static_cast<int>(ids.size()) >= max_ctx) { emit_req_err("prompt_exceeds_ctx"); continue; }
                if (stops.erase(rid)) {
                    std::printf("DONE %lld 0 %d 0.00 0.00 stopped 0 0 0 0 0 0 0\n", rid, static_cast<int>(ids.size()));
                    std::fflush(stdout);
                    continue;
                }

                // Choose best IDLE slot: longest prefix cache match first, then LRU idle slot
                int pick_s = -1;
                size_t best_match = 0;
                int best_ckpt_idx = -1;
                uint64_t best_lru = UINT64_MAX;
                for (int s = 0; s < num_slots; ++s) {
                    const ServeSlot& sl = slots[static_cast<size_t>(s)];
                    if (sl.state != ServeSlot::IDLE) continue;
                    size_t match_len = 0;
                    int ck_idx = -1;
                    if (so.prefix_cache) {
                        for (size_t i = 0; i < sl.ckpts.size(); ++i) {
                            const size_t L = sl.ckpts[i].c0.toks.size();
                            if (L < ids.size() && lcp(sl.ckpts[i].c0.toks, ids, L) == L && L > match_len) {
                                match_len = L;
                                ck_idx = static_cast<int>(i);
                            }
                        }
                    }
                    if (pick_s < 0 || match_len > best_match || (match_len == best_match && sl.last_used < best_lru)) {
                        pick_s = s;
                        best_match = match_len;
                        best_ckpt_idx = ck_idx;
                        best_lru = sl.last_used;
                    }
                }
                if (pick_s < 0) {
                    emit_req_err("no free conversation");
                    continue;
                }

                ServeSlot& sl = slots[static_cast<size_t>(pick_s)];
                sl.rid = rid;
                sl.admitted_seq = ++admit_seq;
                sl.max_new = max_new;
                sl.temp = temp;
                sl.top_p = top_p;
                sl.min_p = min_p;
                sl.top_k = top_k;
                sl.rng.seed(has_seed ? seed : ncsy_random_seed());
                sl.prompt_ids = std::move(ids);
                sl.gen_cnt = 0;
                sl.mtp_accepted = 0;
                sl.mtp_drafted = 0;
                sl.pp_ms = 0.0;
                sl.t_pp0 = now_s();
                sl.t_last_pp = sl.t_pp0;

                if (best_ckpt_idx >= 0) {
                    SlotCkpt& ck = sl.ckpts[static_cast<size_t>(best_ckpt_idx)];
                    ck.used = ++tick;
                    ckpt_restore_slot(e0, sl.idx, ck.c0);
                    if (e1) ckpt_restore_slot(*e1, sl.idx, ck.c1);
                    sl.reused = static_cast<int>(best_match);
                    sl.live.resize(best_match);
                    prune_slot(sl);
                } else {
                    e0.reset_slot(sl.idx);
                    if (e1) e1->reset_slot(sl.idx);
                    sl.reused = 0;
                    sl.live.clear();
                    sl.ckpts.clear();
                }
                sl.pp_done = sl.reused;
                sl.next_cp = ((sl.pp_done / 4096) + 1) * 4096;
                sl.state = ServeSlot::PREFILL;
                std::printf("PP %lld %d %d 0.00 0.00 %d\n",
                            sl.rid, sl.pp_done, static_cast<int>(sl.prompt_ids.size()), sl.reused);
                std::fflush(stdout);
            }

            // 3. Advance prefill for the earliest-arriving (FIFO) PREFILL slot:
            //    - With NCSY_PIPE_PP=1 (dual-GPU): prefill has priority and runs pipelined across both GPUs.
            //      If DECODE slots are parked in VRAM and a prompt exceeds NCSY_PIPE_SLICE_MS (default 4s),
            //      yield briefly to a batched DECODE slice (up to 1s) so streaming clients never time out.
            //    - Default (NCSY_PIPE_PP=0): one chunk per tick interleaved with active DECODE slots.
            bool any_decode = false;
            for (const auto& s : slots) {
                if (s.state == ServeSlot::DECODE) { any_decode = true; break; }
            }
            int pick_pf = -1;
            for (size_t i = 0; i < slots.size(); ++i) {
                if (slots[i].state != ServeSlot::PREFILL) continue;
                if (pick_pf < 0 || slots[i].admitted_seq < slots[static_cast<size_t>(pick_pf)].admitted_seq) {
                    pick_pf = static_cast<int>(i);
                }
            }
            const double slice_ms = pipe_slice_ms();
            bool did_prefill = false;
            bool slice_expired = false;
            if (pick_pf >= 0) {
                ServeSlot& sl = slots[static_cast<size_t>(pick_pf)];
                did_prefill = true;
                const int n = static_cast<int>(sl.prompt_ids.size());
                bool last = false;
                double ms = 0.0;
                e0.bind_slot(sl.idx);
                if (e1) e1->bind_slot(sl.idx);

                if (e1 && pipe_pp && (n - sl.pp_done) > 256) {
                    const double burst_t0 = now_s();
                    int prod_chunks = 0;
                    prefill_dual_pipelined(
                        e0, *e1, h_stage, sl.prompt_ids, n, sl.pp_done, sl.next_cp, so.prefix_cache,
                        [&]() {
                            {
                                std::lock_guard<std::mutex> lk(mq.mu);
                                if (mq.quit || mq.stop_all || mq.stop_rids.count(sl.rid) != 0) return true;
                            }
                            if (any_decode && slice_ms > 0.0 && prod_chunks > 0 && (now_s() - burst_t0) * 1000.0 >= slice_ms) {
                                slice_expired = true;
                                return true;
                            }
                            ++prod_chunks;
                            return false;
                        },
                        [&](int done_after) {
                            auto ck = std::make_unique<Ckpt>();
                            ck->toks.assign(sl.prompt_ids.begin(), sl.prompt_ids.begin() + static_cast<ptrdiff_t>(done_after));
                            ckpt_save_slot(e0, sl.idx, *ck);
                            return ck;
                        },
                        [&](int chunk_start, int chunk_len, bool chunk_last, std::unique_ptr<Ckpt> ck0) {
                            sl.live.insert(sl.live.end(),
                                           sl.prompt_ids.begin() + chunk_start,
                                           sl.prompt_ids.begin() + chunk_start + chunk_len);
                            sl.pp_done = chunk_start + chunk_len;
                            if (ck0 && so.prefix_cache && ck0->toks.size() >= 16) {
                                const size_t cp_len = ck0->toks.size();
                                bool exists = false;
                                for (auto& d : sl.ckpts) {
                                    if (d.c0.toks.size() == cp_len && lcp(d.c0.toks, sl.live, cp_len) == cp_len) {
                                        d.used = ++tick;
                                        exists = true;
                                        break;
                                    }
                                }
                                if (!exists) {
                                    if (static_cast<int>(sl.ckpts.size()) >= ckpt_cap_per_slot) {
                                        auto it = std::min_element(sl.ckpts.begin(), sl.ckpts.end(),
                                                                   [](const SlotCkpt& a, const SlotCkpt& b) { return a.used < b.used; });
                                        sl.ckpts.erase(it);
                                    }
                                    SlotCkpt d;
                                    d.c0 = std::move(*ck0);
                                    d.c1.toks = d.c0.toks;
                                    ckpt_save_slot(*e1, sl.idx, d.c1);
                                    d.used = ++tick;
                                    sl.ckpts.push_back(std::move(d));
                                }
                            }
                            const double nw = now_s();
                            ms = (nw - sl.t_pp0) * 1000.0;
                            if (nw - sl.t_last_pp > 0.25 || chunk_last) {
                                std::printf("PP %lld %d %d %.2f %.2f %d\n",
                                            sl.rid, sl.pp_done, n, ms,
                                            (sl.pp_done - sl.reused) / std::max(1e-9, nw - sl.t_pp0), sl.reused);
                                std::fflush(stdout);
                                sl.t_last_pp = nw;
                            }
                        });
                    last = (sl.pp_done == n);
                    ms = (now_s() - sl.t_pp0) * 1000.0;
                } else {
                    int c = std::min(e0.CH, n - sl.pp_done);
                    if (so.prefix_cache) {
                        const int to4k = sl.next_cp - sl.pp_done;
                        if (to4k > 0 && to4k < c) c = to4k;
                    }
                    last = (sl.pp_done + c == n);
                    if (e1) {
                        e0.forward_stage0(sl.prompt_ids.data() + sl.pp_done, c, h_stage.data());
                        e1->forward_stage1(h_stage.data(), c, nullptr, last ? 1 : 0, last);
                        if (last) e1->sync();
                    } else {
                        e0.prefill_chunk(sl.prompt_ids.data() + sl.pp_done, c, last, last ? 1 : 0);
                        e0.sync();
                    }
                    sl.live.insert(sl.live.end(),
                                   sl.prompt_ids.begin() + sl.pp_done,
                                   sl.prompt_ids.begin() + sl.pp_done + c);
                    sl.pp_done += c;
                    if (!last && sl.pp_done >= sl.next_cp) {
                        add_ckpt_slot(sl);
                        sl.next_cp = ((sl.pp_done / 4096) + 1) * 4096;
                    }
                    const double nw = now_s();
                    ms = (nw - sl.t_pp0) * 1000.0;
                    if (nw - sl.t_last_pp > 0.25 || last) {
                        std::printf("PP %lld %d %d %.2f %.2f %d\n",
                                    sl.rid, sl.pp_done, n, ms,
                                    (sl.pp_done - sl.reused) / std::max(1e-9, nw - sl.t_pp0), sl.reused);
                        std::fflush(stdout);
                        sl.t_last_pp = nw;
                    }
                }
                if (last) {
                    sl.pp_ms = ms;
                    add_ckpt_slot(sl);
                    if (sl.max_new <= 0) {
                        std::printf("DONE %lld 0 %d %.2f 0.00 length 0 0 %d 0 0 0 0\n",
                                    sl.rid, n, sl.pp_ms, sl.reused);
                        std::fflush(stdout);
                        sl.state = ServeSlot::IDLE;
                        sl.rid = -1;
                        sl.prompt_ids.clear();
                        sl.last_used = ++tick;
                    } else {
                        sl.t_tg0 = now_s();
                        sl.next_tok = sample_row(0, sl);
                        std::printf("T %lld %d\n", sl.rid, sl.next_tok);
                        std::fflush(stdout);
                        sl.gen_cnt = 1;
                        if (sl.next_tok == 2) {
                            sl.state = ServeSlot::DECODE;
                            finish_slot(sl, "stop");
                        } else if (sl.gen_cnt >= sl.max_new || e0.slots[static_cast<size_t>(sl.idx)].past + 1 >= max_ctx) {
                            sl.state = ServeSlot::DECODE;
                            finish_slot(sl, "length");
                        } else {
                            sl.state = ServeSlot::DECODE;
                        }
                    }
                }
            }
            // With NCSY_PIPE_PP=1, loop back to handle STOP / admit newly arrived GENs / drain any remaining PREFILLs
            // before resuming batched DECODE — unless the PP time slice expired while DECODE slots are parked.
            if (pipe_pp && did_prefill && !slice_expired) continue;

            // 4. Batched decode step(s) for ALL active DECODE slots together!
            //    When yielding from a long prefill slice, give parked DECODE slots slice_ms / num_slots
            //    (equal slot-time fairness: 1 PP slot vs batched DECODE slots) so streaming clients stay alive
            //    and short parked decodes can finish and free their slots.
            const double dec_t0 = now_s();
            const double dec_budget_ms = slice_expired ? (slice_ms / static_cast<double>(std::max(1, num_slots))) : 0.0;
            for (;;) {
                int dec_slots[Engine::kMaxParallel];
                int32_t dec_toks[Engine::kMaxParallel];
                int B = 0;
                for (auto& sl : slots) {
                    if (sl.state != ServeSlot::DECODE) continue;
                    dec_slots[B] = sl.idx;
                    dec_toks[B] = sl.next_tok;
                    ++B;
                }
                if (B == 0) break;
                if (solo_mtp && B == 1 && !slice_expired) {
                    ServeSlot& sl = slots[static_cast<size_t>(dec_slots[0])];
                    e0.bind_slot(sl.idx);
                    if (e1) e1->bind_slot(sl.idx);
                    const int cur_past = e0.slots[static_cast<size_t>(sl.idx)].past;
                    const int budget = std::min(sl.max_new - sl.gen_cnt, max_ctx - cur_past - 1);
                    if (budget <= 0) {
                        finish_slot(sl, "length");
                        break;
                    }
                    if (mtp_owner_slot != sl.idx) {
                        e_out.mtp.reset_ring(0);
                        mtp_begin_request(e_out, sl.live.data(), static_cast<int>(sl.live.size()));
                        e_out.sync();
                        mtp_note_tokens(e_out, &sl.next_tok, 1);
                        e_out.mtp.cal_plain_left = std::max(e_out.mtp.cal_plain_left, 1);
                        mtp_owner_slot = sl.idx;
                    }
                    const uint64_t acc0 = e_out.mtp.accepted;
                    const uint64_t dr0 = e_out.mtp.drafted;
                    mtp_em.clear();
                    bool stop = false;
                    bool batch_ok = false;
                    std::function<void(int)> prep_fn;
                    std::function<int(int)> sample_fn;
                    if (sl.temp > 0.f) {
                        prep_fn = [&](int T) {
                            batch_ok = gsampler.prepare_batch(e_out, T, sl.temp, sl.top_p, sl.min_p, sl.top_k);
                        };
                        sample_fn = [&](int r) {
                            return batch_ok
                                ? gsampler.sample_prepared_row(e_out, r, sl.temp, sl.top_p, sl.min_p, sl.top_k, sl.rng)
                                : gsampler.sample_row_cpu(e_out, r, sl.temp, sl.top_p, sl.min_p, sl.top_k, sl.rng);
                        };
                    }
                    mtp_spec_cycle(e_out, sl.next_tok, budget, mtp_em, stop, prep_fn, sample_fn,
                                   e1 ? &e0 : nullptr, e1 ? h_stage.data() : nullptr);
                    sl.mtp_accepted += (e_out.mtp.accepted - acc0);
                    sl.mtp_drafted += (e_out.mtp.drafted - dr0);
                    for (int32_t tk : mtp_em) {
                        sl.live.push_back(sl.next_tok);
                        std::printf("T %lld %d\n", sl.rid, tk);
                        ++sl.gen_cnt;
                        sl.next_tok = tk;
                    }
                    std::fflush(stdout);
                    if (stop) {
                        finish_slot(sl, "stop");
                    } else if (sl.gen_cnt >= sl.max_new || e0.slots[static_cast<size_t>(sl.idx)].past + 1 >= max_ctx) {
                        finish_slot(sl, "length");
                    }
                    break;
                }
                mtp_owner_slot = -1;
                for (int b = 0; b < B; ++b) {
                    slots[static_cast<size_t>(dec_slots[b])].live.push_back(dec_toks[b]);
                }
                if (e1) {
                    e0.forward_stage0_multi(dec_slots, dec_toks, B, h_stage.data());
                    e1->forward_stage1_multi(dec_slots, h_stage.data(), B);
                } else {
                    e0.forward_multi(dec_slots, dec_toks, B);
                }
                bool any_greedy = false;
                for (int b = 0; b < B; ++b) {
                    if (slots[static_cast<size_t>(dec_slots[b])].temp <= 0.f) { any_greedy = true; break; }
                }
                int32_t greedy_ids[Engine::kMaxParallel] = {};
                if (any_greedy) {
                    argmax_rows(e_out.q, e_out.logits, V, e_out.am_d, B);
                    e_out.q.memcpy(greedy_ids, e_out.am_d, static_cast<size_t>(B) * sizeof(int32_t)).wait();
                }
                for (int b = 0; b < B; ++b) {
                    ServeSlot& sl = slots[static_cast<size_t>(dec_slots[b])];
                    sl.next_tok = (sl.temp <= 0.f)
                        ? greedy_ids[b]
                        : gsampler.sample_one_at(e_out, b, sl.temp, sl.top_p, sl.min_p, sl.top_k, sl.rng);
                    std::printf("T %lld %d\n", sl.rid, sl.next_tok);
                    ++sl.gen_cnt;
                    if (sl.next_tok == 2) {
                        finish_slot(sl, "stop");
                    } else if (sl.gen_cnt >= sl.max_new || e0.slots[static_cast<size_t>(sl.idx)].past + 1 >= max_ctx) {
                        finish_slot(sl, "length");
                    }
                }
                std::fflush(stdout);
                if (!slice_expired || (now_s() - dec_t0) * 1000.0 >= dec_budget_ms) break;
                bool has_ctrl = false;
                {
                    std::lock_guard<std::mutex> lk(mq.mu);
                    has_ctrl = mq.quit || mq.stop_all || !mq.stop_rids.empty();
                }
                if (has_ctrl) break;
            }
        }
    } catch (const std::exception& ex) {
        std::printf("ERR engine_failed %s\n", ex.what());
        std::fflush(stdout);
        std::fprintf(stderr, "[ncsy] serve-multi: %s\n", ex.what());
        std::fflush(stderr);
        std::_Exit(1);
    }
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(0);
}

