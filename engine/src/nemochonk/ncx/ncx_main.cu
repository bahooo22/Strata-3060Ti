// ncx: ncx_main.cu
#include "ncx_main_part01.cuh"
#include "ncx_main_part02.cuh"
#include "ncx_main_part03.cuh"
#include "ncx_main_part04.cuh"
#include "ncx_main_part05.cuh"
#include "ncx_main_part06.cuh"
#include "ncx_main_part07.cuh"
#include "ncx_main_part08.cuh"
#include "ncx_main_part09.cuh"
#include "ncx_main_part10.cuh"
            uint64_t bytes = 0;
            for (int v : ids) bytes += e.pack.expert(3, v).bytes;
            cudaEvent_t a, b;
            CK(cudaEventCreate(&a));
            CK(cudaEventCreate(&b));
            for (int w = 0; w < 5; ++w) ncx::launch_routed_experts(e.d_exp + 3 * NEXP, e.d_topk_ids, e.d_topk_wts, e.d_latent, Tk, TOPK, CLAMP, e.d_e8p, e.xs, e.d_zroute, e.st);
            CK(cudaEventRecord(a, e.st));
            const int it = 100;
            for (int w = 0; w < it; ++w) ncx::launch_routed_experts(e.d_exp + 3 * NEXP, e.d_topk_ids, e.d_topk_wts, e.d_latent, Tk, TOPK, CLAMP, e.d_e8p, e.xs, e.d_zroute, e.st);
            CK(cudaEventRecord(b, e.st));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            std::printf("kbench T=%d %-8s %zu pairs, %.2f MB of slabs: %.1f us/layer-call = %.0f GB/s\n", Tk, c.name, ids.size(), bytes / 1e6, 1000.0 * ms / it,
                        (double)bytes / (1e-3 * ms / it) / 1e9);
            {   // streaming upper bound: the same slabs read with plain 16-byte loads
                std::vector<uint32_t> nb(ids.size());
                for (size_t i = 0; i < ids.size(); ++i) nb[i] = e.pack.expert(3, ids[i]).bytes;
                uint32_t* d_nb = nullptr;
                unsigned long long* d_sink = nullptr;
                CK(cudaMalloc(&d_nb, nb.size() * 4));
                CK(cudaMalloc(&d_sink, 8));
                CK(cudaMemcpy(d_nb, nb.data(), nb.size() * 4, cudaMemcpyHostToDevice));
                for (int bx : {8, 16, 32}) {
                    cudaEvent_t s0, s1;
                    CK(cudaEventCreate(&s0)); CK(cudaEventCreate(&s1));
                    for (int w = 0; w < 5; ++w) ncx::launch_stream_slabs(e.d_exp + 3 * NEXP, e.d_topk_ids, (int)ids.size(), d_nb, d_sink, bx, e.st);
                    CK(cudaEventRecord(s0, e.st));
                    for (int w = 0; w < 100; ++w) ncx::launch_stream_slabs(e.d_exp + 3 * NEXP, e.d_topk_ids, (int)ids.size(), d_nb, d_sink, bx, e.st);
                    CK(cudaEventRecord(s1, e.st));
                    CK(cudaEventSynchronize(s1));
                    float sm = 0;
                    CK(cudaEventElapsedTime(&sm, s0, s1));
                    std::printf("      stream-only (16 B loads, %d blocks per slab): %.1f us = %.0f GB/s\n", bx, 10.0 * sm, (double)bytes / (1e-5 * sm) / 1e9);
                }
                CK(cudaFree(d_nb)); CK(cudaFree(d_sink));
            }
            cudaEvent_t e0, e1, e2, e3;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventCreate(&e2)); CK(cudaEventCreate(&e3));
            float t_w1 = 0, t_w2 = 0, t_c = 0;
            const int it2 = 100;
            ncx::launch_expert_prep(e.d_latent, Tk, e.xs, e.st);
            for (int mode = 1; mode <= 2; ++mode) {
                ncx::g_expert_mode = mode;
                float tm = 0;
                for (int w = 0; w < it2; ++w) {
                    CK(cudaEventRecord(e0, e.st));
                    ncx::launch_expert_pairs(e.d_exp + 3 * NEXP, e.d_topk_ids, nullptr, Tk * TOPK, TOPK, CLAMP, e.d_e8p, e.xs, e.st);
                    CK(cudaEventRecord(e1, e.st));
                    CK(cudaEventSynchronize(e1));
                    float a1 = 0;
                    CK(cudaEventElapsedTime(&a1, e0, e1));
                    tm += a1;
                }
                (mode == 1 ? t_w1 : t_w2) = tm;
            }
            ncx::g_expert_mode = 0;
            {
                for (int w = 0; w < it2; ++w) {
                    CK(cudaEventRecord(e0, e.st));
                    ncx::launch_expert_combine(e.xs.y, e.d_topk_wts, Tk, TOPK, e.d_zroute, e.st);
                    CK(cudaEventRecord(e1, e.st));
                    CK(cudaEventSynchronize(e1));
                    float a1 = 0;
                    CK(cudaEventElapsedTime(&a1, e0, e1));
                    t_c += a1;
                }
            }
            std::printf("      w1 alone %.1f us, w2 alone %.1f us, combine alone %.1f us (event-timed one launch at a time)\n", 1000.0 * t_w1 / it2, 1000.0 * t_w2 / it2, 1000.0 * t_c / it2);
            (void)e2; (void)e3;
        }
        return 0;
    }
    if (cmd == "spec") {
        // spec --dmtp5 PACK --prompts prompts.json --first-prompt A --max-prompts N --gen G: plain vs DMTP-5 greedy on the same prompts
        if (!e.mtp.loaded) { std::fprintf(stderr, "spec needs --dmtp5\n"); return 1; }
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        int done = 0;
        double tp = 0, ts = 0;
        uint64_t ntp = 0, nts = 0, same = 0, cmp = 0;
        for (size_t pi = (size_t)first; pi < j.arr.size() && done < max_prompts; ++pi, ++done) {
            std::vector<int> ids;
            for (auto& v : j.arr[pi].get("ids")->arr) ids.push_back((int)v.i64());
            const std::string id = j.arr[pi].get("id") ? j.arr[pi].get("id")->str : std::to_string(pi);
            std::vector<int> o1, o2;
            CK(cudaDeviceSynchronize());
            double t0 = now_s();
            e.spec_generate(ids, gen, o1, false);
            double t1 = now_s();
            e.mtp.cycles = e.mtp.drafted = e.mtp.accepted = e.mtp.emitted = 0;
            e.mtp.t_draft = e.mtp.t_verify = e.mtp.t_post = 0;
            e.pacc.clear();
            e.ht_sync = e.ht_host = 0; e.ht_n = 0;
            e.spec_generate(ids, gen, o2, true);
            if (e.prof) { std::fprintf(stderr, "[prof] DMTP5 run of %s: per cycle (%llu cycles)\n", id.c_str(), (unsigned long long)e.mtp.cycles); e.pprint((int)std::max<uint64_t>(1, e.mtp.cycles)); }
            double t2 = now_s();
            size_t k = 0;
            while (k < o1.size() && k < o2.size() && o1[k] == o2[k]) ++k;
            tp += t1 - t0; ts += t2 - t1; ntp += o1.size(); nts += o2.size(); same += k; cmp += std::min(o1.size(), o2.size());
            std::printf("SPEC %-18s plain %3zu tok %.3fs (%.1f t/s) | dmtp5 %3zu tok %.3fs (%.1f t/s) | same prefix %zu/%zu | cycles %llu drafted %llu accepted %llu tau %.2f\n", id.c_str(),
                        o1.size(), t1 - t0, o1.size() / (t1 - t0), o2.size(), t2 - t1, o2.size() / (t2 - t1), k, std::min(o1.size(), o2.size()),
                        (unsigned long long)e.mtp.cycles, (unsigned long long)e.mtp.drafted, (unsigned long long)e.mtp.accepted,
                        e.mtp.cycles ? (double)e.mtp.emitted / (double)e.mtp.cycles : 0.0);
            std::fflush(stdout);
        }
        std::printf("SPEC phases of the last prompt: draft %.1f ms, verify %.1f ms, post %.1f ms per cycle (%llu cycles)\n", 1e3 * e.mtp.t_draft / std::max<uint64_t>(1, e.mtp.cycles), 1e3 * e.mtp.t_verify / std::max<uint64_t>(1, e.mtp.cycles), 1e3 * e.mtp.t_post / std::max<uint64_t>(1, e.mtp.cycles), (unsigned long long)e.mtp.cycles);
        std::printf("SPEC TOTAL plain %.1f tok/s, dmtp5 %.1f tok/s (x%.2f), prefix agreement %.1f%%\n", ntp / tp, nts / ts, (nts / ts) / (ntp / tp), 100.0 * same / std::max<uint64_t>(1, cmp));
        return 0;
    }
    if (cmd == "longctx") {
        // longctx --prompts prompts.json --ids 131072,262144,524288,1048576 --gen 32 --ctx N [--out file.json] (nc-spark lane)
        // ONE prefill pass over a long context with checkpoints: at each size the prefill rate of the segment just done, the decode
        // rate at that depth, the elastic KV mapped (NCX_ELASTIC_KV=1) and the device's used memory; at the end reset() gives the KV back.
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        std::vector<int> corpus;
        for (auto& pj : j.arr) for (auto& v : pj.get("ids")->arr) corpus.push_back((int)v.i64());
        std::vector<int> sizes = parse_ids(ids_s.empty() ? "131072" : ids_s);
        auto kv_line = [&](const char* what, int at) {
            size_t fb = 0, tb = 0;
            ncx_mem_info(&fb, &tb);
            std::fprintf(stderr, "[long] %s at pos %d: KV mapped %.3f GiB (elastic %s), device used %.2f GiB of %.2f GiB\n", what, at,
                         e.kv_arena.mapped_bytes() / 1073741824.0, e.kv_elastic ? "on" : "off", (tb - fb) / 1073741824.0, tb / 1073741824.0);
        };
        std::string res = "[";
        e.reset();
        kv_line("start", 0);
        for (int sz : sizes) {
            if (sz > e.max_ctx) { std::fprintf(stderr, "[long] size %d exceeds --ctx %d, stopped\n", sz, e.max_ctx); break; }
            const int seg0 = e.pos;
            e.pacc.clear();
            CK(cudaDeviceSynchronize());
            const double t0 = now_s();
            double tp = t0;
            int pp = e.pos, last_t = 0;
            std::vector<int> ids((size_t)tmax);
            while (e.pos < sz) {
                const int T = std::min(tmax, sz - e.pos);
                for (int i = 0; i < T; ++i) ids[(size_t)i] = corpus[(size_t)(e.pos + i) % corpus.size()];
                e.forward(ids.data(), T);
                last_t = T;
                if (e.pos / 32768 != pp / 32768 && e.pos < sz) {
                    CK(cudaDeviceSynchronize());
                    const double tn = now_s();
                    std::fprintf(stderr, "[long] pos %d: last %d tokens at %.1f tok/s\n", e.pos, e.pos - pp, (e.pos - pp) / (tn - tp));
                    tp = tn;
                    pp = e.pos;
                }
            }
            e.logits(last_t - 1, 1);
            CK(cudaDeviceSynchronize());
            const double dt = now_s() - t0;
            const int seg_tokens = e.pos - seg0;
            std::fprintf(stderr, "[long] prefill to %d: %d tokens in %.1fs = %.1f tok/s\n", e.pos, seg_tokens, dt, seg_tokens / dt);
            if (e.prof) e.pprint(seg_tokens);
            kv_line("after prefill", e.pos);
            int last = e.argmax_row0();
            const int gen_n = gen > 0 ? gen : 32;
            const double d0 = now_s();
            for (int g = 0; g < gen_n; ++g) {
                e.forward(&last, 1);
                e.logits(0, 1);
                last = e.argmax_row0();
            }
            CK(cudaDeviceSynchronize());
            const double ddt = now_s() - d0;
            std::fprintf(stderr, "[long] decode %d tokens at depth %d: %.2f tok/s\n", gen_n, e.pos, gen_n / ddt);
            size_t fb = 0, tb = 0;
            ncx_mem_info(&fb, &tb);
            char buf[512];
            std::snprintf(buf, sizeof buf, "%s{\"ctx\":%d,\"prefill_segment_tokens\":%d,\"prefill_s\":%.1f,\"prefill_tok_s\":%.1f,\"decode_tok_s\":%.2f,\"kv_mapped_gib\":%.3f,\"device_used_gib\":%.2f}",
                          res.size() > 1 ? "," : "", sz, seg_tokens, dt, seg_tokens / dt, gen_n / ddt, e.kv_arena.mapped_bytes() / 1073741824.0, (tb - fb) / 1073741824.0);
            res += buf;
            if (!out.empty()) { std::ofstream o(out); o << res << "]\n"; }
        }
        res += "]";
        if (!out.empty()) { std::ofstream o(out); o << res << "\n"; }
        std::printf("%s\n", res.c_str());
        e.reset();
        kv_line("after reset", 0);
        return 0;
    }
    if (cmd == "bench") {
        // bench --prompts prompts.json --prefill 4096,32768 --gen 128 [--json out.json] : prefill tok/s at each size, decode tok/s
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        std::vector<int> corpus;
        for (auto& pj : j.arr) for (auto& v : pj.get("ids")->arr) corpus.push_back((int)v.i64());
        std::vector<int> sizes = parse_ids(ids_s.empty() ? "4096" : ids_s);
        const bool deep_decode = std::getenv("NCX_BENCH_DEEP") && std::atoi(std::getenv("NCX_BENCH_DEEP")) != 0;
        std::vector<float> row(VOCAB);
        std::string res = "{";
        char buf[512];
        auto stats_now = [&](double& hit) {
            const uint64_t tot = e.tier.hits + e.tier.misses;
            hit = e.tier.full ? 1.0 : (tot ? (double)e.tier.hits / (double)tot : 0.0);
        };
        std::vector<std::pair<int, double>> pf;
        for (int sz : sizes) {
            std::vector<int> ids((size_t)sz);
            for (int i = 0; i < sz; ++i) ids[(size_t)i] = corpus[(size_t)i % corpus.size()];
            e.reset();
            CK(cudaDeviceSynchronize());
            e.pacc.clear();
            double t0 = now_s();
            e.prefill_prompt(ids.data(), sz, tmax, true);
            e.pp_end();  // the restore of the borrowed slots is part of the prefill time
            CK(cudaDeviceSynchronize());
            double dt = now_s() - t0;
            pf.emplace_back(sz, sz / dt);
            std::fprintf(stderr, "[bench] prefill %d tokens: %.2fs = %.1f tok/s\n", sz, dt, sz / dt);
            if (e.prof) { e.pflush(); std::fprintf(stderr, "[prof] prefill %d tokens (per token):\n", sz); e.pprint(sz); e.pacc.clear(); }  // sp-pp-trunk: NCX_PROF=1 also reports the prefill phases
            if (deep_decode && sz == sizes.back()) {  // NCX_BENCH_DEEP=1: keep the cache of the last prefill and decode from its end
                CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
            }
        }
        // decode: continue greedily from the first prompt (or, with NCX_BENCH_DEEP=1, from the end of the last prefill = decode at depth)
        if (!deep_decode) e.reset();
        if (!deep_decode) {
            std::vector<int> ids;
            for (auto& v : j.arr[0].get("ids")->arr) ids.push_back((int)v.i64());
            e.forward(ids.data(), (int)ids.size());
            e.logits((int)ids.size() - 1, 1);
            CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
        }
        int last = (int)(std::max_element(row.begin(), row.end()) - row.begin());
        e.tier.hits = e.tier.misses = e.tier.fetch_bytes = e.tier.ssd_reads = 0;
        e.pacc.clear();
        e.hp_sync = e.hp_logic = 0;
        double t0 = now_s();
        for (int g = 0; g < gen; ++g) {
            e.forward(&last, 1);
            e.logits(0, 1);
            last = e.argmax_row0();
        }
        double dt = now_s() - t0, hit = 0;
        e.pprint(gen);
        stats_now(hit);
        std::fprintf(stderr, "[bench] decode %d tokens: %.2fs = %.2f tok/s (expert hit rate %.3f, fetched %.2f GiB, SSD reads %llu)\n", gen, dt, gen / dt, hit,
                     e.tier.fetch_bytes / 1073741824.0, (unsigned long long)e.tier.ssd_reads);
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        double ram_used = 0;
        {
            std::ifstream st("/proc/self/status");
            std::string k;
            while (std::getline(st, k)) if (k.rfind("VmRSS:", 0) == 0) ram_used = std::atof(k.c_str() + 6) / 1048576.0;
        }
        res += "\"prefill_tok_s\":{";
        for (size_t i = 0; i < pf.size(); ++i) { std::snprintf(buf, sizeof buf, "%s\"%d\":%.1f", i ? "," : "", pf[i].first, pf[i].second); res += buf; }
        std::snprintf(buf, sizeof buf, "},\"decode_tok_s\":%.2f,\"decode_tokens\":%d,\"vram_used_gib\":%.2f,\"ram_used_gib\":%.2f,\"ssd_reads\":%s,\"ssd_read_count\":%llu,\"expert_hit_rate\":%.4f,\"expert_mode\":\"%s\",\"expert_bytes_fetched_decode_gib\":%.3f,\"max_ctx\":%d,\"tmax\":%d}",
                      gen / dt, gen, (tb - fb) / 1073741824.0, ram_used, e.tier.ssd_reads ? "true" : "false", (unsigned long long)e.tier.ssd_reads, hit,
                      e.tier.full ? "full" : "pool", e.tier.fetch_bytes / 1073741824.0, ctx, tmax);
        res += buf;
        std::printf("%s\n", res.c_str());
        if (!out.empty()) { std::ofstream fo(out); fo << res << "\n"; }
        return 0;
    }
    if (cmd == "gen") {
        // gen --prompts prompts.json --first-prompt A --max-prompts N --gen G : greedy continuation of the rendered prompts
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        std::vector<float> row(VOCAB);
        int done = 0;
        for (size_t pi = (size_t)first; pi < j.arr.size() && done < max_prompts; ++pi, ++done) {
            std::vector<int> ids;
            for (auto& v : j.arr[pi].get("ids")->arr) ids.push_back((int)v.i64());
            const std::string id = j.arr[pi].get("id") ? j.arr[pi].get("id")->str : std::to_string(pi);
            e.reset();
            double t0 = now_s();
            e.prefill_prompt(ids.data(), (int)ids.size(), tmax, true);
            CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
    double t1 = now_s();
            int last = (int)(std::max_element(row.begin(), row.end()) - row.begin());
            std::vector<int> outv;
            for (int g = 0; g < gen; ++g) {
                outv.push_back(last);
                if (last == 2) break;  // </s>
                e.forward(&last, 1);
                e.logits(0, 1);
            last = e.argmax_row0();
            }
            double t2 = now_s();
            std::printf("GEN %s prefill %zu tok %.3fs | decode %zu tok %.3fs (%.1f tok/s) :", id.c_str(), ids.size(), t1 - t0, outv.size(), t2 - t1,
                        outv.size() / std::max(1e-9, t2 - t1));
            for (int t : outv) std::printf(" %d", t);
            std::printf("\n");
            std::fflush(stdout);
        }
        return 0;
    }
    if (cmd == "run" || cmd == "dumptaps") {
        std::vector<int> ids = parse_ids(ids_s);
        double t0 = now_s();
        std::vector<float> row(VOCAB);
        int last = 0;
        e.prefill_prompt(ids.data(), (int)ids.size(), tmax, true);
        CK(cudaMemcpy(row.data(), e.d_logits, VOCAB * 4, cudaMemcpyDeviceToHost));
        last = (int)(std::max_element(row.begin(), row.end()) - row.begin());
    double t1 = now_s();
        std::printf("prefill %zu tokens: %.3fs (%.1f tok/s)\n", ids.size(), t1 - t0, ids.size() / (t1 - t0));
        std::printf("gen:");
        double tg = now_s();
        for (int g = 0; g < gen; ++g) {
            std::printf(" %d", last);
            std::fflush(stdout);
            e.forward(&last, 1);
            e.logits(0, 1);
            last = e.argmax_row0();
        }
        if (gen) std::printf("\ndecode %d tokens: %.3fs (%.2f tok/s)\n", gen, now_s() - tg, gen / (now_s() - tg));
        else std::printf(" %d\n", last);
        return 0;
    }
    if (cmd == "golden") {
        std::ifstream f(prompts, std::ios::binary);
        std::stringstream ss;
        ss << f.rdbuf();
        std::string txt = ss.str();
        ncx::Json j;
        std::string err;
        if (!ncx::json_parse(txt.data(), txt.size(), j, err)) { std::fprintf(stderr, "prompts: %s\n", err.c_str()); return 1; }
        { std::error_code ec; std::filesystem::create_directories(out, ec); if (ec) { std::fprintf(stderr, "cannot create output dir: %s\n", ec.message().c_str()); return 1; } }
        std::vector<float> host((size_t)e.logit_rows * VOCAB);
        int done = 0;
        for (size_t pi = (size_t)first; pi < j.arr.size() && done < max_prompts; ++pi, ++done) {
            const ncx::Json& pj = j.arr[pi];
            std::vector<int> ids;
            for (auto& v : pj.get("ids")->arr) ids.push_back((int)v.i64());
            const std::string id = pj.get("id") ? pj.get("id")->str : std::to_string(pi);
            std::vector<int> teach;  // teacher top-64 ids per position (teacher-forced KL)
            if (!teacher_dir.empty()) {
                FILE* ft = std::fopen((teacher_dir + "/" + id + ".tids.bin").c_str(), "rb");
                if (!ft) { std::fprintf(stderr, "no teacher file for %s, skipped\n", id.c_str()); continue; }
                int tn = 0;
                if (std::fread(&tn, 4, 1, ft) != 1) return 1;
                ids.assign((size_t)tn, 0);
                teach.assign((size_t)tn * 64, 0);
                if (std::fread(ids.data(), 4, (size_t)tn, ft) != (size_t)tn || std::fread(teach.data(), 4, (size_t)tn * 64, ft) != (size_t)tn * 64) return 1;
                std::fclose(ft);
            }
            double t0 = now_s();
            e.reset();
            const int n = (int)ids.size();
            std::vector<int> tids((size_t)n * 64);
            std::vector<float> tvals((size_t)n * 64), tlse((size_t)n), tat((size_t)n * 64, 0.f);
            const int ppc = e.pp_begin(n, tmax);
            for (int o = 0; o < n; o += ppc) {
                const int T = std::min(ppc, n - o);
                e.forward(ids.data() + o, T);
                for (int r0 = 0; r0 < T; r0 += e.logit_rows) {
                    const int m = std::min(e.logit_rows, T - r0);
                    e.logits(r0, m);
                    CK(cudaMemcpy(host.data(), e.d_logits, (size_t)m * VOCAB * 4, cudaMemcpyDeviceToHost));
                    std::vector<std::thread> th;
                    const int nth = 16;
                    for (int t = 0; t < nth; ++t)
                        th.emplace_back([&, t]() {
                            for (int r = t; r < m; r += nth) {
                                const int gi = o + r0 + r;
                                top64(host.data() + (size_t)r * VOCAB, &tids[(size_t)gi * 64], &tvals[(size_t)gi * 64], &tlse[(size_t)gi]);
                                if (!teach.empty())
                                    for (int k = 0; k < 64; ++k) tat[(size_t)gi * 64 + k] = host[(size_t)r * VOCAB + teach[(size_t)gi * 64 + k]];
                            }
                        });
                    for (auto& x : th) x.join();
                }
            }
            std::string fn = out + "/" + id + ".bin";
            FILE* fo = std::fopen(fn.c_str(), "wb");
            std::fwrite(&n, 4, 1, fo);
            for (int p = 0; p < n; ++p) {
                std::fwrite(&tlse[(size_t)p], 4, 1, fo);
                std::fwrite(&tids[(size_t)p * 64], 4, 64, fo);
                std::fwrite(&tvals[(size_t)p * 64], 4, 64, fo);
                std::fwrite(&tat[(size_t)p * 64], 4, 64, fo);
            }
            std::fclose(fo);
            std::fprintf(stderr, "[golden] %s: %d positions in %.1fs -> %s\n", id.c_str(), n, now_s() - t0, fn.c_str());
        }
        return 0;
    }
    std::fprintf(stderr, "unknown command %s\n", cmd.c_str());
    return 1;
}
