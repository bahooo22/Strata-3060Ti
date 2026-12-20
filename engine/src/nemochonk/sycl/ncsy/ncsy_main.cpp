// ncsy: ncsy_main.cpp
#include "ncsy_main_part01.cuh"
                int32_t nxt = E.next_token_greedy_from(lg.data() + static_cast<size_t>(nlog - 1) * V);
                gens.push_back(nxt);
                const double t2 = now_s();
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
                const double t3 = now_s();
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
                const double t0 = now_s();
                E.forward(ids.data(), P, nullptr, 1);
                const double t1 = now_s();
                E.fold_counters();
                const long h1 = E.n_hit, m1 = E.n_miss, rr1 = E.n_ram_hit, dd1 = E.n_disk_hit;
                if (o.prof) { for (auto& kv : E.prof.t) std::printf("PROF-PREFILL %-14s %8.3fs  calls %ld\n", kv.first.c_str(), kv.second, E.prof.n[kv.first]); E.prof.t.clear(); E.prof.n.clear(); }
                // decode: the first token from the prefill logits, then speed_decode steps
                int32_t tok = E.next_token_greedy();
                E.fold_counters();
                E.n_hit = E.n_miss = 0;
                const double d0 = now_s();
                for (int g = 0; g < speed_decode; ++g) {
                    E.forward(&tok, 1, nullptr, 1);
                    tok = E.next_token_greedy();
                }
                const double d1 = now_s();
                E.fold_counters();
                std::printf("SPEED {\"prefill_tokens\": %d, \"prefill_s\": %.3f, \"prefill_tok_s\": %.1f, \"decode_tokens\": %d, \"decode_s\": %.3f, \"decode_tok_s\": %.2f, "
                            "\"prefill_expert_layer_hits\": %ld, \"prefill_expert_layer_misses\": %ld, \"decode_expert_hits\": %ld, \"decode_expert_misses\": %ld, \"misses_from_ram_tier\": %ld, \"misses_from_pack_file\": %ld, \"vram_free_gib\": %.2f}\n",
                            P, t1 - t0, P / (t1 - t0), speed_decode, d1 - d0, speed_decode / (d1 - d0), h1, m1, E.n_hit, E.n_miss, rr1, dd1, E.free_gib());
                std::fflush(stdout);
            }
        }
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
