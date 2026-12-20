// S4 step 4 (owner plan 2026-12-20, bold-meadow-rudd.md, item 2.4): unit test for the ScorerIndexer -
// the trained scorer as the SSD sparse-read indexer ("give the next N blocks" + eviction order).
// Deterministic: a fake StatsProvider and handcrafted weights, no training, no GPU, no model files.
//
//     cmake --build <build-dir> --target scorer_indexer_test && scorer_indexer_test

#include <cstdio>
#include <string>
#include <vector>

#include "strata/core/scorer_indexer.hpp"

// Fake engine stats: even keys are hot (heat 60000), odd keys cold (heat 1000).
struct FakeProvider : strata::core::StatsProvider {
    bool get_stats(int64_t key, strata::core::BlockStats& out) const override {
        out.key = key;
        out.hits = 0;
        out.misses = 0;
        out.last_used = 0;
        out.heat = (key % 2 == 0) ? 60000u : 1000u;
        return true;
    }
    void get_all_keys(std::vector<int64_t>& keys_out) const override { keys_out.clear(); }
};

// Handcrafted scorer: score = sigmoid(10 * heat_norm - 5) -> hot keys (0.9155) ~0.984, cold (0.0153) ~0.008.
static strata::core::LogisticScorer hot_cold_weights() {
    strata::core::LogisticScorer m;
    m.init(5);
    m.w = {0.0f, 0.0f, 10.0f, 0.0f, 0.0f};
    m.b = -5.0f;
    return m;
}

static bool test_no_weights_fifo() {
    bool ok = true;
    FakeProvider provider;
    strata::core::ScorerIndexer idx;
    idx.attach(&provider, 48, 64, 100000);

    // No weights: every score is 0.5, rankings stay in stable input order (FIFO fallback).
    ok &= idx.score_key(0, 0, 0) > 0.4999f && idx.score_key(0, 0, 0) < 0.5001f;
    std::vector<int64_t> r = idx.rank_next({5, 3, 9}, 2, 0, 0);
    ok &= r.size() == 2 && r[0] == 5 && r[1] == 3;
    std::vector<int64_t> e = idx.evict_order({5, 3, 9}, 0, 0);
    ok &= e.size() == 3 && e[0] == 5 && e[1] == 3 && e[2] == 9;
    std::printf("[PASS/CHECK] no_weights_fifo: %d\n", int(ok));
    return ok;
}

static bool test_ranked_and_evict() {
    bool ok = true;
    const std::string weights_path = "F:/tmp/s4_indexer_test.txt";
    FakeProvider provider;

    strata::core::LogisticScorer m = hot_cold_weights();
    ok &= m.save(weights_path);

    strata::core::ScorerIndexer idx;
    ok &= idx.load_weights(weights_path);
    idx.attach(&provider, 48, 64, 100000);

    // Hot key scores above cold: rank_next puts the hot key first, top_n clamps.
    ok &= idx.score_key(0, 0, 0) > 0.5f;
    ok &= idx.score_key(1, 0, 0) < 0.5f;
    std::vector<int64_t> r = idx.rank_next({1, 0}, 1, 0, 0);
    ok &= r.size() == 1 && r[0] == 0;
    std::vector<int64_t> r2 = idx.rank_next({1, 0, 2}, 100, 0, 0);
    // Keys 0 and 2 are hot (bit-equal scores -> stable input order keeps 0 before 2), key 1 cold last.
    ok &= r2.size() == 3 && r2[0] == 0 && r2[1] == 2 && r2[2] == 1;

    // Eviction order: ascending P(hit) - the cold key comes out first.
    std::vector<int64_t> e = idx.evict_order({0, 1}, 0, 0);
    ok &= e.size() == 2 && e[0] == 1 && e[1] == 0;

    // top_n <= 0: empty lists.
    ok &= idx.rank_next({0, 1}, 0, 0, 0).empty();
    ok &= idx.rank_next({0, 1}, -3, 0, 0).empty();
    ok &= idx.evict_order({}, 0, 0).empty();

    // No provider attached: heat 0 everywhere, equal scores, stable input order.
    strata::core::ScorerIndexer idx2;
    ok &= idx2.load_weights(weights_path);
    std::vector<int64_t> r3 = idx2.rank_next({7, 5, 3}, 3, 0, 0);
    ok &= r3.size() == 3 && r3[0] == 7 && r3[1] == 5 && r3[2] == 3;

    // A missing weights file is refused and leaves the model untouched.
    strata::core::ScorerIndexer idx3;
    ok &= !idx3.load_weights(weights_path + ".missing");
    ok &= idx3.score_key(0, 0, 0) > 0.4999f && idx3.score_key(0, 0, 0) < 0.5001f;

    std::printf("[PASS/CHECK] ranked_and_evict: %d\n", int(ok));
    std::remove(weights_path.c_str());
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = test_no_weights_fifo() && test_ranked_and_evict();
    std::printf("scorer_indexer_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}