// W2 S4-CONTOURS (owner plan 2026-12-20, bold-meadow-rudd.md, item (c)): unit test for the q4lite
// scorer wiring - Q4StatsProvider (flat expert key space, layer=1) feeding ScorerIndexer::rank_next /
// evict_order the way ElasticExperts::tick ranks promotion candidates. Deterministic: fake score
// vectors, handcrafted weights, no GPU, no model files.
//
//     cmake --build <build-dir> --target q4_scorer_indexer_test && q4_scorer_indexer_test

#include <cstdio>
#include <string>
#include <vector>

#include "q4_block_stats_adapter.hpp"
#include "strata/core/scorer_indexer.hpp"

namespace q4 = strata::q4lite;
namespace stats = strata::core;

// Handcrafted scorer: score = sigmoid(10 * heat_norm - 5) -> hot keys ~0.993, cold ~0.008.
static bool write_hot_cold_weights(const std::string& path) {
    stats::LogisticScorer m;
    m.init(5);
    m.w = {0.0f, 0.0f, 10.0f, 0.0f, 0.0f};
    m.b = -5.0f;
    return m.save(path);
}

static bool test_flat_key_space() {
    bool ok = true;
    // The tick uses a flat expert index space: provider(1 layer, n experts) -> keys 0..n-1.
    q4::Q4StatsProvider prov(nullptr, nullptr, 1, 8);
    std::vector<int64_t> keys;
    prov.get_all_keys(keys);
    ok &= keys.size() == 8;
    for (int64_t i = 0; i < 8; ++i) ok &= keys[static_cast<size_t>(i)] == i;
    // heat cap: score >= 4095 saturates to uint16 max.
    std::vector<float> score(8, 0.0f);
    score[3] = 5000.0f;
    q4::Q4StatsProvider prov2(&score, nullptr, 1, 8);
    stats::BlockStats bs{};
    ok &= prov2.get_stats(3, bs) && bs.heat == 65535u;
    score[3] = 62.5f;  // heat 1000
    ok &= prov2.get_stats(3, bs) && bs.heat == 1000u;
    std::printf("[PASS/CHECK] flat_key_space: %d\n", int(ok));
    return ok;
}

static bool test_rank_and_evict() {
    bool ok = true;
    const std::string weights_path = "F:/tmp/s4_q4_scorer_test.txt";
    ok &= write_hot_cold_weights(weights_path);

    std::vector<float> score(16, 0.0f);
    std::vector<float> longterm(16, 0.0f);
    score[3] = 5000.0f;   // hot: heat capped 65535
    score[11] = 62.5f;    // cold: heat 1000
    q4::Q4StatsProvider prov(&score, &longterm, 1, 16);
    stats::ScorerIndexer idx;
    ok &= idx.load_weights(weights_path);
    idx.attach(&prov, 1, 16, 1);

    // rank_next: P(hit) descending - the hot key first, top_n clamps.
    std::vector<int64_t> r = idx.rank_next({11, 3, 5}, 1, 0, 0);
    ok &= r.size() == 1 && r[0] == 3;
    // evict_order: ascending P(hit) - the cold key comes out first.
    std::vector<int64_t> e = idx.evict_order({3, 11}, 0, 0);
    ok &= e.size() == 2 && e[0] == 11 && e[1] == 3;
    // Stable ties: equal scores keep the input order (both cold here).
    std::vector<int64_t> e2 = idx.evict_order({5, 7, 9}, 0, 0);
    ok &= e2.size() == 3 && e2[0] == 5 && e2[1] == 7 && e2[2] == 9;
    std::printf("[PASS/CHECK] rank_and_evict: %d\n", int(ok));
    return ok;
}

static bool test_no_weights_stable() {
    bool ok = true;
    std::vector<float> score(8, 100.0f);
    q4::Q4StatsProvider prov(&score, nullptr, 1, 8);
    stats::ScorerIndexer idx;  // no weights: every score 0.5, rankings stable on input order
    idx.attach(&prov, 1, 8, 1);
    std::vector<int64_t> r = idx.rank_next({4, 2, 6}, 2, 0, 0);
    ok &= r.size() == 2 && r[0] == 4 && r[1] == 2;
    std::printf("[PASS/CHECK] no_weights_stable: %d\n", int(ok));
    return ok;
}

int main() {
    const bool ok = test_flat_key_space() && test_rank_and_evict() && test_no_weights_stable();
    std::printf("q4_scorer_indexer_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}