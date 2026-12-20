// W2 S4-CONTOURS (owner plan 2026-12-20, bold-meadow-rudd.md, item (a)): unit test for the
// scorer-driven eviction victim in BlockPool - with an attached ScorerIndexer the evicted block is
// the lowest P(hit) resident key (pinned ones survive), without one the coldest-by-last_used default
// stays bit-identical. Deterministic: fake provider, handcrafted weights, no GPU, no model files.
// The scorer path must not deadlock: keys are copied under mu_ and evict_order runs after unlock
// (get_resident_keys takes the same non-recursive mutex - calling it there would hang; ctest TIMEOUT 60).
//
//     cmake --build <build-dir> --target block_pool_scorer_test && block_pool_scorer_test

#include <cstdio>
#include <string>
#include <vector>

#include "strata/core/block_pool.hpp"

namespace pool = strata::core;

// Fake engine stats: even keys are hot (heat 60000), odd keys cold (heat 1000).
struct FakeProvider : pool::StatsProvider {
    bool get_stats(int64_t key, pool::BlockStats& out) const override {
        out.key = key;
        out.hits = 0;
        out.misses = 0;
        out.last_used = 0;
        out.heat = (key % 2 == 0) ? 60000u : 1000u;
        return true;
    }
    void get_all_keys(std::vector<int64_t>& keys_out) const override { keys_out.clear(); }
};

// Handcrafted scorer: score = sigmoid(10 * heat_norm - 5) -> hot keys ~0.984, cold ~0.008.
static bool write_hot_cold_weights(const std::string& path) {
    pool::LogisticScorer m;
    m.init(5);
    m.w = {0.0f, 0.0f, 10.0f, 0.0f, 0.0f};
    m.b = -5.0f;
    return m.save(path);
}

static bool test_default_coldest() {
    bool ok = true;
    pool::BlockPool bp;
    bp.init(2);
    bp.mark_resident(10, 0, false);
    bp.mark_resident(20, 1, false);
    bp.touch(10);  // 10 becomes fresher than 20
    bp.mark_resident(30, 2, false);
    ok &= bp.is_resident(10) >= 0 && bp.is_resident(30) >= 0;
    ok &= bp.is_resident(20) == -1;  // coldest by last_used evicted (pre-scorer contract)
    std::printf("[PASS/CHECK] default_coldest: %d\n", int(ok));
    return ok;
}

static bool test_scorer_victim() {
    bool ok = true;
    const std::string weights_path = "F:/tmp/s4_pool_scorer_test.txt";
    ok &= write_hot_cold_weights(weights_path);
    FakeProvider provider;
    pool::ScorerIndexer idx;
    ok &= idx.load_weights(weights_path);
    idx.attach(&provider, 48, 64, 100000);

    pool::BlockPool bp;
    bp.init(2);
    bp.attach_scorer(&idx);
    bp.set_request_context(0, 0);
    bp.mark_resident(1, 0, false);  // odd: cold
    bp.mark_resident(2, 1, false);  // even: hot
    bp.mark_resident(3, 2, false);  // forces an eviction: key 1 (lowest P(hit)) must go
    ok &= bp.is_resident(1) == -1;
    ok &= bp.is_resident(2) >= 0 && bp.is_resident(3) >= 0;
    std::printf("[PASS/CHECK] scorer_victim: %d\n", int(ok));
    return ok;
}

static bool test_pinned_survives() {
    bool ok = true;
    const std::string weights_path = "F:/tmp/s4_pool_scorer_test.txt";
    FakeProvider provider;
    pool::ScorerIndexer idx;
    ok &= idx.load_weights(weights_path);
    idx.attach(&provider, 48, 64, 100000);

    pool::BlockPool bp;
    bp.init(2);
    bp.attach_scorer(&idx);
    bp.mark_resident(1, 0, true);   // odd: cold AND pinned - first in evict_order but must survive
    bp.mark_resident(6, 1, false);  // even: hot, unpinned - the actual victim
    bp.mark_resident(7, 2, false);
    ok &= bp.is_resident(1) >= 0;
    ok &= bp.is_resident(6) == -1;
    ok &= bp.is_resident(7) >= 0;
    std::printf("[PASS/CHECK] pinned_survives: %d\n", int(ok));
    return ok;
}

static bool test_no_weights_stable_order() {
    bool ok = true;
    FakeProvider provider;
    pool::ScorerIndexer idx;  // no weights loaded: every score 0.5, evict_order stable on input order
    idx.attach(&provider, 48, 64, 100000);

    pool::BlockPool bp;
    bp.init(2);
    bp.attach_scorer(&idx);
    bp.mark_resident(10, 0, false);
    bp.mark_resident(20, 1, false);
    bp.touch(10);  // coldest-by-tick would evict 20; the scorer's stable order evicts the first resident, 10
    bp.mark_resident(30, 2, false);
    ok &= bp.is_resident(10) == -1;
    ok &= bp.is_resident(20) >= 0 && bp.is_resident(30) >= 0;
    std::printf("[PASS/CHECK] no_weights_stable_order: %d\n", int(ok));
    return ok;
}

int main() {
    const bool ok = test_default_coldest() && test_scorer_victim() && test_pinned_survives() &&
                    test_no_weights_stable_order();
    std::printf("block_pool_scorer_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}