// S4 step 2 (owner plan 2026-12-20, bold-meadow-rudd.md, item 2.4): unit test for the logistic scorer.
// Synthetic separable data, no GPU, no model files, no RNG (fixed LCG for reproducibility).
//
//     cmake --build <build-dir> --target block_scorer_test && block_scorer_test

#include <cstdio>
#include <string>
#include <vector>

#include "strata/core/block_scorer.hpp"

// Fixed LCG (Numerical Recipes constants) - reproducible synthetic features.
struct Lcg {
    uint32_t s = 12345u;
    float next() {
        s = s * 1664525u + 1013904223u;
        return static_cast<float>(s >> 8) / 16777216.0f;  // [0,1)
    }
};

static bool test_features() {
    bool ok = true;
    // key 130 = layer 2 * 64 + expert 2; heat max; request_type 2; pos 50000 of 100000.
    std::vector<float> x = strata::core::scorer_features(130, 48, 64, 65535u, 2, 50000, 100000);
    ok &= x.size() == 5;
    ok &= x[0] > 0.04f && x[0] < 0.05f;   // 2/47
    ok &= x[1] > 0.03f && x[1] < 0.04f;   // 2/63
    ok &= x[2] == 1.0f;                   // heat 65535/65535
    ok &= x[3] == 1.0f;                   // request_type 2/2
    ok &= x[4] > 0.49f && x[4] < 0.51f;   // 50000/100000
    // Degenerate geometry must not divide by zero.
    std::vector<float> z = strata::core::scorer_features(0, 1, 0, 0u, 0, 0, 0);
    ok &= z.size() == 5;
    for (float v : z) ok &= v == 0.0f;
    std::printf("[PASS/CHECK] scorer_features: %d\n", int(ok));
    return ok;
}

static bool test_train() {
    bool ok = true;
    // Separable synthetic data: label follows x[0]; the rest is noise the model must learn to ignore.
    Lcg rng;
    std::vector<strata::core::ScorerSample> s(400);
    for (int i = 0; i < 400; ++i) {
        strata::core::ScorerSample sm;
        sm.x.assign(5, 0.0f);
        float hot = (i % 2) == 0;
        sm.x[0] = hot ? 0.6f + 0.4f * rng.next() : 0.4f * rng.next();
        for (int k = 1; k < 5; ++k) sm.x[k] = rng.next();
        sm.label = hot ? 1 : 0;
        s[static_cast<size_t>(i)] = sm;
    }

    strata::core::LogisticScorer m;
    m.init(5);
    float loss0 = m.loss(s);
    m.train(s, 200, 0.5f);
    float loss1 = m.loss(s);
    ok &= loss1 < loss0 * 0.5f;  // a real fit: loss at least halves

    // After training, mean score of hits > mean score of misses, and hits sit above 0.5.
    double mean_hit = 0.0, mean_miss = 0.0;
    int n_hit = 0, n_miss = 0;
    for (const auto& sm : s) {
        if (sm.label) { mean_hit += m.score(sm.x); ++n_hit; }
        else { mean_miss += m.score(sm.x); ++n_miss; }
    }
    mean_hit /= n_hit;
    mean_miss /= n_miss;
    ok &= mean_hit > 0.5 && mean_miss < 0.5 && mean_hit > mean_miss;
    std::printf("[PASS/CHECK] train: loss %.4f -> %.4f, mean_hit %.3f > mean_miss %.3f: %d\n",
                loss0, loss1, mean_hit, mean_miss, int(ok));
    return ok;
}

static bool test_save_load() {
    bool ok = true;
    const std::string path = "F:/tmp/s4_scorer_test.txt";
    strata::core::LogisticScorer m;
    m.init(5);
    m.w = {0.8f, -0.3f, 1.2f, 0.0f, -0.9f};
    m.b = 0.25f;
    ok &= m.save(path);

    strata::core::LogisticScorer m2;
    ok &= m2.load(path);
    ok &= m2.dim == 5;
    for (int i = 0; i < 5; ++i) ok &= m2.w[static_cast<size_t>(i)] == m.w[static_cast<size_t>(i)];
    ok &= m2.b == m.b;
    std::vector<float> x{0.1f, 0.9f, 0.5f, 0.2f, 0.7f};
    ok &= m2.score(x) == m.score(x);  // bit-identical predictions

    // A garbage file must be refused, not misparsed.
    ok &= !m2.load(path + ".missing");
    std::printf("[PASS/CHECK] save/load roundtrip: %d\n", int(ok));
    std::remove(path.c_str());
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = test_features() && test_train() && test_save_load();
    std::printf("block_scorer_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}