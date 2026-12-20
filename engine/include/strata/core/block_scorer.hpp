#pragma once
// include/strata/core/block_scorer.hpp - S4 step 2 (owner plan 2026-12-20, bold-meadow-rudd.md, item 2.4):
// the server approximating indexer's lightweight scorer - logistic regression over block features
// (layer, expert id, heat, request type, position in context), per the plan's step 2. Trained offline on
// the StatsCollector logs (step 1's CSV) by the nightly job (step 3); the trained weights then rank SSD
// sparse-read prefetches (step 4's S3 integration). Header-only (no CUDA, no deps), so
// tests/core/block_scorer_test.cpp pins it without a GPU or a model.
//
// No model files are read or written anywhere here: the scorer trains on the server's own traffic logs.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace strata::core {

/// One training example: a feature vector and its label (1: the block was a hit - resident in the pool;
/// 0: a miss - had to be loaded). The indexer's goal is P(hit | features): blocks the scorer ranks high
/// stay resident / get prefetched first.
struct ScorerSample {
    std::vector<float> x;
    int label = 0;
};

/// sigmoid, overflow-safe on both tails.
inline float scorer_sigmoid(float z) {
    if (z >= 0.0f) return 1.0f / (1.0f + std::exp(-z));
    float e = std::exp(z);
    return e / (1.0f + e);
}

/// The 5 plan features, each normalized to [0,1]: layer, expert id (from the canonical S3 key
/// layer*n_expert+expert), heat (BlockStats.heat is uint16), request type (0 decode / 1 prefill / 2 verify),
/// context position over the request's context length.
inline std::vector<float> scorer_features(int64_t block_key, int64_t n_layers, int64_t n_expert,
                                          uint32_t heat, int request_type, int context_pos, int ctx_len) {
    std::vector<float> x(5, 0.0f);
    if (n_expert <= 0) return x;
    const int64_t layer = block_key / n_expert;
    const int64_t expert = block_key % n_expert;
    x[0] = n_layers > 1 ? static_cast<float>(layer) / static_cast<float>(n_layers - 1) : 0.0f;
    x[1] = n_expert > 1 ? static_cast<float>(expert) / static_cast<float>(n_expert - 1) : 0.0f;
    x[2] = static_cast<float>(heat) / 65535.0f;
    x[3] = request_type > 0 ? static_cast<float>(request_type) / 2.0f : 0.0f;
    x[4] = ctx_len > 0 ? static_cast<float>(context_pos) / static_cast<float>(ctx_len) : 0.0f;
    return x;
}

/// Logistic regression: score(x) = sigmoid(w . x + b). Batch gradient descent on mean log loss -
/// deterministic (no RNG), small enough for the nightly job (step 3) to retrain from scratch.
class LogisticScorer {
public:
    int dim = 0;
    std::vector<float> w;
    float b = 0.0f;

    void init(int d) {
        dim = d;
        w.assign(static_cast<size_t>(d), 0.0f);
        b = 0.0f;
    }

    float score(const std::vector<float>& x) const {
        float z = b;
        for (int i = 0; i < dim; ++i) z += w[static_cast<size_t>(i)] * x[static_cast<size_t>(i)];
        return scorer_sigmoid(z);
    }

    /// Mean log loss over the samples (probabilities clamped away from 0/1).
    float loss(const std::vector<ScorerSample>& s) const {
        if (s.empty()) return 0.0f;
        double total = 0.0;
        for (const auto& sm : s) {
            float p = score(sm.x);
            p = p < 1e-7f ? 1e-7f : (p > 1.0f - 1e-7f ? 1.0f - 1e-7f : p);
            total += -(sm.label * std::log(p) + (1 - sm.label) * std::log(1.0f - p));
        }
        return static_cast<float>(total / static_cast<double>(s.size()));
    }

    /// Batch gradient descent: one pass over the samples per epoch, weights updated by lr * mean gradient.
    void train(const std::vector<ScorerSample>& s, int epochs = 100, float lr = 0.5f) {
        if (s.empty() || dim == 0) return;
        std::vector<float> gw(static_cast<size_t>(dim), 0.0f);
        for (int e = 0; e < epochs; ++e) {
            std::fill(gw.begin(), gw.end(), 0.0f);
            float gb = 0.0f;
            for (const auto& sm : s) {
                float err = score(sm.x) - static_cast<float>(sm.label);
                for (int i = 0; i < dim; ++i) gw[static_cast<size_t>(i)] += err * sm.x[static_cast<size_t>(i)];
                gb += err;
            }
            const float n = static_cast<float>(s.size());
            for (int i = 0; i < dim; ++i) w[static_cast<size_t>(i)] -= lr * gw[static_cast<size_t>(i)] / n;
            b -= lr * gb / n;
        }
    }

    /// Text weights file for the nightly job's rollout (step 3): magic line, dim, w..., b.
    bool save(const std::string& path) const {
        FILE* f = std::fopen(path.c_str(), "w");
        if (!f) return false;
        std::fprintf(f, "strata-scorer-v1\n%d\n", dim);
        for (int i = 0; i < dim; ++i) {
            std::fprintf(f, "%.9g%s", w[static_cast<size_t>(i)], i + 1 < dim ? " " : "\n");
        }
        std::fprintf(f, "%.9g\n", b);
        std::fclose(f);
        return true;
    }

    bool load(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) return false;
        char magic[32] = {0};
        int d = 0;
        if (std::fscanf(f, "%31s %d", magic, &d) != 2 || std::string(magic) != "strata-scorer-v1" || d <= 0) {
            std::fclose(f);
            return false;
        }
        std::vector<float> nw(static_cast<size_t>(d), 0.0f);
        bool ok = true;
        for (int i = 0; i < d; ++i) ok &= std::fscanf(f, "%f", &nw[static_cast<size_t>(i)]) == 1;
        float nb = 0.0f;
        ok &= std::fscanf(f, "%f", &nb) == 1;
        std::fclose(f);
        if (!ok) return false;
        dim = d;
        w = std::move(nw);
        b = nb;
        return true;
    }
};

}  // namespace strata::core