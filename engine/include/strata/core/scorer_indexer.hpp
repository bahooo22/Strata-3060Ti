#pragma once
// include/strata/core/scorer_indexer.hpp - S4 step 4 (owner plan 2026-12-20, bold-meadow-rudd.md, item 2.4):
// the trained scorer becomes the SSD sparse-read indexer - S3's shared interface "give the next N blocks".
// Input: the engines' block statistics (StatsProvider from S3: {hits, misses, heat, last_used} per canonical
// key layer*n_expert+expert) plus the request's type and position; output: the load priority list ranked by
// P(hit) from the step 2 logistic scorer, and the eviction order (lowest P(hit) first) for BlockPool.
// The weights come from the nightly job's rollout file (step 3). Header-only (no CUDA), so
// tests/core/scorer_indexer_test.cpp pins it without a GPU or a model.
//
// Without attached weights every score is 0.5 and the rankings degrade to stable input order (FIFO) -
// the indexer never blocks a load path.

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "strata/core/block_scorer.hpp"
#include "strata/core/block_stats.hpp"

namespace strata::core {

/// The server-side sparse-read indexer: scores candidate blocks with the trained logistic scorer and
/// hands back priority-ranked lists. One instance serves one engine geometry (attach() binds provider
/// and normalization constants); the request type and context position come per call.
class ScorerIndexer {
public:
    /// Load the nightly job's weights file (LogisticScorer::save format, "strata-scorer-v1").
    /// False if the file is missing or malformed - the indexer keeps whatever it had.
    bool load_weights(const std::string& path) { return scorer.load(path); }

    /// Bind the engine's statistics source (S3 StatsProvider; heat is the scorer feature) and the
    /// geometry the features normalize against. A null provider degrades to heat 0 for every key.
    void attach(const StatsProvider* provider, int64_t n_layers, int64_t n_expert, int ctx_len) {
        stats = provider;
        layers = n_layers;
        experts = n_expert;
        ctx = ctx_len;
    }

    const LogisticScorer& model() const { return scorer; }

    /// P(hit) for one key under one request shape: heat pulled from the provider (0 when untracked),
    /// the 5 plan features, the scorer's sigmoid.
    float score_key(int64_t key, int request_type, int context_pos) const {
        unsigned heat = 0;
        if (stats) {
            BlockStats bs;
            if (stats->get_stats(key, bs)) heat = bs.heat;
        }
        std::vector<float> x = scorer_features(key, layers, experts, heat, request_type, context_pos, ctx);
        return scorer.score(x);
    }

    /// "Give the next N blocks": the top_n candidate keys by P(hit), descending, stable on ties
    /// (input order = the FIFO fallback). top_n <= 0 or empty candidates: empty list. top_n beyond
    /// the candidate count: all of them.
    std::vector<int64_t> rank_next(const std::vector<int64_t>& candidates, int top_n,
                                   int request_type, int context_pos) const {
        std::vector<int64_t> out;
        if (top_n <= 0 || candidates.empty()) return out;
        std::vector<std::pair<float, int64_t>> scored;
        scored.reserve(candidates.size());
        for (int64_t k : candidates) {
            scored.emplace_back(score_key(k, request_type, context_pos), k);
        }
        std::stable_sort(scored.begin(), scored.end(),
                         [](const std::pair<float, int64_t>& a, const std::pair<float, int64_t>& b) {
                             return a.first > b.first;
                         });
        const size_t n = std::min<size_t>(static_cast<size_t>(top_n), scored.size());
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) out.push_back(scored[i].second);
        return out;
    }

    /// The eviction order for BlockPool integration: the same keys by ascending P(hit) - the blocks the
    /// scorer expects to miss come out first. Stable on ties (input order), so the caller's resident
    /// order (e.g. last_used ascending) breaks ties.
    std::vector<int64_t> evict_order(const std::vector<int64_t>& resident_keys,
                                     int request_type, int context_pos) const {
        std::vector<int64_t> out;
        if (resident_keys.empty()) return out;
        std::vector<std::pair<float, int64_t>> scored;
        scored.reserve(resident_keys.size());
        for (int64_t k : resident_keys) {
            scored.emplace_back(score_key(k, request_type, context_pos), k);
        }
        std::stable_sort(scored.begin(), scored.end(),
                         [](const std::pair<float, int64_t>& a, const std::pair<float, int64_t>& b) {
                             return a.first < b.first;
                         });
        out.reserve(scored.size());
        for (const auto& p : scored) out.push_back(p.second);
        return out;
    }

private:
    LogisticScorer scorer;
    const StatsProvider* stats = nullptr;
    int64_t layers = 0;
    int64_t experts = 0;
    int ctx = 0;
};

}  // namespace strata::core