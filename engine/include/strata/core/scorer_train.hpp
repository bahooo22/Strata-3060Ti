#pragma once
// include/strata/core/scorer_train.hpp - S4 step 3 (owner plan 2026-12-20, bold-meadow-rudd.md, item 2.4):
// the nightly job's training logic - read the StatsCollector CSV logs (step 1), rebuild the logistic scorer
// (step 2) from the events, report the fit. The job executable (src/core/s4_scorer_train.cpp) is a thin CLI
// wrapper; the nightly schedule itself (cron / Task Scheduler) and the weight rollout target live on the
// operator's side - the weights file is what the S3 indexer (step 4) loads. Header-only (no CUDA), so
// tests/core/scorer_train_test.cpp pins it without a GPU or a model.
//
// The log columns are step 1's CSV: request_id, block_key, hit, timestamp_us, context_pos, request_type, heat.
// Malformed lines are skipped and counted - the job never dies on a torn last line.

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "strata/core/block_scorer.hpp"

namespace strata::core {

/// What the log's geometry must be resolved against: the engine's layer/expert counts and the context
/// window the events were logged under (scorer_features normalizes with these).
struct TrainParams {
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    int ctx_len = 0;
    int epochs = 100;
    float lr = 0.5f;
};

/// The fit report: line accounting, the samples built, and the loss before/after training.
struct TrainReport {
    size_t lines_read = 0;
    size_t lines_skipped = 0;
    std::vector<ScorerSample> samples;
    float loss_before = 0.0f;
    float loss_after = 0.0f;
    float hit_rate = 0.0f;
};

/// Parse one CSV line into features+label. Returns false on a malformed line (fewer than 7 fields,
/// bad numbers). The label is the event's hit flag.
inline bool scorer_train_parse_line(const char* line, const TrainParams& p, ScorerSample& out) {
    unsigned long long request_id = 0, ts = 0;
    long long block_key = 0;
    int hit = 0, ctx_pos = 0, req_type = 0;
    unsigned int heat = 0;
    int n = std::sscanf(line, "%llu,%lld,%d,%llu,%d,%d,%u",
                        &request_id, &block_key, &hit, &ts, &ctx_pos, &req_type, &heat);
    if (n != 7) return false;
    out.x = scorer_features(block_key, p.n_layers, p.n_expert, heat, req_type, ctx_pos, p.ctx_len);
    out.label = hit ? 1 : 0;
    return true;
}

/// Read the whole log, build the sample set, train the scorer. The caller saves the returned model
/// (LogisticScorer::save) to the rollout path. Empty or unreadable log: empty report, no crash.
inline TrainReport scorer_train_from_log(const std::string& log_path, const TrainParams& p,
                                         LogisticScorer& model) {
    TrainReport rep;
    model.init(5);  // scorer_features' fixed dimension
    FILE* f = std::fopen(log_path.c_str(), "r");
    if (!f) return rep;

    char line[512];
    while (std::fgets(line, sizeof(line), f)) {
        ++rep.lines_read;
        ScorerSample sm;
        if (!scorer_train_parse_line(line, p, sm)) {
            ++rep.lines_skipped;
            continue;
        }
        rep.samples.push_back(sm);
    }
    std::fclose(f);

    if (rep.samples.empty()) return rep;
    size_t hits = 0;
    for (const auto& s : rep.samples) hits += static_cast<size_t>(s.label);
    rep.hit_rate = static_cast<float>(hits) / static_cast<float>(rep.samples.size());

    rep.loss_before = model.loss(rep.samples);
    model.train(rep.samples, p.epochs, p.lr);
    rep.loss_after = model.loss(rep.samples);
    return rep;
}

}  // namespace strata::core