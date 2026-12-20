// src/core/s4_scorer_train.cpp - S4 step 3 (owner plan 2026-12-20, bold-meadow-rudd.md, item 2.4):
// the nightly job's executable - a thin CLI wrapper over scorer_train.hpp (read the StatsCollector logs,
// retrain the logistic scorer, save the weights for the S3 indexer's rollout). Pure host, one TU.
//
//     s4_scorer_train --log events.csv --model scorer.txt --layers 48 --experts 64 --ctx-len 200000
//
// Exit codes: 0 trained and saved; 1 usage error; 2 training failed (log missing/empty or save failed).

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "strata/core/scorer_train.hpp"

static void usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s --log FILE --model FILE --layers N --experts E --ctx-len L"
                 " [--epochs N] [--lr F]\n", argv0);
}

int main(int argc, char** argv) {
    std::string log_path, model_path;
    strata::core::TrainParams p;
    bool have_log = false, have_model = false, have_layers = false, have_experts = false, have_ctx = false;

    for (int i = 1; i < argc; ++i) {
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", name); std::exit(1); }
            return argv[++i];
        };
        if (!std::strcmp(argv[i], "--log")) { log_path = need("--log"); have_log = true; }
        else if (!std::strcmp(argv[i], "--model")) { model_path = need("--model"); have_model = true; }
        else if (!std::strcmp(argv[i], "--layers")) { p.n_layers = std::atoll(need("--layers")); have_layers = true; }
        else if (!std::strcmp(argv[i], "--experts")) { p.n_expert = std::atoll(need("--experts")); have_experts = true; }
        else if (!std::strcmp(argv[i], "--ctx-len")) { p.ctx_len = std::atoi(need("--ctx-len")); have_ctx = true; }
        else if (!std::strcmp(argv[i], "--epochs")) { p.epochs = std::atoi(need("--epochs")); }
        else if (!std::strcmp(argv[i], "--lr")) { p.lr = std::strtof(need("--lr"), nullptr); }
        else { std::fprintf(stderr, "unknown argument %s\n", argv[i]); usage(argv[0]); return 1; }
    }

    if (!have_log || !have_model || !have_layers || !have_experts || !have_ctx) {
        usage(argv[0]);
        return 1;
    }

    strata::core::LogisticScorer model;
    strata::core::TrainReport rep = strata::core::scorer_train_from_log(log_path, p, model);

    if (rep.samples.empty()) {
        std::fprintf(stderr, "training failed: no usable samples in %s (read %zu, skipped %zu)\n",
                     log_path.c_str(), rep.lines_read, rep.lines_skipped);
        return 2;
    }
    if (!model.save(model_path)) {
        std::fprintf(stderr, "training failed: cannot save %s\n", model_path.c_str());
        return 2;
    }

    std::printf("S4 scorer trained from %s\n", log_path.c_str());
    std::printf("lines=%zu skipped=%zu samples=%zu hit_rate=%.4f\n",
                rep.lines_read, rep.lines_skipped, rep.samples.size(), rep.hit_rate);
    std::printf("loss %.6f -> %.6f, weights -> %s\n", rep.loss_before, rep.loss_after, model_path.c_str());
    return 0;
}