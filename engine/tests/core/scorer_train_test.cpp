// S4 step 3 (owner plan 2026-12-20, bold-meadow-rudd.md, item 2.4): unit test for the nightly job's
// training logic (scorer_train.hpp) - CSV parsing, sample building, the fit report. No GPU, no model files.
//
//     cmake --build <build-dir> --target scorer_train_test && scorer_train_test

#include <cstdio>
#include <string>
#include <vector>

#include "strata/core/scorer_train.hpp"

static bool test_parse_line() {
    bool ok = true;
    strata::core::TrainParams p;
    p.n_layers = 48; p.n_expert = 64; p.ctx_len = 100000;

    strata::core::ScorerSample sm;
    ok &= strata::core::scorer_train_parse_line("1,130,1,1234567890,50,0,3000\n", p, sm);
    ok &= sm.x.size() == 5;
    ok &= sm.label == 1;
    ok &= sm.x[0] > 0.04f && sm.x[0] < 0.05f;  // layer 2 of 48
    ok &= sm.x[2] > 0.04f && sm.x[2] < 0.05f;  // heat 3000/65535
    ok &= sm.x[4] == 0.0005f;                  // pos 50 of 100000

    // Malformed lines must be refused, not misparsed.
    ok &= !strata::core::scorer_train_parse_line("garbage\n", p, sm);
    ok &= !strata::core::scorer_train_parse_line("1,130,1\n", p, sm);
    ok &= !strata::core::scorer_train_parse_line("1,130,x,1,50,0,3000\n", p, sm);
    std::printf("[PASS/CHECK] parse_line: %d\n", int(ok));
    return ok;
}

static bool test_from_log() {
    bool ok = true;
    const std::string log_path = "F:/tmp/s4_scorer_train_test.csv";
    const std::string model_path = "F:/tmp/s4_scorer_train_test.txt";

    // Synthetic separable log: hits carry high heat, misses low heat; plus 3 malformed lines.
    FILE* f = std::fopen(log_path.c_str(), "w");
    ok &= f != nullptr;
    if (f) {
        for (int i = 0; i < 200; ++i) {
            bool hit = (i % 2) == 0;
            int key = 64 + (i % 64);  // layer 1, expert i%64
            unsigned heat = hit ? 50000u + static_cast<unsigned>(i) * 50u : static_cast<unsigned>(i) * 50u;
            std::fprintf(f, "%d,%d,%d,%llu,%d,%d,%u\n", i, key, hit ? 1 : 0,
                         1700000000ull + i, i, 0, heat);
        }
        std::fprintf(f, "garbage line\n");
        std::fprintf(f, "1,130,1\n");
        std::fprintf(f, ",,,\n");
        std::fclose(f);
    }

    strata::core::TrainParams p;
    p.n_layers = 48; p.n_expert = 64; p.ctx_len = 200000; p.epochs = 100; p.lr = 0.5f;

    strata::core::LogisticScorer model;
    strata::core::TrainReport rep = strata::core::scorer_train_from_log(log_path, p, model);
    ok &= rep.lines_read == 203;
    ok &= rep.lines_skipped == 3;
    ok &= rep.samples.size() == 200;
    ok &= rep.hit_rate > 0.49f && rep.hit_rate < 0.51f;
    ok &= rep.loss_after < rep.loss_before * 0.5f;

    // The trained model survives the job's rollout format (step 4's indexer loads exactly this).
    ok &= model.save(model_path);
    strata::core::LogisticScorer reloaded;
    ok &= reloaded.load(model_path);
    ok &= reloaded.dim == model.dim;
    bool same = reloaded.b == model.b;
    for (int i = 0; i < model.dim; ++i) same &= reloaded.w[i] == model.w[i];
    ok &= same;

    // A missing log is an empty report, not a crash.
    strata::core::LogisticScorer m2;
    strata::core::TrainReport rep2 = strata::core::scorer_train_from_log(log_path + ".missing", p, m2);
    ok &= rep2.samples.empty();
    ok &= rep2.lines_read == 0;

    std::printf("[PASS/CHECK] from_log: read=%zu skipped=%zu samples=%zu hit_rate=%.3f loss %.4f -> %.4f: %d\n",
                rep.lines_read, rep.lines_skipped, rep.samples.size(), rep.hit_rate,
                rep.loss_before, rep.loss_after, int(ok));
    std::remove(log_path.c_str());
    std::remove(model_path.c_str());
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = test_parse_line() && test_from_log();
    std::printf("scorer_train_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}