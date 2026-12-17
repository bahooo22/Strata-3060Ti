// src/nemotron/nemotron_main.cpp - entry for the Nemotron 3.5 Lightning (nemotron_h_moe) backend.
// Stage 2: the CPU reference forward (token ids -> logits / greedy tokens) for parity against the oracle.
// The server path (chat template, streaming, expert cache) comes after the parity gate.
#include "nemotron_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

#include "nemotron_forward.hpp"
#include "nemotron_geometry.hpp"
#include "nemotron_weights.hpp"
#include "strata/artifact/gguf_reader.hpp"

namespace strata::nemotron {

namespace {

void usage() {
    std::printf(
        "strata <model.gguf> [--family-info]   Nemotron 3.5 Lightning (nemotron_h_moe)\n"
        "  --family-info             print the geometry read from the GGUF metadata and exit\n"
        "  --prompt-ids 1,2,3        run the CPU reference forward over these token ids\n"
        "  --max-new N               greedy tokens to generate after the prompt (default 0)\n"
        "  --eos ID                  stop greedy generation at this token id\n"
        "  --logits-out FILE         write the float32 logits after the prompt (n_vocab floats)\n"
        "  --hidden-out FILE         write the float32 trunk output (n_embd floats, before output_norm)\n"
        "  --topk K                  print the top-K logits (id: value) after the prompt\n"
        "  --tokens-out FILE         write the prompt + generated token ids to FILE\n"
        "  --timing                  print per-token wall time\n");
}

std::vector<int32_t> parse_ids(const std::string& s) {
    std::vector<int32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        const std::string part = s.substr(i, j - i);
        if (!part.empty()) out.push_back((int32_t)std::strtol(part.c_str(), nullptr, 10));
        i = j + 1;
    }
    return out;
}

void write_f32(const std::string& path, const float* data, size_t n) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char*>(data), (std::streamsize)(n * sizeof(float)));
}

}  // namespace

int run(int argc, char** argv) {
    std::string path;
    bool info = false;
    std::string prompt_ids_arg, logits_out, hidden_out, tokens_out;
    int max_new = 0, eos = -1, topk = 0;
    bool timing = false;
    bool have_prompt = false;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto next = [&](const char* what) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + what);
            return argv[++i];
        };
        try {
            if (std::strcmp(a, "--family-info") == 0 || std::strcmp(a, "--info") == 0) info = true;
            else if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) { usage(); return 0; }
            else if (std::strcmp(a, "--model") == 0) path = next("--model");
            else if (std::strcmp(a, "--prompt-ids") == 0) { prompt_ids_arg = next("--prompt-ids"); have_prompt = true; }
            else if (std::strcmp(a, "--max-new") == 0) max_new = std::atoi(next("--max-new").c_str());
            else if (std::strcmp(a, "--eos") == 0) eos = std::atoi(next("--eos").c_str());
            else if (std::strcmp(a, "--topk") == 0) topk = std::atoi(next("--topk").c_str());
            else if (std::strcmp(a, "--logits-out") == 0) logits_out = next("--logits-out");
            else if (std::strcmp(a, "--hidden-out") == 0) hidden_out = next("--hidden-out");
            else if (std::strcmp(a, "--tokens-out") == 0) tokens_out = next("--tokens-out");
            else if (std::strcmp(a, "--timing") == 0) timing = true;
            else if (a[0] != '-' && path.empty()) path = a;
            else { std::fprintf(stderr, "strata nemotron_h_moe: unknown argument %s\n", a); return 2; }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "strata nemotron_h_moe: %s\n", e.what());
            return 2;
        }
    }
    if (path.empty()) {
        std::fprintf(stderr, "strata nemotron_h_moe: no model path given (a Nemotron 3.5 Lightning GGUF)\n");
        return 2;
    }
    try {
        const GgufFile f(path);
        const std::string err = check_architecture(f);
        if (!err.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe: %s\n", err.c_str());
            return 2;
        }
        Geometry g;
        const std::string gerr = read_geometry(f, g);
        if (!gerr.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe: %s\n", gerr.c_str());
            return 2;
        }
        if (info || (!have_prompt && max_new == 0)) {
            std::fputs(summary(g).c_str(), stdout);
            if (!info) std::printf("  (stage 2: --prompt-ids runs the CPU reference forward)\n");
            return 0;
        }
        Weights w;
        const std::string werr = bind_weights(f, g, w);
        if (!werr.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe: weights: %s\n", werr.c_str());
            return 2;
        }
        const std::vector<int32_t> prompt = parse_ids(prompt_ids_arg);
        if (prompt.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe: --prompt-ids is empty\n");
            return 2;
        }
        Forward fw;
        fw.init(g, w);
        using clk = std::chrono::steady_clock;
        const auto t0 = clk::now();
        for (size_t i = 0; i < prompt.size(); ++i) {
            const auto ts = clk::now();
            fw.step(prompt[i]);
            if (timing)
                std::printf("prompt[%zu] id=%d %.2fs\n", i, prompt[i],
                            std::chrono::duration<double>(clk::now() - ts).count());
        }
        if (timing)
            std::printf("prompt total: %.2fs (%zu tokens)\n", std::chrono::duration<double>(clk::now() - t0).count(),
                        prompt.size());
        const std::vector<float>& lg = fw.logits();
        if (!logits_out.empty()) write_f32(logits_out, lg.data(), lg.size());
        if (!hidden_out.empty()) write_f32(hidden_out, fw.hidden().data(), fw.hidden().size());
        if (topk > 0) {
            const int k = std::min(topk, (int)lg.size());
            std::vector<int> idx(lg.size());
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
            std::printf("top-%d logits after the prompt:\n", k);
            for (int i = 0; i < k; ++i) std::printf("  %6d %+.4f\n", idx[i], lg[idx[i]]);
            std::fflush(stdout);
        }
        std::vector<int32_t> gen;
        for (int step = 0; step < max_new; ++step) {
            const int32_t best = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
            gen.push_back(best);
            std::printf("gen[%d] id=%d\n", step, best);
            std::fflush(stdout);
            if (eos >= 0 && best == eos) break;
            if (step + 1 < max_new) {
                const auto ts = clk::now();
                fw.step(best);
                if (timing)
                    std::printf("gen[%d] step %.2fs\n", step, std::chrono::duration<double>(clk::now() - ts).count());
            }
        }
        if (!tokens_out.empty()) {
            std::ofstream tf(tokens_out);
            if (!tf) throw std::runtime_error("cannot write " + tokens_out);
            for (size_t i = 0; i < prompt.size(); ++i) tf << prompt[i] << (i + 1 < prompt.size() ? " " : "");
            for (int32_t t : gen) tf << " " << t;
            tf << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata nemotron_h_moe: %s\n", e.what());
        return 2;
    }
}

}  // namespace strata::nemotron
