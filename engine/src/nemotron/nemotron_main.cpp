// src/nemotron/nemotron_main.cpp - entry for the Nemotron 3.5 Lightning (nemotron_h_moe) backend.
// Stage 1 of the port: read the GGUF, run the architecture guard and the family geometry, print the summary.
// The forward (Mamba-2 mixer, attention, MoE on the expert cache) and the server come next.
#include "nemotron_engine.hpp"

#include <cstdio>
#include <cstring>
#include <string>

#include "nemotron_geometry.hpp"
#include "strata/artifact/gguf_reader.hpp"

namespace strata::nemotron {

namespace {

void usage() {
    std::printf(
        "strata <model.gguf> [--family-info]   Nemotron 3.5 Lightning (nemotron_h_moe)\n"
        "  --family-info   print the geometry read from the GGUF metadata and exit\n");
}

}  // namespace

int run(int argc, char** argv) {
    std::string path;
    bool info = false;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (std::strcmp(a, "--family-info") == 0 || std::strcmp(a, "--info") == 0) {
            info = true;
            continue;
        }
        if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
            usage();
            return 0;
        }
        if (std::strcmp(a, "--model") == 0 && i + 1 < argc) {
            path = argv[++i];
            continue;
        }
        if (a[0] != '-' && path.empty()) {
            path = a;
            continue;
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
        std::fputs(summary(g).c_str(), stdout);
        if (!info)
            std::printf("  (stage 1: metadata and geometry only; the forward path is the next stage)\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata nemotron_h_moe: %s\n", e.what());
        return 2;
    }
}

}  // namespace strata::nemotron
