// include/strata/qwen35/engine.hpp - the Qwen3.6-35B-A3B (GGUF architecture qwen35moe) engine path as a library:
// `strata` hands a qwen35moe model to it at the top of main() (the family switch), and strata-q36 is a thin wrapper
// around the same entry point.  See src/qwen35/q36_engine.cu.
#pragma once

#include <vector>

namespace strata::qwen35 {

/// The engine's command line (strata's own flag names where they mean the same thing: --native / --model,
/// --max-context, --prefill / --chunk, --serve, --mtp N, --pool-workers, --tokens, --max-new, --no-token-graph; the
/// family's own: --expert-vram, --expert-slots, --hybrid-rows, --cpu-threads).  Returns the process exit code.
int run(int argc, char** argv);

/// W6 S3-LEFT (S3 step 8): copies the engine's per-layer routing scores into out (out[l][e] = routing count of
/// expert e in layer l, halved at each rebalance).  False when the engine never registered its hy (the
/// scorer-indexer gate STRATA_Q36_SCORER_INDEXER=1 is off, or the engine is not initialised).  The face
/// server-level reuse/indexer consumers read; the engine attaches Qwen35StatsProvider itself under the same gate.
bool fill_score_snapshot(std::vector<std::vector<double>>& out);

}  // namespace strata::qwen35
