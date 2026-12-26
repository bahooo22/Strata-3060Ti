// q4 feature map: the startup ledger records of the q4 (qwen4) engine path (our file, SRP).
// generate.cpp only calls these; the texts and branching live here.
#pragma once

#include <string>

#include "strata/core/feature_ledger.hpp"

namespace strata::program::q4_features {

inline void report_l3_prefetch(bool on, int top) {
    using strata::core::FeatureStatus;
    if (on)
        strata::core::feature("q4.l3-prefetch", FeatureStatus::On,
                              ("the next layer's top " + std::to_string(top) +
                               " non-resident experts, routers mirrored in RAM (STRATA_L3_PF_TOP)").c_str());
    else
        strata::core::feature("q4.l3-prefetch", FeatureStatus::Off,
                              "asked for, but the RAM copy / AVX2 / single GPU / BF16 router conditions failed");
}

inline void report_session(bool captured, bool no_capture, bool no_pool, bool native_pack, bool split_stages) {
    using strata::core::FeatureStatus;
    strata::core::feature("q4.layer-graphs",
                          captured ? FeatureStatus::On : (no_capture ? FeatureStatus::Off : FeatureStatus::Degraded),
                          captured ? "one captured graph per layer, replayed by session_loop"
                          : (no_capture ? "--no-capture: session_token launches every layer separately"
                                        : "capture was asked for and did not happen: the engine runs without graphs"));
    strata::core::feature("q4.cpu-expert-pool", !no_pool,
                          (!no_pool ? "the routed experts run on the CPU pool between the captured graphs"
                                    : "--no-pool: the GPU-only floor, no host experts"));
    strata::core::feature("q4.native-expert-pack", native_pack,
                          native_pack ? "the native expert pack: verify windows only, no session graphs"
                                      : "the packed expert layout is not native to this build");
    strata::core::feature("q4.gpu-stage-split", split_stages,
                          split_stages ? "layers split across stages; whole-model replay is refused"
                                       : "one stage owns the whole model");
    strata::core::print_feature_banner();   // stderr only: the protocol line that follows is the harness's
}

}  // namespace strata::program::q4_features
