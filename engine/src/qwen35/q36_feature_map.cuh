// q36 feature map: the startup ledger records of the qwen35moe engine (our file, SRP).
// q36_engine.cu only calls these; the texts and branching live here.
#pragma once

#include <cstddef>
#include <string>

#include "strata/core/feature_ledger.hpp"

namespace strata::qwen35::q36fm {

inline void report_fdec(int fdec, bool kv_q8, bool kv_q4, bool kv_fp8, int kv_type) {
    using strata::core::FeatureStatus;
    if (fdec == 0) strata::core::feature("q36.fdec-decode", FeatureStatus::Off, "--fdec unset: every decode step runs split-K");
    else if (kv_q8 || kv_q4 || kv_fp8)
        strata::core::feature("q36.fdec-decode", FeatureStatus::On,
                              (std::string("unpack in the attention kernel for T <= 4 on KV_") +
                               (kv_fp8 ? "FP8" : (kv_q8 ? "Q8" : "Q4")) + " (--fdec)").c_str());
    else strata::core::feature("q36.fdec-decode", FeatureStatus::Degraded,
                               (std::string("KV type ") + std::to_string(kv_type) +
                                " has no FDEC route: the flag is set and every step still runs split-K").c_str());
}

inline void report_kv_fp8(bool fp8) {
    strata::core::feature("q36.kv-fp8", fp8,
                          fp8 ? "E4M3 KV cells, the 34-byte block ported from qwen4 and nemotron (--kv-type fp8)"
                              : "KV cells are not E4M3: the ported fp8 route stays unused (--kv-type)");
}

inline void report_fa(bool fa_baseline, bool f16lo) {
    using strata::core::FeatureStatus;
    strata::core::feature("q36.fa-variant", fa_baseline ? FeatureStatus::Off : FeatureStatus::On,
                          fa_baseline ? "the 4x32 baseline tile runs (--fa-tile unset)"
                                      : "a non-baseline tile runs the attention launch (--fa-tile)");
    strata::core::feature("q36.f16lo-residual-softmax", f16lo,
                          f16lo ? "STRATA_Q36_F16LO forces the lo-mirror tile"
                                : "unset: the tile chosen by --fa-tile runs");
}

inline void report_pinned_expert_host_memory(int pinned_layers) {
    strata::core::feature("q36.pinned-expert-host-memory", pinned_layers != -1,
                          pinned_layers == -1 ? "the expert host blobs stay pageable (--pinned-layers -1)"
                         : (pinned_layers == 0 ? "the driver's whole pinning budget is taken (--pinned-layers default)"
                                               : "a limited number of layers is pinned (--pinned-layers N)"));
}

inline void report_read_windows(int read_windows) {
    strata::core::feature("q36.read-windows", read_windows > 1,
                          read_windows > 1 ? "the other slots' decode windows are read between two prompt chunks (--read-windows)"
                                           : "one window: the slots are read once per prompt chunk (--read-windows default)");
}

inline void report_super_chunk(int super_n, bool super_capped) {
    using strata::core::FeatureStatus;
    strata::core::feature("q36.super-chunk",
                          super_n > 1 ? (super_capped ? FeatureStatus::Degraded : FeatureStatus::On)
                                      : FeatureStatus::Off,
                          super_capped ? "more sub-chunks were asked for than the xsuper/hsuper budget holds, so the cap binds (--super-chunk)"
                          : (super_n > 1 ? "the prompt is split into sub-chunks (--super-chunk)"
                                         : "one chunk: --super-chunk unset"));
}

inline void report_gdn_checkpoints(int ckpt_n, std::size_t ckpt_bytes, long long ckpt_every) {
    using strata::core::FeatureStatus;
    if (ckpt_n > 0 && ckpt_bytes > 0)
        strata::core::feature("q36.gdn-checkpoints", FeatureStatus::On,
                              (std::to_string(ckpt_n) + " slots x " + std::to_string(ckpt_bytes / 1048576) +
                               " MiB every " + std::to_string(ckpt_every) +
                               " tokens (STRATA_Q36_CKPT_N/EVERY)").c_str());
    else
        strata::core::feature("q36.gdn-checkpoints", FeatureStatus::Off,
                              ckpt_bytes > 0 ? "STRATA_Q36_CKPT_N unset or 0: a resume rereads the prompt"
                                             : "no GDN layers in this model: there is nothing to snapshot");
}

inline void report_kv_stream(bool on, const char* detail) {
    strata::core::feature("q36.kv-stream", on, on && detail && detail[0] ? detail : "off: KV lives in VRAM only");
}

inline void report_run(int n_sess, bool scorer_gate, bool profile, bool fa_check) {
    strata::core::feature("q36.batch-sessions", n_sess > 1,
                          (std::to_string(n_sess) + (n_sess > 1 ? " sessions share one decode window (--batch)"
                                                                : " session: --batch unset")).c_str());
    strata::core::feature("q36.scorer-indexer", scorer_gate,
                          scorer_gate ? "STRATA_Q36_SCORER_INDEXER=1: eviction reads the scorer, not the LFU stamp"
                                      : "unset: eviction stays LFU (byte-identical path)");
    strata::core::feature("q36.request-profile", profile,
                          profile ? "STRATA_Q36_PROFILE=1: a phase breakdown after every DONE"
                                  : "unset: no phase timings");
    strata::core::feature("q36.fa-check", fa_check,
                          fa_check ? "STRATA_Q36_FA_CHECK=1: attention compared against the GEMM path"
                                   : "unset: no attention cross-check");
    strata::core::print_feature_banner();   // stderr only: stdout is the READY/ERR protocol the harness parses
}

}  // namespace strata::qwen35::q36fm
