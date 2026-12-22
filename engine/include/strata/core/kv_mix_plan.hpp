// include/strata/core/kv_mix_plan.hpp - the per-layer KV format plan of the QSA layers (wave W10 S1-KV, task S1-KV-2026-12-22).
//
// --kv sets the g_kv_* globals (layer.cpp) process-wide and every QSA layer carves its pools from them.  This header
// adds the missing piece: WHICH QSA layer gets WHICH format, from the env gate STRATA_Q4_KV_MIX - the same spec the
// q4lite engine reads (src/q4lite/q4_kv_plan.hpp), grammar item for item, so one knob drives both engines.
//
// Spec grammar (comma-separated items, QSA-layer ordinals 0..n_qsa-1; a QSA layer's ordinal is layer / qsa_interval):
//     fp8                      every layer fp8
//     fp8@0-15,int8@16-25      ranges; a bare fmt covers all layers, an item may not overlap an earlier one
// Allowed fmts: fp16 | int8 | fp8 | k8v4 | q4_0 (the CLI's alias q4).  fp8 needs a build with STRATA_KV_FP8
// (kKvFp8Built).  Empty env, "0", "off" or a parse failure -> the plan is inactive and the engine keeps the
// process-wide --kv, byte-identical to the code as it was.
#pragma once

#include "strata/kernels/kv_fp8.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::core {

/// What a plan item can name: the QsaState bools (kv_int8 / kv_fp8 / kv_q4 / kv_hybrid, layer.hpp) in one enum.
/// fp8 is INT8's pool layout with E4M3 bytes (kv_fp8.hpp), so kMixFp8 sets kv_int8 AND kv_fp8; the snapshot's
/// format code carries fp8 as +32 on top of kKvInt8 (conversation_snapshot.cpp).
enum MixKvFmt : int {
    kMixFp16 = 0,
    kMixInt8,
    kMixFp8,
    kMixK8v4,
    kMixQ4,
};

struct QsaKvMixPlan {
    bool active = false;
    std::string spec;      ///< the env value it was parsed from
    std::vector<int> fmt;  ///< per QSA-layer ordinal (0..n_qsa-1), MixKvFmt values
    int n_qsa = 0;
};

/// The state bools one plan format maps to (the arithmetic qsa_state_init applies from the globals).
inline void qsa_kv_mix_fmt_bools(int fmt, bool& int8, bool& fp8, bool& q4, bool& hybrid) {
    int8 = fmt == kMixInt8 || fmt == kMixFp8;
    fp8 = fmt == kMixFp8;
    q4 = fmt == kMixQ4;
    hybrid = fmt == kMixK8v4;
}

inline bool qsa_kv_mix_parse_item(const std::string& item, int n_qsa, std::vector<int>& fmt, std::string& err) {
    const size_t at = item.find('@');
    const std::string name = item.substr(0, at);
    int f = -1;
    if (name == "fp16") {
        f = kMixFp16;
    } else if (name == "int8") {
        f = kMixInt8;
    } else if (name == "fp8") {
        if (!strata::kernels::kKvFp8Built) { err = "fp8 is not built into this geometry"; return false; }
        f = kMixFp8;
    } else if (name == "k8v4") {
        f = kMixK8v4;
    } else if (name == "q4_0" || name == "q4") {
        f = kMixQ4;   // the CLI's alias (generate.cpp: --kv q4)
    } else {
        err = "unknown KV format '" + name + "'";
        return false;
    }
    int lo = 0, hi = n_qsa - 1;
    if (at != std::string::npos) {
        const std::string rng = item.substr(at + 1);
        const size_t dash = rng.find('-');
        if (dash == std::string::npos) { err = "range '" + rng + "' needs lo-hi"; return false; }
        try {
            lo = std::stoi(rng.substr(0, dash));
            hi = std::stoi(rng.substr(dash + 1));
        } catch (const std::exception&) { err = "range '" + rng + "' is not numeric"; return false; }
        if (lo < 0 || hi >= n_qsa || lo > hi) {
            err = "range '" + rng + "' outside 0.." + std::to_string(n_qsa - 1);
            return false;
        }
    }
    for (int i = lo; i <= hi; ++i) {
        if (fmt[i] >= 0) { err = "layer " + std::to_string(i) + " is covered twice"; return false; }
        fmt[i] = f;
    }
    return true;
}

// The lazy env getter: STRATA_Q4_KV_MIX is read once per process; the parse runs on the first apply (n_qsa is known
// only once the geometry is final).  Returns false with err on a bad spec; an empty / "0" / "off" env leaves the plan
// inactive.  generate.cpp validates the spec before any sizing runs, so a failure here is unreachable in practice.
inline bool qsa_kv_mix_apply(int n_qsa, QsaKvMixPlan& out, std::string& err) {
    static std::string spec;
    static bool read = false;
    if (!read) {
        const char* v = std::getenv("STRATA_Q4_KV_MIX");
        if (v) spec = v;
        read = true;
    }
    out = QsaKvMixPlan();
    if (spec.empty() || spec == "0" || strcmp(spec.c_str(), "off") == 0) return true;
    out.spec = spec;
    out.n_qsa = n_qsa;
    out.fmt.assign((size_t) std::max(n_qsa, 0), -1);
    size_t pos = 0;
    while (pos <= spec.size()) {
        const size_t comma = spec.find(',', pos);
        const std::string item = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        size_t a = 0, b = item.size();
        while (a < b && isspace((unsigned char) item[a])) ++a;
        while (b > a && isspace((unsigned char) item[b - 1])) --b;
        const std::string tok = item.substr(a, b - a);
        if (!tok.empty() && !qsa_kv_mix_parse_item(tok, n_qsa, out.fmt, err)) return false;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    if (n_qsa > 0)
        for (int i = 0; i < n_qsa; ++i)
            if (out.fmt[i] < 0) { err = "QSA layer " + std::to_string(i) + " has no format"; return false; }
    out.active = n_qsa > 0;
    return true;
}

}  // namespace strata::core