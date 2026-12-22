// src/q4lite/q4_kv_plan.hpp - the per-layer KV format plan of the q4lite attention layers (wave W10 S1-KV, task S1-KV-2026-12-22).
//
// Today the KV dtype is one per run: --kv sets g_kv_fmt process-wide (q4_attn.cu) and every attention layer carves its
// pools from it.  AttnState.kv_fmt is already a per-layer field and the read launchers already look at it - this header
// adds the missing piece: WHICH attention layer gets WHICH format, from the env gate STRATA_Q4_KV_MIX.
//
// Spec grammar (comma-separated items, attention-layer indices 0..n_attn-1):
//     fp8                      every layer fp8
//     fp8@0-15,int8@16-25      ranges; a bare fmt covers all layers, an item may not overlap an earlier one
// Allowed fmts: fp16 | int8 | fp8 | k8v4 | q4_0 (seal4 / seal2 are refused: their aux state is not per-layer).
// fp8 needs a build with STRATA_KV_FP8 (kKvFp8Built).  Empty env, "0" or a parse failure -> plan inactive (the caller
// keeps the process-wide fmt, byte-identical to the code as it was).
#pragma once

#include "q4_attn.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q4.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::q4lite {

struct Q4KvPlan {
    bool active = false;
    std::string spec;      // the env value it was parsed from
    std::vector<int> fmt;  // per attention layer index (0..n_attn-1), AttnKvFormat values
    int n_attn = 0;
};

// KV bytes per token of one attention layer for a format (the elastic pools' per-cell cost, page 4 cells):
// fp16 2 x nkv x hd x 2 B; int8 / fp8 2 x nkv x hd B of codes + 2 x nkv x (hd / 64) x 2 B of scales; q4_0 2 x per-head
// q4_0; k8v4 int8 K + its scales + q4_0 V.  Same arithmetic as kv_pool_bytes() per position.
inline size_t q4_kv_bytes_per_token(const AttnShape& s, int fmt) {
    const size_t nkv = (size_t) s.nkv, hd = (size_t) s.hd;
    switch (fmt) {
        case kKvInt8:
        case kKvFp8: return 2 * nkv * hd + 2 * nkv * (hd / 64) * 2;
        case kKvQ4: return 2 * nkv * strata::kernels::kv_q4_bytes_per_head(s.hd);
        case kKvK8V4: return nkv * hd + nkv * (hd / 64) * 2 + nkv * strata::kernels::kv_q4_bytes_per_head(s.hd);
        default: return 2 * nkv * hd * 2;   // fp16 (and the seal formats, which the plan refuses anyway)
    }
}

inline bool q4_kv_plan_parse_item(const std::string& item, int n_attn, std::vector<int>& fmt, std::string& err) {
    const size_t at = item.find('@');
    std::string name = item.substr(0, at);
    int f = -1;
    if (!attn_parse_kv_format(name.c_str(), f)) { err = "unknown KV format '" + name + "'"; return false; }
    if (f == kKvSeal4 || f == kKvSeal2) { err = "seal formats are not per-layer (" + name + ")"; return false; }
    if (f == kKvFp8 && !strata::kernels::kKvFp8Built) { err = "fp8 is not built into this geometry"; return false; }
    int lo = 0, hi = n_attn - 1;
    if (at != std::string::npos) {
        const std::string rng = item.substr(at + 1);
        const size_t dash = rng.find('-');
        if (dash == std::string::npos) { err = "range '" + rng + "' needs lo-hi"; return false; }
        try {
            lo = std::stoi(rng.substr(0, dash));
            hi = std::stoi(rng.substr(dash + 1));
        } catch (const std::exception&) { err = "range '" + rng + "' is not numeric"; return false; }
        if (lo < 0 || hi >= n_attn || lo > hi) { err = "range '" + rng + "' outside 0.." + std::to_string(n_attn - 1); return false; }
    }
    for (int i = lo; i <= hi; ++i) {
        if (fmt[i] >= 0) { err = "layer " + std::to_string(i) + " is covered twice"; return false; }
        fmt[i] = f;
    }
    return true;
}

inline bool q4_kv_plan_parse(const std::string& spec, int n_attn, Q4KvPlan& out, std::string& err) {
    out = Q4KvPlan();
    out.spec = spec;
    out.n_attn = n_attn;
    if (n_attn <= 0) return true;   // no attention layers: nothing to plan
    out.fmt.assign((size_t) n_attn, -1);
    size_t pos = 0;
    while (pos <= spec.size()) {
        const size_t comma = spec.find(',', pos);
        const std::string item = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        // trim spaces
        size_t a = 0, b = item.size();
        while (a < b && isspace((unsigned char) item[a])) ++a;
        while (b > a && isspace((unsigned char) item[b - 1])) --b;
        const std::string tok = item.substr(a, b - a);
        if (!tok.empty() && !q4_kv_plan_parse_item(tok, n_attn, out.fmt, err)) return false;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    for (int i = 0; i < n_attn; ++i)
        if (out.fmt[i] < 0) { err = "attention layer " + std::to_string(i) + " has no format"; return false; }
    out.active = true;
    return true;
}

// the lazy env getter: STRATA_Q4_KV_MIX is read once per process; the parse runs on the first apply (n_attn is known
// only at engine init).  Returns false with err on a bad spec; an empty / "0" env leaves the plan inactive.
inline bool q4_kv_plan_apply(int n_attn, Q4KvPlan& out, std::string& err) {
    static std::string spec;
    static bool read = false;
    if (!read) {
        const char* v = std::getenv("STRATA_Q4_KV_MIX");
        if (v) spec = v;
        read = true;
    }
    out = Q4KvPlan();
    if (spec.empty() || spec == "0" || strcmp(spec.c_str(), "off") == 0) return true;
    out.spec = spec;
    out.n_attn = n_attn;
    out.fmt.assign((size_t) std::max(n_attn, 0), -1);
    size_t pos = 0;
    while (pos <= spec.size()) {
        const size_t comma = spec.find(',', pos);
        const std::string item = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        size_t a = 0, b = item.size();
        while (a < b && isspace((unsigned char) item[a])) ++a;
        while (b > a && isspace((unsigned char) item[b - 1])) --b;
        const std::string tok = item.substr(a, b - a);
        if (!tok.empty() && !q4_kv_plan_parse_item(tok, n_attn, out.fmt, err)) return false;
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    if (n_attn > 0)
        for (int i = 0; i < n_attn; ++i)
            if (out.fmt[i] < 0) { err = "attention layer " + std::to_string(i) + " has no format"; return false; }
    out.active = n_attn > 0;
    return true;
}

}  // namespace strata::q4lite