// tests/q4lite/q4_kv_plan_test.cu - parser tests of the per-layer KV plan (W10 S1-KV, engine/src/q4lite/q4_kv_plan.hpp).
// CPU-only logic (no kernels launched); built by engine/src/q4lite/attn_tests next to q4_attn_test.
//   q4_kv_plan_test            -> "q4_kv_plan_test: PASS (N checks)" and exit 0, or FAIL lines and exit 1
#include "../../src/q4lite/q4_kv_plan.hpp"

#include <cstdio>
#include <cstdlib>

using namespace strata::q4lite;

static int g_checks = 0, g_fail = 0;
static void ck(bool ok, const char* what) {
    ++g_checks;
    if (!ok) { std::printf("FAIL: %s\n", what); ++g_fail; }
}

static void set_env(const char* v) {
#ifdef _WIN32
    _putenv_s("STRATA_Q4_KV_MIX", v);
#else
    setenv("STRATA_Q4_KV_MIX", v, 1);
#endif
}

int main() {
    // q4_kv_plan_apply caches the env on its FIRST call in the process: the valid-spec call comes first
    const bool built = strata::kernels::kKvFp8Built;
    const char* spec = built ? "fp8@0-15,int8@16-25" : "int8@0-15,fp16@16-25";
    set_env(spec);
    Q4KvPlan plan;
    std::string err;
    ck(q4_kv_plan_apply(26, plan, err), "apply of a valid spec");
    ck(plan.active && plan.spec == spec && plan.n_attn == 26, "apply activates the plan and keeps the spec");
    const int first = built ? kKvFp8 : kKvInt8;
    const int second = built ? kKvInt8 : kKvFp16;
    bool fmt_ok = true;
    for (int i = 0; i < 26; ++i) fmt_ok = fmt_ok && (i < 16 ? plan.fmt[i] == first : plan.fmt[i] == second);
    ck(fmt_ok, "the applied plan carries the per-layer formats");

    // q4_kv_plan_parse: the same grammar without the env
    {
        Q4KvPlan p;
        ck(q4_kv_plan_parse("fp8@0-15,int8@16-25", 26, p, err) && p.active, "parse: two ranges");
        ck(q4_kv_plan_parse(" fp8@0-12 , int8@13-25 ", 26, p, err) && p.active, "parse: spaces around items are trimmed");
        ck(q4_kv_plan_parse("int8", 26, p, err) && p.active, "parse: a bare fmt covers every layer");
        ck(q4_kv_plan_parse("fp16@0-0,int8@1-25", 26, p, err) && p.active && p.fmt[0] == kKvFp16 && p.fmt[1] == kKvInt8,
           "parse: a one-token range lo-hi with lo == hi (full coverage)");
        ck(!q4_kv_plan_parse("fp32", 26, p, err), "parse: an unknown fmt is refused");
        ck(!q4_kv_plan_parse("seal4", 26, p, err), "parse: seal4 is refused (its aux state is not per-layer)");
        ck(!q4_kv_plan_parse("seal2", 26, p, err), "parse: seal2 is refused");
        ck(!q4_kv_plan_parse("off", 26, p, err), "parse: 'off' is not a fmt (only the env gate treats it as inactive)");
        ck(!q4_kv_plan_parse("", 26, p, err), "parse: an empty spec leaves layers uncovered");
        ck(!q4_kv_plan_parse("fp8@0-2,int8@1-3", 26, p, err), "parse: an overlapping range is refused");
        ck(!q4_kv_plan_parse("fp8@0-2,int8@4-25", 26, p, err), "parse: a gap (layer 3) is refused");
        ck(!q4_kv_plan_parse("fp8@0-99", 26, p, err), "parse: a range past the last layer is refused");
        ck(!q4_kv_plan_parse("fp8@-1-3", 26, p, err), "parse: a negative range start is refused");
        ck(!q4_kv_plan_parse("fp8@3-1", 26, p, err), "parse: an inverted range is refused");
        ck(!q4_kv_plan_parse("fp8@0", 26, p, err), "parse: a range needs lo-hi");
        ck(!q4_kv_plan_parse("fp8@a", 26, p, err), "parse: a non-numeric range is refused");
        Q4KvPlan p0;
        ck(q4_kv_plan_parse("fp8", 0, p0, err) && !p0.active, "parse: no attention layers leaves the plan inactive");
        if (built)
            ck(q4_kv_plan_parse("fp8", 26, p, err) && p.active && p.fmt[0] == kKvFp8, "parse: fp8 is accepted when the geometry builds it");
        else
            ck(!q4_kv_plan_parse("fp8", 26, p, err), "parse: fp8 is refused when the geometry does not build it");
    }

    // q4_kv_bytes_per_token: the elastic pools' per-cell cost (AttnShape defaults: nkv 2, hd 256)
    {
        const AttnShape as;
        const size_t fp16 = 2048;                                   // 2 x nkv x hd x 2 B
        const size_t q8 = 2 * 2 * 256 + 2 * 2 * (256 / 64) * 2;     // codes + fp16 scales: 1024 + 32
        const size_t q4 = 2 * 2 * strata::kernels::kv_q4_bytes_per_head(256);
        ck(q4_kv_bytes_per_token(as, kKvFp16) == fp16, "bytes: fp16 is 2 x nkv x hd x 2 B");
        ck(q4_kv_bytes_per_token(as, kKvInt8) == q8, "bytes: int8 is codes + scales");
        ck(q4_kv_bytes_per_token(as, kKvFp8) == q8, "bytes: fp8 costs the same as int8");
        ck(q4_kv_bytes_per_token(as, kKvQ4) == q4, "bytes: q4_0 is 2 x per-head q4_0");
        ck(q4_kv_bytes_per_token(as, kKvK8V4) == (size_t) 2 * 256 + 2 * 4 * 2 + 2 * strata::kernels::kv_q4_bytes_per_head(256),
           "bytes: k8v4 is int8 K + its scales + q4_0 V");
        ck(q4_kv_bytes_per_token(as, kKvQ4) < q4_kv_bytes_per_token(as, kKvInt8), "bytes: q4_0 is smaller than int8");
    }

    if (g_fail) { std::printf("q4_kv_plan_test: FAIL (%d of %d checks)\n", g_fail, g_checks); return 1; }
    std::printf("q4_kv_plan_test: PASS (%d checks)\n", g_checks);
    return 0;
}