// S3 step 8 (owner plan 2026-12-20, bold-meadow-rudd.md): unit test for qwen35 StatsProvider adapter.
// Tests conversion from qwen35 per-layer routing scores to core::BlockStats.
//
//     cmake --build <build-dir> --target q36_block_stats_adapter_test && q36_block_stats_adapter_test

#include <cstdio>
#include <vector>

#include "strata/core/block_stats.hpp"
#include "q36_block_stats_adapter.hpp"

namespace stats = strata::core;

static bool test_qwen35_adapter() {
    bool ok = true;
    bool check1 = true, check2 = true, check3 = true;

    // Test 1: adapter with null scores returns false.
    strata::qwen35::Qwen35StatsProvider provider(nullptr, 32, 8);
    stats::BlockStats out{};
    check1 &= provider.get_stats(0, out) == false;

    // Test 2: adapter with per-layer scores returns per-key heat.
    std::vector<std::vector<double>> scores(32, std::vector<double>(8, 0.0));  // 32 layers * 8 experts
    scores[0][5] = 2.0;    // layer 0, expert 5: heat = 2.0 * 16 = 32
    scores[1][3] = 1.0;    // layer 1, expert 3: heat = 1.0 * 16 = 16
    scores[2][7] = 300.0;  // layer 2, expert 7: heat = 300 * 16 = 4800
    strata::qwen35::Qwen35StatsProvider provider2(&scores, 32, 8);
    // Global key = layer * n_expert + expert
    check2 &= provider2.get_stats(0 * 8 + 5, out) && out.key == 5 && out.heat == 32;
    check2 &= provider2.get_stats(1 * 8 + 3, out) && out.key == 11 && out.heat == 16;
    check2 &= provider2.get_stats(2 * 8 + 7, out) && out.key == 23 && out.heat == 4800;
    check2 &= provider2.get_stats(3 * 8 + 0, out) && out.key == 24 && out.heat == 0;  // untouched

    // Test 3: get_all_keys returns n_layers * n_expert keys.
    std::vector<int64_t> keys;
    provider2.get_all_keys(keys);
    check3 &= keys.size() == 256;  // 32 layers * 8 experts
    check3 &= keys[0] == 0 && keys[1] == 1 && keys[255] == 255;

    ok = check1 && check2 && check3;
    std::printf("[PASS/CHECK] Qwen35 adapter: null=%d, heat=%d, all_keys=%d exact=%d\n",
                int(check1), int(check2), int(check3), int(ok));
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = test_qwen35_adapter();
    std::printf("q36_block_stats_adapter_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}