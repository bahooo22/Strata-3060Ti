// S3 step 7 (owner plan 2026-12-20, bold-meadow-rudd.md): unit test for q4lite StatsProvider adapter.
// Tests conversion from q4lite usage profiles (score/longterm) to core::BlockStats.
//
//     cmake --build <build-dir> --target q4_block_stats_adapter_test && q4_block_stats_adapter_test

#include <cstdio>
#include <vector>

#include "strata/core/block_stats.hpp"
#include "q4_block_stats_adapter.hpp"

namespace stats = strata::core;

static bool test_q4_adapter() {
    bool ok = true;
    bool check1 = true, check2 = true, check3 = true;

    // Test 1: adapter with null score returns false.
    strata::q4lite::Q4StatsProvider provider(nullptr, nullptr, 32, 8);
    stats::BlockStats out{};
    check1 &= provider.get_stats(0, out) == false;

    // Test 2: adapter with usage profiles returns per-key heat.
    std::vector<float> score(256, 0.0f);   // 32 layers * 8 experts
    std::vector<float> longterm(256, 0.0f);
    score[5] = 2.0f;    // heat = 2.0 * 16 = 32
    score[17] = 1.0f;   // heat = 1.0 * 16 = 16
    score[100] = 300.0f; // heat = 300 * 16 = 4800
    strata::q4lite::Q4StatsProvider provider2(&score, &longterm, 32, 8);
    check2 &= provider2.get_stats(5, out) && out.key == 5 && out.heat == 32;
    check2 &= provider2.get_stats(17, out) && out.key == 17 && out.heat == 16;
    check2 &= provider2.get_stats(100, out) && out.key == 100 && out.heat == 4800;
    check2 &= provider2.get_stats(200, out) && out.key == 200 && out.heat == 0;  // untouched

    // Test 3: get_all_keys returns n_layers * n_expert keys.
    std::vector<int64_t> keys;
    provider2.get_all_keys(keys);
    check3 &= keys.size() == 256;  // 32 layers * 8 experts
    check3 &= keys[0] == 0 && keys[1] == 1 && keys[255] == 255;

    ok = check1 && check2 && check3;
    std::printf("[PASS/CHECK] Q4 adapter: null=%d, heat=%d, all_keys=%d exact=%d\n",
                int(check1), int(check2), int(check3), int(ok));
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = test_q4_adapter();
    std::printf("q4_block_stats_adapter_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}