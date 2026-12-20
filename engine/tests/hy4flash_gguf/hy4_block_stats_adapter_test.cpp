// S3 step 6 (owner plan 2026-12-20, bold-meadow-rudd.md): unit test for hy4flash StatsProvider adapter.
// Tests conversion from hy4_flash::ExpertHeat to core::BlockStats.
//
//     cmake --build <build-dir> --target hy4_block_stats_adapter_test && hy4_block_stats_adapter_test

#include <cstdio>
#include <vector>

#include "strata/core/block_stats.hpp"
#include "hy4_block_stats_adapter.hpp"

namespace stats = strata::core;

static bool test_hy4_adapter() {
    bool ok = true;
    bool check1 = true, check2 = true, check3 = true;

    // Test 1: adapter with null heat returns false.
    strata::hy4flash::Hy4StatsProvider provider(nullptr, 32, 8);
    stats::BlockStats out{};
    check1 &= provider.get_stats(0, out) == false;

    // Test 2: adapter with ExpertHeat returns per-key heat.
    strata::hy4_flash::ExpertHeat heat;
    heat.reset(256);  // 32 layers * 8 experts
    heat.observe(5);   // heat[5] = 1
    heat.observe(5);   // heat[5] = 2
    heat.observe(17);  // heat[17] = 1
    strata::hy4flash::Hy4StatsProvider provider2(&heat, 32, 8);
    check2 &= provider2.get_stats(5, out) && out.key == 5 && out.heat == 2;
    check2 &= provider2.get_stats(17, out) && out.key == 17 && out.heat == 1;
    check2 &= provider2.get_stats(100, out) && out.key == 100 && out.heat == 0;  // untouched

    // Test 3: get_all_keys returns n_layers * n_expert keys.
    std::vector<int64_t> keys;
    provider2.get_all_keys(keys);
    check3 &= keys.size() == 256;  // 32 layers * 8 experts
    check3 &= keys[0] == 0 && keys[1] == 1 && keys[255] == 255;

    ok = check1 && check2 && check3;
    std::printf("[PASS/CHECK] Hy4 adapter: null=%d, heat=%d, all_keys=%d exact=%d\n",
                int(check1), int(check2), int(check3), int(ok));
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = test_hy4_adapter();
    std::printf("hy4_block_stats_adapter_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}