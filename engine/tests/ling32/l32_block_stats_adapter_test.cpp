// S3 step 5 (owner plan 2026-12-20, bold-meadow-rudd.md): unit test for ling32 StatsProvider adapter.
// Tests conversion from ling32::TierStats to core::BlockStats.
//
//     cmake --build <build-dir> --target l32_block_stats_adapter_test && l32_block_stats_adapter_test

#include <cstdio>
#include <vector>

#include "strata/core/block_stats.hpp"
#include "l32_block_stats_adapter.hpp"

namespace stats = strata::core;

static bool test_l32_adapter() {
    bool ok = true;
    bool check1 = true, check2 = true, check3 = true;

    // Test 1: adapter with null stats returns false.
    strata::ling32::Ling32StatsProvider provider(nullptr, 32, 8);
    stats::BlockStats out{};
    check1 &= provider.get_stats(0, out) == false;

    // Test 2: adapter with stats returns aggregated hit/miss for all keys.
    strata::ling32::TierStats tier_stats{};
    tier_stats.hit_vram = 100;
    tier_stats.hit_dyn_pf = 50;
    tier_stats.miss_zc_host = 30;
    tier_stats.miss_stage_ssd = 20;
    strata::ling32::Ling32StatsProvider provider2(&tier_stats, 32, 8);
    check2 &= provider2.get_stats(0, out) && out.key == 0;
    check2 &= out.hits == 150 && out.misses == 50;  // 100+50 hits, 30+20 misses
    check2 &= out.heat == 0 && out.last_used == 0;  // not tracked in TierStats

    // Test 3: get_all_keys returns n_layers * n_expert keys.
    std::vector<int64_t> keys;
    provider2.get_all_keys(keys);
    check3 &= keys.size() == 256;  // 32 layers * 8 experts
    check3 &= keys[0] == 0 && keys[1] == 1 && keys[255] == 255;

    ok = check1 && check2 && check3;
    std::printf("[PASS/CHECK] L32 adapter: null=%d, aggregate=%d, all_keys=%d exact=%d\n",
                int(check1), int(check2), int(check3), int(ok));
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = test_l32_adapter();
    std::printf("l32_block_stats_adapter_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}