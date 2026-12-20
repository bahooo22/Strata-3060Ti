// S3 step 4 (owner plan 2026-12-20, bold-meadow-rudd.md): unit test for nemochonk StatsProvider adapter.
// Tests conversion from nemochonk::live::Policy to core::BlockStats.
//
//     cmake --build <build-dir> --target nc_block_stats_adapter_test && nc_block_stats_adapter_test

#include <cstdio>
#include <vector>

#include "strata/core/block_stats.hpp"
#include "engine/block_stats_adapter.hpp"

namespace stats = strata::core;
namespace nemochonk_live = strata::nemochonk::live;

static bool test_nc_adapter() {
    bool ok = true;
    bool check1 = true, check2 = true, check3 = true;

    // Test 1: adapter with empty policy returns false for all keys.
    nemochonk_live::Policy policy{};
    strata::nemochonk::NemochonkStatsProvider provider(&policy, 128);
    stats::BlockStats out{};
    check1 &= provider.get_stats(0, out) == true;  // key 0 exists (n_expert=128)
    check1 &= provider.get_stats(128, out) == false;  // key 128 out of range
    check1 &= provider.get_stats(-1, out) == false;  // negative key

    // Test 2: observe updates heat/last, adapter reflects changes.
    const int ids[] = {5, 17, 33};
    policy.observe(ids, 3, 1, false);  // decode: heat[5]=1, heat[17]=1, heat[33]=1
    check2 &= provider.get_stats(5, out) && out.key == 5 && out.heat == 1 && out.last_used == 1;
    check2 &= provider.get_stats(17, out) && out.key == 17 && out.heat == 1 && out.last_used == 1;
    check2 &= provider.get_stats(33, out) && out.key == 33 && out.heat == 1 && out.last_used == 1;
    check2 &= provider.get_stats(100, out) && out.key == 100 && out.heat == 0 && out.last_used == 0;  // untouched

    // Test 3: get_all_keys returns 0..n_expert-1.
    std::vector<int64_t> keys;
    provider.get_all_keys(keys);
    check3 &= keys.size() == 128;
    check3 &= keys[0] == 0 && keys[1] == 1 && keys[127] == 127;

    ok = check1 && check2 && check3;
    std::printf("[PASS/CHECK] NC adapter: bounds=%d, observe=%d, all_keys=%d exact=%d\n",
                int(check1), int(check2), int(check3), int(ok));
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = test_nc_adapter();
    std::printf("nc_block_stats_adapter_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}