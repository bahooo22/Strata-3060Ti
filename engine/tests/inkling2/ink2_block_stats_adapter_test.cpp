// S3 step 9 (owner plan 2026-12-20, bold-meadow-rudd.md): unit test for inkling2 StatsProvider adapter.
// Tests conversion from inkling2 BackendStats (aggregate) to core::BlockStats.
//
//     cmake --build <build-dir> --target ink2_block_stats_adapter_test && ink2_block_stats_adapter_test

#include <cstdio>
#include <vector>

#include "strata/core/block_stats.hpp"
#include "ink2_block_stats_adapter.hpp"

namespace stats = strata::core;

static bool test_ink2_adapter() {
    bool ok = true;
    bool check1 = true, check2 = true, check3 = true;

    // Test 1: adapter with zero stats returns zero hits/misses.
    strata::inkling2::Ink2StatsProvider provider(0, 0, 32, 8);
    stats::BlockStats out{};
    check1 &= provider.get_stats(0, out) && out.key == 0 && out.hits == 0 && out.misses == 0;

    // Test 2: adapter distributes aggregate stats evenly.
    // 256 keys total (32 layers * 8 experts), 1000 selections, 100 misses
    // Each key gets: hits = 1000 / 256 = 3, misses = 100 / 256 = 0
    strata::inkling2::Ink2StatsProvider provider2(1000, 100, 32, 8);
    check2 &= provider2.get_stats(0, out) && out.key == 0 && out.hits == 3 && out.misses == 0;
    check2 &= provider2.get_stats(128, out) && out.key == 128 && out.hits == 3 && out.misses == 0;
    check2 &= provider2.get_stats(255, out) && out.key == 255 && out.hits == 3 && out.misses == 0;
    check2 &= out.heat == 0 && out.last_used == 0;  // not tracked in BackendStats

    // Test 3: get_all_keys returns n_layers * n_expert keys.
    std::vector<int64_t> keys;
    provider2.get_all_keys(keys);
    check3 &= keys.size() == 256;  // 32 layers * 8 experts
    check3 &= keys[0] == 0 && keys[1] == 1 && keys[255] == 255;

    ok = check1 && check2 && check3;
    std::printf("[PASS/CHECK] Ink2 adapter: zero=%d, distribute=%d, all_keys=%d exact=%d\n",
                int(check1), int(check2), int(check3), int(ok));
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = test_ink2_adapter();
    std::printf("ink2_block_stats_adapter_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}