// S3 step 3 (owner plan 2026-12-20, bold-meadow-rudd.md): unit test for BlockPool.
// Tests server-level block pool / prefix-cache over BlockStats.
//
//     cmake --build <build-dir> --target block_pool_test && block_pool_test

#include <cstdio>
#include <vector>

#include "strata/core/block_pool.hpp"

namespace pool = strata::core;

static bool test_block_pool() {
    bool ok = true;
    bool check1 = true, check2 = true, check3 = true, check4 = true;

    // Test 1: init and mark_resident.
    pool::BlockPool bp;
    bp.init(4);  // max 4 blocks
    bp.mark_resident(100, 0, false);
    bp.mark_resident(200, 1, false);
    bp.mark_resident(300, 2, true);  // pinned
    check1 &= bp.is_resident(100) == 0 && bp.is_resident(200) == 1 && bp.is_resident(300) == 2;
    check1 &= bp.is_resident(400) == -1;  // not resident

    // Test 2: touch updates last_used.
    bp.touch(100);
    pool::BlockStats stats{};
    check2 &= bp.get_stats(100, stats) && stats.key == 100;
    check2 &= bp.get_stats(400, stats) == false;  // not resident

    // Test 3: eviction when full (coldest unpinned evicted).
    bp.mark_resident(400, 3, false);  // now 4 blocks, full
    bp.touch(200);  // make 200 hotter than 100
    bp.mark_resident(500, 4, false);  // triggers eviction (100 is coldest unpinned)
    check3 &= bp.is_resident(100) == -1;  // evicted
    check3 &= bp.is_resident(200) >= 0 && bp.is_resident(300) >= 0 && bp.is_resident(400) >= 0;
    check3 &= bp.is_resident(500) >= 0;  // newly loaded

    // Test 4: mark_evicted and get_resident_keys.
    int64_t key_300 = 300;
    bp.mark_evicted(key_300);
    check4 &= bp.is_resident(300) == -1;
    std::vector<int64_t> keys;
    bp.get_resident_keys(keys);
    check4 &= keys.size() == 3;  // 200, 400, 500 remain (300 evicted, 100 was evicted earlier)

    ok = check1 && check2 && check3 && check4;
    std::printf("[PASS/CHECK] Block pool: init_resident=%d, touch_stats=%d, evict_coldest=%d, evict_keys=%d exact=%d\n",
                int(check1), int(check2), int(check3), int(check4), int(ok));
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = test_block_pool();
    std::printf("block_pool_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}