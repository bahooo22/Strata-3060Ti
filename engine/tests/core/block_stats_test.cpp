// S3 step 2 (owner plan 2026-12-20, bold-meadow-rudd.md): unit test for BlockStats/StatsProvider
// Pull-interface. Tests the minimal contract for server-level reuse/indexer.
//
//     cmake --build <build-dir> --target block_stats_test && block_stats_test

#include <cstdio>
#include <vector>

#include "strata/core/block_stats.hpp"

namespace stats = strata::core;

/// Minimal test implementation of StatsProvider for unit testing.
class TestStatsProvider : public stats::StatsProvider {
public:
    std::vector<stats::BlockStats> data;

    bool get_stats(int64_t key, stats::BlockStats& out) const override {
        for (const auto& bs : data) {
            if (bs.key == key) {
                out = bs;
                return true;
            }
        }
        return false;
    }

    void get_all_keys(std::vector<int64_t>& keys_out) const override {
        keys_out.clear();
        keys_out.reserve(data.size());
        for (const auto& bs : data) {
            keys_out.push_back(bs.key);
        }
    }
};

static bool test_block_stats() {
    bool ok = true;
    bool check1 = true, check2 = true, check3 = true;

    // Test 1: BlockStats default construction.
    stats::BlockStats bs{};
    check1 &= bs.key == -1 && bs.hits == 0 && bs.misses == 0 && bs.heat == 0 && bs.last_used == 0;

    // Test 2: TestStatsProvider get_stats for existing and non-existing keys.
    TestStatsProvider provider;
    provider.data.push_back(stats::BlockStats(100, 50, 10, 7, 1234));
    provider.data.push_back(stats::BlockStats(200, 30, 20, 3, 5678));
    provider.data.push_back(stats::BlockStats(300, 10, 30, 1, 9012));

    stats::BlockStats out{};
    check2 &= provider.get_stats(100, out) && out.key == 100 && out.hits == 50 && out.misses == 10 && out.heat == 7 && out.last_used == 1234;
    check2 &= provider.get_stats(200, out) && out.key == 200 && out.hits == 30 && out.misses == 20 && out.heat == 3 && out.last_used == 5678;
    check2 &= provider.get_stats(400, out) == false;  // non-existing key

    // Test 3: get_all_keys and get_stats_batch.
    std::vector<int64_t> keys;
    provider.get_all_keys(keys);
    check3 &= keys.size() == 3 && keys[0] == 100 && keys[1] == 200 && keys[2] == 300;

    const int64_t batch_keys[] = {100, 200, 300};
    stats::BlockStats batch_out[3]{};
    provider.get_stats_batch(batch_keys, 3, batch_out);
    check3 &= batch_out[0].key == 100 && batch_out[0].hits == 50;
    check3 &= batch_out[1].key == 200 && batch_out[1].heat == 3;
    check3 &= batch_out[2].key == 300 && batch_out[2].misses == 30;

    ok = check1 && check2 && check3;
    std::printf("[PASS/CHECK] Block stats: default=%d, get_stats=%d, get_all_and_batch=%d exact=%d\n",
                int(check1), int(check2), int(check3), int(ok));
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = test_block_stats();
    std::printf("block_stats_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}