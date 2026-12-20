// S4 step 1 (owner plan 2026-12-20, bold-meadow-rudd.md): unit test for StatsCollector.
// Tests block access event logging to CSV file.
//
//     cmake --build <build-dir> --target block_stats_log_test && block_stats_log_test

#include <cstdio>
#include <string>
#include <vector>

#include "strata/core/block_stats_log.hpp"

static bool test_stats_collector() {
    bool ok = true;
    bool check1 = true, check2 = true, check3 = true;

    const std::string test_path = "F:/tmp/block_stats_log_test.csv";

    // Test 1: open and log events.
    strata::core::StatsCollector collector;
    check1 &= collector.open(test_path);
    check1 &= collector.buffered_count() == 0;

    // Log 3 events
    strata::core::BlockAccessEvent e1{1, 100, true, 1234567890, 10, 0, 3000};
    strata::core::BlockAccessEvent e2{1, 101, false, 1234567891, 11, 0, 500};
    strata::core::BlockAccessEvent e3{2, 200, true, 1234567892, 20, 1, 65535};

    collector.log(e1);
    collector.log(e2);
    collector.log(e3);

    check1 &= collector.buffered_count() == 3;

    // Test 2: flush writes to file.
    collector.flush();
    check2 &= collector.buffered_count() == 0;

    // Read back and verify
    FILE* f = std::fopen(test_path.c_str(), "r");
    check2 &= f != nullptr;
    if (f) {
        char line[256];
        int line_count = 0;
        const unsigned int heat_want[3] = {3000u, 500u, 65535u};
        while (std::fgets(line, sizeof(line), f)) {
            ++line_count;
            // Verify CSV format: request_id, block_key, hit, timestamp_us, context_pos, request_type, heat
            unsigned long long req_id;
            long long block_key;
            int hit, ctx_pos, req_type;
            unsigned long long ts;
            unsigned int heat;
            int parsed = std::sscanf(line, "%llu,%lld,%d,%llu,%d,%d,%u",
                                     &req_id, &block_key, &hit, &ts, &ctx_pos, &req_type, &heat);
            check2 &= parsed == 7;
            check2 &= heat == heat_want[line_count - 1];  // heat survives the roundtrip
        }
        std::fclose(f);
        check2 &= line_count == 3;
    }

    // Test 3: close flushes and clears.
    collector.log(e1);
    check3 &= collector.buffered_count() == 1;
    collector.close();
    check3 &= collector.buffered_count() == 0;

    // Clean up
    std::remove(test_path.c_str());

    ok = check1 && check2 && check3;
    std::printf("[PASS/CHECK] StatsCollector: open=%d, flush=%d, close=%d exact=%d\n",
                int(check1), int(check2), int(check3), int(ok));
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = test_stats_collector();
    std::printf("block_stats_log_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}