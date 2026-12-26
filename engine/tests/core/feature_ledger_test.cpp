// W25 (owner plan 2026-12-25, serene-delta-moorhen.md): unit test for the startup feature ledger.
// The engines reach this through strata_core; the test reads the table through feature_line_at so it does
// not have to capture a stream, and checks the one call that does touch stderr for its idempotence.
//
//     cmake --build <build-dir> --target feature_ledger_test && feature_ledger_test

#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "strata/core/feature_ledger.hpp"

using strata::core::feature;
using strata::core::FeatureStatus;

static bool line(unsigned i, const char* expected) {
    char buf[256];
    if (!strata::core::feature_line_at(i, buf, sizeof buf)) return false;
    return std::strcmp(buf, expected) == 0;
}

static bool test_registration_and_order() {
    bool ok = true;
    feature("kv.fp8", FeatureStatus::On, "route armed (--kv fp8)");
    feature("decode.fdec", FeatureStatus::Degraded, "KV type has no FDEC route: split-K");
    feature("graphs.capture", false, "--no-capture given");
    ok &= strata::core::feature_count() == 3;
    // registration order, so the table reads top-down like the wave map it is checked against
    ok &= line(0, "[feature] kv.fp8: on - route armed (--kv fp8)\n");
    ok &= line(1, "[feature] decode.fdec: degraded - KV type has no FDEC route: split-K\n");
    ok &= line(2, "[feature] graphs.capture: off - --no-capture given\n");
    char probe[16];
    ok &= !strata::core::feature_line_at(3, probe, sizeof probe);  // out of range
    return ok;
}

static bool test_replace_by_name() {
    bool ok = true;
    // a feature refines its own state after allocation; two lines for one feature would make the reader guess
    feature("kv.fp8", FeatureStatus::Off, "model has no fp8 KV cells");
    ok &= strata::core::feature_count() == 3;
    ok &= line(0, "[feature] kv.fp8: off - model has no fp8 KV cells\n");
    ok &= line(1, "[feature] decode.fdec: degraded - KV type has no FDEC route: split-K\n");
    return ok;
}

static bool test_detail_and_name_guard() {
    bool ok = true;
    feature("empty.detail", FeatureStatus::Degraded, nullptr);
    ok &= line(3, "[feature] empty.detail: degraded - no detail recorded\n");
    feature("empty.detail", FeatureStatus::On, "");
    ok &= line(3, "[feature] empty.detail: on - no detail recorded\n");
    const unsigned before = strata::core::feature_count();
    feature(nullptr, FeatureStatus::On, "unnamed");
    feature("", FeatureStatus::On, "unnamed");
    ok &= strata::core::feature_count() == before;  // an unnamed record could never be matched to the map
    return ok;
}

static bool test_small_buffer() {
    bool ok = true;
    char tiny[8] = "xxxxxxx";
    ok &= !strata::core::feature_line_at(0, tiny, sizeof tiny);
    ok &= tiny[7] == '\0';  // a rejected line must still leave the buffer terminated, never a partial record
    char one[1] = {7};
    ok &= !strata::core::feature_line_at(0, one, 0);
    return ok;
}

// Batch sessions and a serve loop can register while another thread is still initializing, so the vector is
// reached from several threads at once.  Distinct names make the expected cardinality exact: a lost update
// shows up as count < 260, a torn record as a line whose name is not the one the thread wrote.
static bool test_concurrent_registration() {
    const unsigned before = strata::core::feature_count();
    const int kThreads = 8;
    const int kPerThread = 32;
    std::vector<std::thread> pool;
    for (int t = 0; t < kThreads; ++t) {
        pool.emplace_back([t, kPerThread]() {
            for (int i = 0; i < kPerThread; ++i) {
                char name[32];
                std::snprintf(name, sizeof name, "race.t%d.i%d", t, i);
                feature(name, FeatureStatus::On, "registered from a worker thread");
            }
        });
    }
    for (std::thread& th : pool) th.join();
    bool ok = strata::core::feature_count() == before + kThreads * kPerThread;
    for (int t = 0; t < kThreads && ok; ++t) {
        for (int i = 0; i < kPerThread && ok; ++i) {
            char want[64];
            std::snprintf(want, sizeof want, "[feature] race.t%d.i%d: on - registered from a worker thread\n", t, i);
            bool found = false;
            for (unsigned p = before; p < before + kThreads * kPerThread; ++p) {
                char buf[256];
                if (!strata::core::feature_line_at(p, buf, sizeof buf)) continue;
                if (std::strcmp(buf, want) == 0) {
                    found = true;
                    break;
                }
            }
            ok &= found;
        }
    }
    std::printf("[PASS/CHECK] race: added=%u expected=%d\n", strata::core::feature_count() - before,
                kThreads * kPerThread);
    return ok;
}

static bool test_banner_prints_once() {
    const unsigned n = strata::core::feature_count();
    const unsigned first = strata::core::print_feature_banner();
    const unsigned second = strata::core::print_feature_banner();
    std::printf("[PASS/CHECK] banner: records=%u printed=%d again=%d\n", n, int(first == n), int(second == 0));
    return first == n && second == 0 && strata::core::feature_count() == n;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = true;
    ok &= test_registration_and_order();
    ok &= test_replace_by_name();
    ok &= test_detail_and_name_guard();
    ok &= test_small_buffer();
    ok &= test_concurrent_registration();
    ok &= test_banner_prints_once();
    std::printf("feature_ledger_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
