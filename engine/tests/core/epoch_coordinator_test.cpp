// W1 LCM (owner plan 2026-12-20, serene-delta-moorhen.md): unit test of the common
// epoch coordinator.  It checks engine/include/strata/core/epoch_coordinator.hpp:
// publish/generation, arrivals across threads, back-to-back generations, the empty
// batch and the wait_done timeout (host-only, no engine library).
//
//     cmake --build <build-dir> --target epoch_coordinator_test && epoch_coordinator_test

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

#include "strata/core/epoch_coordinator.hpp"

static bool test_epoch_coordinator() {
    bool ok = true;
    strata::sync::EpochCoordinator ec;

    // (a) basic generation: four arrivals finish it.
    const int64_t g1 = ec.publish(4);
    std::vector<std::thread> th;
    for (int i = 0; i < 4; ++i)
        th.emplace_back([&ec] { ec.arrive_and_check(); });
    for (auto& t : th) t.join();
    th.clear();
    ok &= g1 == 1 && ec.generation() == 1 && ec.done() == 4 && ec.wait_done(100, 1000000);

    // (b) back-to-back generations keep their own counters.
    const int64_t g2 = ec.publish(3);
    for (int i = 0; i < 3; ++i)
        th.emplace_back([&ec] { ec.arrive_and_check(); });
    for (auto& t : th) t.join();
    th.clear();
    ok &= g2 == 2 && ec.generation() == 2 && ec.done() == 3 && ec.wait_done(100, 1000000);

    // (c) empty batch: done() >= total() holds immediately.
    ec.publish(0);
    ok &= ec.done() == 0 && ec.wait_done(100, 1000000);

    // (d) wait_done timeout: one of two arrivals, the wait gives up and reports false.
    //     Both arrivals are from this thread so the race cannot flip the verdict.
    ec.publish(2);
    ec.arrive_and_check();
    const bool timed_out = !ec.wait_done(100, 50000);
    ec.arrive_and_check();
    ok &= timed_out && ec.done() == 2 && ec.wait_done(100, 1000000);

    std::printf("[PASS/CHECK] epoch coordinator: gen, arrivals, back-to-back, empty, timeout ok=%d\n", int(ok));
    return ok;
}

int main() {
    const bool ok = test_epoch_coordinator();
    std::printf("epoch_coordinator_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}