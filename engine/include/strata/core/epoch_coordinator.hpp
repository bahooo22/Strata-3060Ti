// strata: epoch_coordinator.hpp
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>

namespace strata::sync {

// Generalises the epoch+spin+done pattern of ncx/ncx_cpu_expert.cpp (wake_gen /
// sleepers / done): the dispatcher publishes a batch generation, workers run to
// the end of that generation, done counts arrivals, wait_done spins with yield.
// Contract: publish() happens after every worker of the previous generation has
// finished arriving (the same contract the ncx pattern relies on via CLOSED).
// Host-only primitive, no allocations, no CUDA types; consumers arrive in W3/S2-V2.
class EpochCoordinator {
public:
    // Opens a new generation with `items` expected arrivals; returns the generation id.
    int64_t publish(int64_t items) {
        total_.store(items, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        return gen_.fetch_add(1, std::memory_order_acq_rel) + 1;
    }

    int64_t generation() const { return gen_.load(std::memory_order_acquire); }
    int64_t done() const { return done_.load(std::memory_order_acquire); }

    // One worker arrival; true when this was the last arrival of the generation.
    bool arrive_and_check() {
        const int64_t d = done_.fetch_add(1, std::memory_order_acq_rel) + 1;
        return d >= total_.load(std::memory_order_relaxed);
    }

    // Spins until done() >= total(); `spin_us` between yields, `timeout_us` = 0 waits forever.
    // Returns whether the batch completed (false only on timeout).
    bool wait_done(uint64_t spin_us = 200, uint64_t timeout_us = 0) {
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
            if (done_.load(std::memory_order_acquire) >= total_.load(std::memory_order_relaxed))
                return true;
            if (timeout_us) {
                const auto el = std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - t0).count();
                if ((uint64_t)el >= timeout_us) return false;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(spin_us > 0 ? spin_us : 1));
        }
    }

private:
    alignas(64) std::atomic<int64_t> gen_{0};
    alignas(64) std::atomic<int64_t> total_{0};
    alignas(64) std::atomic<int64_t> done_{0};
};

} // namespace strata::sync