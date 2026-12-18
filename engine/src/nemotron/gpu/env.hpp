// gpu: lazy STRATA_NEMOTRON_* environment helpers (one getenv, cached in a static)
#pragma once

#include <algorithm>
#include <cstdlib>

namespace strata::nemotron {
namespace {

// the phase profile is the only reader of the staging timers, and PROF_NOSYNC asks for the unmeasured path
static bool stage_prof_on() {
    static const bool v = std::getenv("STRATA_NEMOTRON_PROF_MOE") != nullptr &&
                          std::getenv("STRATA_NEMOTRON_PROF_NOSYNC") == nullptr;
    return v;
}

// STRATA_NEMOTRON_NOSYNC_ROUTING=0 restores the blocking routing read-back and the shared chain after the groups
static bool route_async_on() {
    static const bool v = [] {
        const char* s = std::getenv("STRATA_NEMOTRON_NOSYNC_ROUTING");
        return !(s && std::atoi(s) == 0);
    }();
    return v;
}

// experts whose pinned staging runs ahead of the compute; STRATA_NEMOTRON_PREFETCH=0 restores the serial path
static int prefetch_depth() {
    static const int v = [] {
        const char* s = std::getenv("STRATA_NEMOTRON_PREFETCH");
        return s ? std::max(0, std::atoi(s)) : 8;
    }();
    return v;
}

// chunks a band holds in VRAM while the layers sweep it; STRATA_NEMOTRON_BAND=0 (default) keeps the
// chunk-sequential prefill, where every chunk re-reads the whole expert set over PCIe
static int band_chunks() {
    static const int v = [] {
        const char* s = std::getenv("STRATA_NEMOTRON_BAND");
        return s ? std::max(0, std::atoi(s)) : 0;
    }();
    return v;
}

}  // namespace
}  // namespace strata::nemotron
