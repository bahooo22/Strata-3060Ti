// engine: live_cache.hpp
#pragma once

// W1 LCM shim (owner plan 2026-12-20): the live policy lives in strata/core now;
// this copy is only the nemochonk namespace alias, so includers stay untouched.
// Behaviour is bit-identical: the policy body was lifted to core in S2 step 1 (A.1).
#include "strata/core/live_cache.hpp"

namespace strata::nemochonk {
namespace live = strata::core::live;
} // namespace strata::nemochonk