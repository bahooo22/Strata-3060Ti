// S3 step 1 (owner plan 2026-12-20, bold-meadow-rudd.md): the generalized live-cache Policy's unit test.
//
// Tests engine/include/strata/core/live_policy.hpp: the vector-sized GlobalPolicy (observe/victim/choose)
// over a dynamic key space, mirroring the flat Policy's byte-identical behavior but with std::vector instead
// of std::array<512>. This exercises the S3 canonical generalized Policy that the lifted Policy cannot
// represent (nemotron's global (layer,expert) space = 6656 keys > kLiveMaxExperts=512).
//
//     cmake --build <build-dir> --target live_policy_test && live_policy_test

#include <algorithm>
#include <cstdio>
#include <vector>

#include "strata/core/live_policy.hpp"

namespace live = strata::core::live;

static bool test_live_policy() {
    bool ok = true;
    bool check1 = true, check2 = true, check3 = true, check4 = true;
    bool check5 = true, check6 = true, check7 = true, check8 = true;

    // Test 1: init allocates zeroed vectors of the right size.
    live::GlobalPolicy gp;
    gp.init(6656);  // nemotron 30B-A3B: 52 trunk layers * 128 experts
    check1 &= gp.prompt.size() == 6656 && gp.heat.size() == 6656 && gp.last.size() == 6656;
    check1 &= gp.rows == 0;
    check1 &= std::all_of(gp.prompt.begin(), gp.prompt.end(), [](unsigned x){ return x == 0; });
    check1 &= std::all_of(gp.heat.begin(), gp.heat.end(), [](unsigned x){ return x == 0; });
    check1 &= std::all_of(gp.last.begin(), gp.last.end(), [](uint64_t x){ return x == 0; });

    // Test 2: prefill observe counts prompt hits per global key.
    const int base0 = 0 * 128;  // layer 0: keys 0..127
    const int base1 = 1 * 128;  // layer 1: keys 128..255
    const int ids[] = {5, 17, 33};
    gp.observe(base0, ids, 3, 3, true);
    check2 &= gp.prompt[base0 + 5] == 1 && gp.prompt[base0 + 17] == 1 && gp.prompt[base0 + 33] == 1;
    check2 &= gp.prompt[base1 + 5] == 0;  // different layer, same expert-id, different slot

    // Test 3: decode observe increments heat and last, decays every 128 rows.
    // First decode: rows=0, tokens=1. 0/128=0, 1/128=0, no decay.
    gp.observe(base1, ids, 3, 1, false);
    check3 &= gp.rows == 1;
    check3 &= gp.heat[base1 + 5] == 1 && gp.last[base1 + 5] == 1;
    check3 &= gp.heat[base0 + 5] == 0;  // prefill layer 0, decode layer 1

    // Second decode: rows=1, tokens=1. 1/128=0, 2/128=0, no decay.
    gp.observe(base1, ids, 1, 1, false);
    check3 &= gp.rows == 2;
    check3 &= gp.heat[base1 + 5] == 2 && gp.last[base1 + 5] == 2;

    // Cross the 128-row decay boundary.
    // rows=2, tokens=1: 2/128=0, 3/128=0, no decay yet.
    // Set rows=127: 127/128=0, (127+1)/128=1, decay fires.
    gp.rows = 127;
    gp.observe(base0, ids, 1, 1, false);  // rows=128, triggers decay
    check3 &= gp.rows == 128;
    // After decay: heat[base1+5] was 2, now 1 (2>>1=1). heat[base0+5] was 0, incremented to 1.
    check3 &= gp.heat[base1 + 5] == 1;
    check3 &= gp.heat[base0 + 5] == 1;
    check3 &= gp.last[base0 + 5] == 128;

    // Test 4: victim ranks over slot_key, returns coldest if cand is hotter.
    // Slots: [128, 255, -1, 5] (n_loaded=4, slot 2 empty)
    std::vector<int> slot_key = {base1 + 5, base1 + 127, -1, base0 + 5};
    int64_t n_loaded = 4;
    // Make key base0+5 hot (heat=10), base1+5 cold (heat=1 after decay+increment)
    gp.heat[base0 + 5] = 10;
    gp.heat[base1 + 5] = 1;
    int victim = gp.victim(slot_key, n_loaded, base0 + 5);
    // base1+127 has heat=0, so it's the coldest; cand heat=10 > 0, evict base1+127
    check4 &= victim == base1 + 127;

    // Test 5: victim returns -1 when cand is not hotter than the coldest.
    gp.heat[base0 + 5] = 0;  // cand now cold
    victim = gp.victim(slot_key, n_loaded, base0 + 5);
    check5 &= victim == -1;  // no eviction needed

    // Test 6: choose picks the hottest missed expert if heat >= 2.
    const int misses[] = {base0 + 10, base0 + 20, base0 + 30};
    gp.heat[base0 + 10] = 1;
    gp.heat[base0 + 20] = 5;
    gp.heat[base0 + 30] = 3;
    int chosen = gp.choose(misses, 3);
    check6 &= chosen == base0 + 20;  // heat=5 is the hottest

    // Test 7: choose returns -1 when no miss reached heat >= 2.
    gp.heat[base0 + 10] = 1;
    gp.heat[base0 + 20] = 1;
    gp.heat[base0 + 30] = 1;
    chosen = gp.choose(misses, 3);
    check7 &= chosen == -1;

    // Test 8: choose returns -1 when count=0.
    chosen = gp.choose(nullptr, 0);
    check8 &= chosen == -1;

    ok = check1 && check2 && check3 && check4 && check5 && check6 && check7 && check8;
    std::printf("[PASS/CHECK] Live policy: init=%d, observe=%d, decay=%d, victim=%d, victim_cold=%d, choose=%d, choose_cold=%d, choose_empty=%d exact=%d\n",
                int(check1), int(check2), int(check3), int(check4), int(check5), int(check6), int(check7), int(check8), int(ok));
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = test_live_policy();
    std::printf("live_policy_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}