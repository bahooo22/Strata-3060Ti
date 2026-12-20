// S2 step 1 (owner plan 2026-12-20): the live-cache Policy's unit test - the port of alesha's
// nc_unit_test.cpp test_live_cache (the Policy/Round/warm checks, byte-identical; the NcEngineOpts freeze
// and reclaim checks stay with the nemochonk engine's own suite).  It checks engine/include/strata/core/
// live_cache.hpp: the observe/rank/choose/victim bookkeeping, the D2D warm promotion, the delayed
// nonblocking submit/poll and the heat decay, on the CUDA runtime alone (no engine library).
//
//     cmake --build <build-dir> --target live_cache_test && live_cache_test

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#include "strata/core/live_cache.hpp"

namespace live = strata::core::live;

static bool test_live_cache() {
    bool ok = true;
    live::Round round;
    for (int limit : {0,1,4,28}) for (int step=0;step<40;step++) {
        round.begin(limit);
        int issued=0;
        for (int i=0;i<32;i++) if(round.eligible()){ --round.left; ++issued; }
        ok &= issued==limit;
    }
    live::Policy p;
    std::vector<int> slots{0,1,-1},map(512,-1);
    map[0]=0; map[1]=1; p.spare=2;
    const int chunk[]={0,0,0,2,2,3};
    p.observe(chunk,6,6,true);
    p.observe(chunk,6,6,true);
    std::vector<int> cold{3,2}, victims=slots;
    p.rank(cold,victims);
    ok &= p.prompt[2]==4 && cold[0]==2 && victims.size()==2 && victims[0]==1;

    // Use full expert payloads, distinct byte patterns and a real delayed
    // nonblocking stream. Polling a busy event must leave both maps intact.
    constexpr size_t bytes=3342336;
    uint8_t *pool=nullptr,*slab=nullptr,*host=nullptr;
    cudaStream_t stream=nullptr,copy=nullptr;
    cudaEvent_t ready=nullptr;
    live::check(cudaMalloc(&pool,3*bytes));
    live::check(cudaMalloc(&slab,bytes));
    live::check(cudaMallocHost(&host,bytes));
    live::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    live::check(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking));
    live::check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    live::check(cudaMemsetAsync(slab,0x32,bytes,stream));
    live::warm(pool+bytes,slab,bytes,stream,1,2,map,slots);
    live::check(cudaMemsetAsync(slab,0x91,bytes,stream));
    live::check(cudaMemcpyAsync(host,pool+bytes,bytes,cudaMemcpyDeviceToHost,stream));
    live::check(cudaStreamSynchronize(stream));
    ok &= map[1]<0 && map[2]==1 && slots[1]==2 &&
          std::all_of(host,host+bytes,[](uint8_t x){return x==0x32;});
    const int ids[]={2,3};
    p.observe(ids,2,1,false);
    ok &= p.choose(ids+1,1)<0 && p.choose(nullptr,0)<0;
    p.observe(ids,2,1,false);
    ok &= p.choose(ids+1,1)==3 && p.victim(slots,3)==0;
    std::memset(host,0x67,bytes);
    std::atomic<bool> go{false};
    live::check(cudaLaunchHostFunc(copy,[](void* ptr) {
        auto* flag=static_cast<std::atomic<bool>*>(ptr);
        auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
        while(!flag->load() && std::chrono::steady_clock::now()<deadline)
            std::this_thread::yield();
    },&go));
    p.submit(3,pool+2*bytes,host,bytes,copy,ready);
    bool early=p.poll(ready,map,slots);
    go.store(true);
    ok &= !early && p.pending==3 && map[3]<0 && map[0]==0 && slots[2]<0;
    live::check(cudaEventSynchronize(ready));
    ok &= p.poll(ready,map,slots) && map[0]<0 && map[3]==2 && slots[2]==3 && p.spare==0;
    live::check(cudaMemcpy(host,pool+2*bytes,bytes,cudaMemcpyDeviceToHost));
    ok &= std::all_of(host,host+bytes,[](uint8_t x){return x==0x67;});
    p.rows=127;
    p.observe(ids,1,1,false);
    ok &= p.heat[3]==1 && p.heat[2]==2;
    cudaStreamDestroy(copy); cudaStreamDestroy(stream); cudaEventDestroy(ready);
    cudaFree(pool); cudaFree(slab); cudaFreeHost(host);
    std::printf("[PASS/CHECK] Live freeze, budget, eviction, D2D slab, delayed H2D, decay exact=%d\n",int(ok));
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = test_live_cache();
    std::printf("live_cache_test: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}