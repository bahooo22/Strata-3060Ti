// ncx: ncx_main_engine_decl.cuh - part 02 of the ncx_main split. struct Engine members: pp/borrow arena, staging, tier pointers
    size_t pp_borrow_start = 0;      // byte offset of borrowed tail in tier.d_pool
    size_t pp_arena_lo = 0, pp_arena_hi = 0;
    int pp_stg_used_hi = 0;          // max staging slot index written in [pp_old_nslots, tier.nslots)
    inline void pp_note_stg_slot(int slot) {
        if (pp_on && slot + 1 > pp_stg_used_hi) pp_stg_used_hi = slot + 1;
    }
    ncx::ExpDesc* d_pp_res_tab = nullptr;
    ncx::ExpDesc* d_pp_stg_tabs = nullptr;
    uint8_t* d_pp_r4_stg = nullptr;         // P19: reusable R4 staging buffer inside borrowed arena (unpack once per super-batch round)
    ncx::ExpDesc* d_pp_r4_tabs = nullptr;   // P19: prebuilt R4 ExpDesc tables for staged groups [n_stg * NEXP]
    size_t pp_r4_cap_slots = 0;
    // Single-layer VRAM mirror for --kv-resident streamed-KV prefill (borrowed inside pp_begin arena, 0 permanent VRAM).
    // Eliminates ~80 GB/layer of uncached zero-copy PCIe reads during long-context prefill when kv_stream_on is active.
#include "ncx_main_engine_decl_superchunk.cuh"
#include "ncx_main_engine_decl_part02.cuh"
#include "ncx_main_engine_decl_r4_env.cuh"
#include "ncx_main_engine_decl_hipf16plan.cuh"
