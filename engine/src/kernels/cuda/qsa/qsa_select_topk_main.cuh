// qsa: qsa_block_topk - the main top-k dispatch (the brace toggle between the CUDA and HIP min-block rules)

#pragma once


void qsa_block_topk(const ::strata::operations::SelectorOp& dispatch_policy, const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    // keys in registers when every query's blocks fit (contexts up to ~135K cells), else (CUDA) the same threads
    // reading them from memory; the same ids. STRATA_TOPK_OLD=1: the original kernel
    const bool old=dispatch_policy.old;
    if (nq <= 0) return;
#if !defined(__HIPCC__)
    // sm_90+: a cluster of CL_N CTAs per query for the calls of a few queries (decode windows); the same ids.
    // STRATA_QSA_CLUSTER=0: the one-CTA kernels below
    const bool cluster=dispatch_policy.cluster;
    // On short decode windows one CTA can keep the entire key range in registers.
    // Size this from capacity, including the partial block, never from a guessed token count.
    if (dispatch_policy.reg7(old,active_blocks,nq,s.idx_block,R,cap,
                             qsa_selection_width(kTopkMaxCells,s),max_blocks,TK_T)) {
        block_topk_reg_kernel<7><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (short): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    if (cluster && !old && nq <= CL_MAXQ && qsa_block_topk_cluster(scores, steps, nq, max_blocks, cap, s, ids, stream))
        return;
#endif
#if !defined(__HIPCC__)
    // Turing decode (a window's few queries, no block count): the split kernels above; the same ids
    if (!old && active_blocks <= 0 && max_blocks >= 16384 && topk_split_device(dispatch_policy) &&
        qsa_try_split_topk(scores, steps, nq, max_blocks, cap, s, ids, stream))
        return;
#endif
    // the blocks a query can have: the call's active count when the caller knows it (the prompt path), else the capacity.
    // Decode (no count) keeps the capacity rule and the original register width: nothing changes there.
#if defined(__HIPCC__)
    const bool counted = active_blocks > 0;
#else
    // Turing: --max-context 262144 makes the stride 65538, even while a 131K prompt's active blocks fit in
    // TK_T * TK_PER registers. Use the prefill bound on sm_75, keeping max_blocks as the score-row stride.
    // Other CUDA devices keep 0.1.32's capacity rule: #337 was measured on RDNA4, and RTX 5070 64K prompts were
    // 1-3% slower. Decode/captured graphs omit the bound and never query the device here.
    const bool capacity_guard=dispatch_policy.capacity_guard;
    // STRATA_TOPK_ACTIVE_ANY=1 (tests): the Turing dispatch on any CUDA card, so qsa_topk_active_parity checks it
    // on whatever card runs the tests (the kernels are the same on every architecture)
    const bool any_card=dispatch_policy.any_card;
    const bool counted = !capacity_guard && active_blocks > 0 && active_blocks <= max_blocks &&
                         (any_card || topk_active_turing_device(dispatch_policy));
#endif
    const int64_t reach = counted && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t fit = (int64_t) TK_T * (counted ? TK_PER_MAX : TK_PER);
#if defined(__HIPCC__)
    // gfx1201: below ~28K cells (7,168 blocks) the 1,024-thread kernel's fixed cost loses to the ref.  STRATA_TOPK_REG_MIN_BLOCKS
    // moves the line (0: the register kernel always); gfx1151's table sets 4096, the crossover with the cooperative scan.
    // STRATA_HALO_Q4 (exact and fast): use 4096 on the Strix Halo when STRATA_TOPK_REG_MIN_BLOCKS is unset (identical IDs).
    const int64_t kRegMinEnv=dispatch_policy.min_blocks;
    const int64_t kRegMinBlocks = kRegMinEnv >= 0 ? kRegMinEnv : ((qsa_halo_mode() != 0 || strata::core::r9700_pf_active()) ? (int64_t) 4096 : (int64_t) 7168);
    const bool too_small = counted && reach < kRegMinBlocks;
    // campaign3: `reach > fit` no longer forces the ref radix - the wide kernel below takes it (same ids).
    if (old || too_small) {
#else
    constexpr int64_t kWideMinBlocks = 4608;   // RTX 3060: a prompt batch below ~18K cells is faster on the ref
    const bool too_small = reach > fit && active_blocks > 0 && active_blocks < kWideMinBlocks;
    if (old || too_small) {
#endif
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    // Turing prefill (the `counted` bound) above ~90K cells (22,528 blocks): the wide kernel, which reads the keys
    // coalesced, instead of the register kernel's uncoalesced per-thread runs (PR #743: 131K, 1.03 -> 0.75 ms); the
    // same ids.  STRATA_TOPK_STREAM=0 restores the register kernel there.
    // campaign3: on HIP too (was CUDA-only; gfx11 has no sm_90 cluster path and fell to the ref radix past the
    // register kernel's reach - the deep-decode top-k cost).  Same ids as the ref kernel.
    const bool turing_wide=dispatch_policy.stream;
#if !defined(__HIPCC__)
    const int topk_w2_min=dispatch_policy.wide_threshold;
    const int topk_512_env=dispatch_policy.block512;
    // #8211's top-k kernels (claimed the same ids): the user's switches win; unset, a card of the #8211 table (strata/core/nv8211.hpp)
    // takes the wide v2 kernel from an active reach of 4096 blocks (16K+ cells, 2-pass coalesced float4 12-bit radix + SMEM resolve)
    // and the 512-thread register kernel up to 4096 blocks.
    const bool nv8211 = (topk_w2_min == 0 || topk_512_env < 0) && strata::nv8211_current();
    const int topk_w2_from = topk_w2_min != 0 ? topk_w2_min : (nv8211 ? 4096 : -1);
    const bool topk_512 = topk_512_env >= 0 ? (topk_512_env != 0) : nv8211;
    const bool has_active = !capacity_guard && active_blocks > 0 && active_blocks <= max_blocks;
    const int64_t act_reach = has_active ? active_blocks : reach;
    if (has_active && topk_w2_from >= 0 && act_reach >= topk_w2_from) {
        if (tp_tie_fast_on()) {
            block_topk_wide_v2_kernel<true><<<(unsigned) nq, W2_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        } else {
            block_topk_wide_v2_kernel<false><<<(unsigned) nq, W2_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (w2): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    if (has_active && topk_512 && act_reach <= 512 * 8) {
        block_topk_reg512_kernel<8, 2><<<(unsigned) nq, 512, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (512): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#else
    if (strata::core::r9700_pf_active() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_TOPK_V2", true) && reach >= 4096) {
        if (tp_tie_fast_on()) {
            block_topk_wide_v2_kernel<true><<<(unsigned) nq, W2_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        } else {
            block_topk_wide_v2_kernel<false><<<(unsigned) nq, W2_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (w2 hip): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
    if (reach > fit || (turing_wide && counted && reach > 22528)) {   // past the register kernel's reach, or Turing's band
#if !defined(__HIPCC__)
        const bool lsa_sample = dispatch_policy.lsa && nq <= TS_MAXQ && act_reach >= 32768 && topk_sample_on(dispatch_policy);
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
        // (block_topk_sample_kernel flags the queries it could not take in g_tk_fail, one table per device: of two prompt
        // units on one card, STRATA_PP_TWIN, only the first uses it; the second's queries go to the wide kernel, the same ids)
        const bool own_flags = strata::core::scratch_lane() == 0;
        if (own_flags && ((counted && nq <= TS_MAXQ && reach > 28672 && topk_sample_on(dispatch_policy)) || lsa_sample)) {   // one read of the scores
#else
        if (((counted && nq <= TS_MAXQ && reach > 28672 && topk_sample_on(dispatch_policy)) || lsa_sample)) {   // one read of the scores
#endif
            block_topk_sample_kernel<<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
            block_topk_wide_kernel<true><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        } else
#if !defined(STRATA_USE_HIP)
        if (!capacity_guard && active_blocks <= 0 && nq <= 6 && max_blocks == 65538 && ad102_qsa_enabled()) {
            block_topk_wide_kernel<false, true><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        } else
#endif
#endif
        block_topk_wide_kernel<false><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    } else
    if (reach <= (int64_t) TK_T * TK_PER)
        block_topk_reg_kernel<TK_PER><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    else
        block_topk_reg_kernel<TK_PER_MAX><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

