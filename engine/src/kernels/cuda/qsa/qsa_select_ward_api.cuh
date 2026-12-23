// qsa: the public Ward select API functions

#pragma once

#if !defined(__HIPCC__)
}

template <int NQ>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_rows_paged_kernel(
    const float* __restrict__ pooled, const float* __restrict__ dead, const int32_t* __restrict__ page_table,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int nq, int64_t max_blocks,
    float* __restrict__ out) {
    block_scores_rows_paged_body<NQ>(pooled, dead, page_table, q_idx, steps, nq, max_blocks, out);
}

template <int MAX_NQ>
__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_slot_groups_rows_paged_kernel(
    QsaScoreGroups groups, QsaScorePageTables pts, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int64_t max_blocks, float* __restrict__ out) {
    const unsigned g = blockIdx.y;
    const int first = groups.first[g];
    block_scores_rows_paged_body<MAX_NQ>(groups.pooled[g], groups.dead[g], pts.pt[g],
                                         q_idx + (size_t) first * IDX_HEADS * IDX_DIM,
                                         steps + (size_t) first * kStepCount, groups.ntok[g], max_blocks,
                                         out + (size_t) first * max_blocks);
}

__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_slot_groups_multi_paged_kernel(
    QsaScoreGroups groups, QsaScorePageTables pts, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    const unsigned g = blockIdx.y;
    const int first = groups.first[g];
    block_scores_multi_paged_body(groups.pooled[g], groups.dead[g], pts.pt[g],
                                  q_idx + (size_t) first * IDX_HEADS * IDX_DIM,
                                  steps + (size_t) first * kStepCount, groups.ntok[g], max_blocks,
                                  out + (size_t) first * max_blocks, early_exit, QsaScoreRows{}, ScoreRowPts{});
}

__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_slots_paged_kernel(
    ScoreSlotKeysPaged keys, const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
    int64_t max_blocks, float* __restrict__ out, bool early_exit) {
    const unsigned z = blockIdx.y;
    const float* pooled = keys.pooled[0];
    const float* dead = keys.dead[0];
    const int32_t* pt = keys.pt[0];
#pragma unroll
    for (unsigned i = 1; i < MQ; ++i)
        if (z == i) { pooled = keys.pooled[i]; dead = keys.dead[i]; pt = keys.pt[i]; }
    block_scores_multi_paged_body(pooled, dead, pt,
                                  q_idx + (size_t) z * IDX_HEADS * IDX_DIM,
                                  steps + (size_t) z * kStepCount, 1, max_blocks,
                                  out + (size_t) z * max_blocks, early_exit, QsaScoreRows{}, ScoreRowPts{});
}

}  // namespace

void qsa_idx_gather_paged(float* dst_linear, const float* pooled_arena, const int32_t* page_table,
                          int64_t n_completed, const float* dead, void* stream) {
    if (dst_linear == nullptr || pooled_arena == nullptr || page_table == nullptr || n_completed < 0) return;
    const int64_t total_rows = dead != nullptr ? (n_completed + 1) : n_completed;
    if (total_rows <= 0) return;
    strata::dispatch::note("qsa_idx_gather_paged");
    const unsigned gx = (unsigned) std::min<int64_t>(256, std::max<int64_t>(1, (total_rows + 7) / 8));
    idx_gather_paged_kernel<<<gx, 256, 0, (cudaStream_t) stream>>>(dst_linear, pooled_arena, page_table,
                                                                   n_completed, dead);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_idx_gather_paged: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

void qsa_block_scores_paged(const ::strata::operations::SelectorOp& dispatch_policy, const float* pooled, const float* dead, const int32_t* page_table,
                            const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                            const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    if (page_table == nullptr) {
        qsa_block_scores(dispatch_policy, pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks);
        return;
    }
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535) {
        std::fprintf(stderr, "qsa_block_scores_paged: unsupported indexer geometry\n");
        std::exit(1);
    }
    strata::dispatch::note("qsa_select_shared_idx_pool");
    const bool rows_env=dispatch_policy.rows;
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const unsigned bx = (unsigned) std::min<int64_t>(256, std::max<int64_t>(1, (reach + SCORE_WARPS - 1) / SCORE_WARPS));
    if (rows_env && nq <= 4 && active_blocks <= 0) {
        const int n = (int) nq;
        if (n == 1) block_scores_rows_paged_kernel<1><<<bx, SCORE_WARPS * 32, 0, st>>>(pooled, dead, page_table, q_idx, steps, n, max_blocks, scores);
        else if (n == 2) block_scores_rows_paged_kernel<2><<<bx, SCORE_WARPS * 32, 0, st>>>(pooled, dead, page_table, q_idx, steps, n, max_blocks, scores);
        else if (n == 3) block_scores_rows_paged_kernel<3><<<bx, SCORE_WARPS * 32, 0, st>>>(pooled, dead, page_table, q_idx, steps, n, max_blocks, scores);
        else block_scores_rows_paged_kernel<4><<<bx, SCORE_WARPS * 32, 0, st>>>(pooled, dead, page_table, q_idx, steps, n, max_blocks, scores);
    } else {
        const bool ee = dispatch_policy.early_exit;
        for (int64_t q0 = 0; q0 < nq; q0 += MQ) {
            const int chunk = (int) std::min<int64_t>(MQ, nq - q0);
            block_scores_multi_paged_kernel<<<bx, SCORE_WARPS * 32, 0, st>>>(
                pooled, dead, page_table, q_idx + (size_t) q0 * IDX_HEADS * IDX_DIM,
                steps + (size_t) q0 * kStepCount, chunk, max_blocks, scores + (size_t) q0 * max_blocks, ee);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_paged: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

bool qsa_block_scores_slot_groups_paged(const ::strata::operations::SelectorOp& dispatch_policy, const QsaScoreGroups& groups, const QsaScorePageTables& pts,
                                        const float* q_idx, const int32_t* steps, int64_t max_blocks,
                                        const QsaShapes& s, float* scores, void* stream) {
    if (groups.ng <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) {
        std::fprintf(stderr, "qsa_block_scores_slot_groups_paged: unsupported indexer geometry\n");
        std::exit(1);
    }
    if (groups.ng > kScoreMaxGroups || !dispatch_policy.multi) return false;
    int max_ntok = 0;
    for (int g = 0; g < groups.ng; ++g) {
        if (groups.ntok[g] < 1 || groups.ntok[g] > MQ || !groups.pooled[g] || !groups.dead[g]) return false;
        if (groups.ntok[g] > max_ntok) max_ntok = groups.ntok[g];
    }
    strata::dispatch::note("qsa_select_shared_idx_pool");
    const bool rows_env=dispatch_policy.rows;
    const unsigned bx = (unsigned) std::min<int64_t>(256, std::max<int64_t>(1, (max_blocks + SCORE_WARPS - 1) / SCORE_WARPS));
    const dim3 grid(bx, (unsigned) groups.ng);
    const cudaStream_t st = (cudaStream_t) stream;
    if (rows_env && max_ntok <= 4) {
        if (max_ntok == 1)
            block_scores_slot_groups_rows_paged_kernel<1><<<grid, SCORE_WARPS * 32, 0, st>>>(groups, pts, q_idx, steps, max_blocks, scores);
        else if (max_ntok == 2)
            block_scores_slot_groups_rows_paged_kernel<2><<<grid, SCORE_WARPS * 32, 0, st>>>(groups, pts, q_idx, steps, max_blocks, scores);
        else if (max_ntok == 3)
            block_scores_slot_groups_rows_paged_kernel<3><<<grid, SCORE_WARPS * 32, 0, st>>>(groups, pts, q_idx, steps, max_blocks, scores);
        else
            block_scores_slot_groups_rows_paged_kernel<4><<<grid, SCORE_WARPS * 32, 0, st>>>(groups, pts, q_idx, steps, max_blocks, scores);
    } else {
        block_scores_slot_groups_multi_paged_kernel<<<grid, SCORE_WARPS * 32, 0, st>>>(
            groups, pts, q_idx, steps, max_blocks, scores, dispatch_policy.early_exit);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_slot_groups_paged: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_block_scores_slots_paged(const float* const* pooled, const float* const* dead,
                                  const int32_t* const* page_tables, const float* q_idx, const int32_t* steps,
                                  int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) {
        std::fprintf(stderr, "qsa_block_scores_slots_paged: unsupported indexer geometry\n");
        std::exit(1);
    }
    if (nq > MQ || !scores_multi_on()) return false;
    strata::dispatch::note("qsa_select_shared_idx_pool");
    ScoreSlotKeysPaged keys{};
    for (int64_t z = 0; z < nq; ++z) {
        keys.pooled[z] = pooled[z];
        keys.dead[z] = dead[z];
        keys.pt[z] = page_tables != nullptr ? page_tables[z] : nullptr;
    }
    block_scores_slots_paged_kernel<<<dim3(256, (unsigned) nq), SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
        keys, q_idx, steps, max_blocks, scores, scores_early_exit());
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_slots_paged: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

void qsa_block_scores_rows_paged(const QsaScoreRows& rows, const int32_t* const* page_tables,
                                 const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                                 const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > MQ || rows.n != nq) {
        std::fprintf(stderr, "qsa_block_scores_rows_paged: unsupported geometry\n");
        std::exit(1);
    }
    strata::dispatch::note("qsa_select_shared_idx_pool");
    ScoreRowPts rpts{};
    for (int i = 0; i < (int) nq; ++i) rpts.pt[i] = page_tables != nullptr ? page_tables[i] : nullptr;
    static const bool early = [] { const char* v = std::getenv("STRATA_QSA_EARLY_EXIT"); return v == nullptr || std::atoi(v) != 0; }();
    block_scores_multi_paged_kernel<<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
        nullptr, nullptr, nullptr, q_idx, steps, (int) nq, max_blocks, scores, early, rows, rpts);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_rows_paged: %s\n", cudaGetErrorString(e)); std::exit(1); }
}
#else
void qsa_idx_gather_paged(float*, const float*, const int32_t*, int64_t, const float*, void*) {}
void qsa_block_scores_paged(const ::strata::operations::SelectorOp& dispatch_policy, const float* pooled, const float* dead, const int32_t*, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s,
                            float* scores, void* stream, int64_t active_blocks) {
    qsa_block_scores(dispatch_policy, pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks);
}
bool qsa_block_scores_slot_groups_paged(const ::strata::operations::SelectorOp& dispatch_policy, const QsaScoreGroups&, const QsaScorePageTables&, const float*,
                                        const int32_t*, int64_t, const QsaShapes&, float*, void*) { return false; }
bool qsa_block_scores_slots_paged(const float* const*, const float* const*, const int32_t* const*, const float*,
                                  const int32_t*, int64_t, int64_t, const QsaShapes&, float*, void*) { return false; }
void qsa_block_scores_rows_paged(const QsaScoreRows& rows, const int32_t* const*, const float* q_idx,
                                 const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s,
                                 float* scores, void* stream) {
    qsa_block_scores_rows(rows, q_idx, steps, nq, max_blocks, s, scores, stream);
}
#endif  // !__HIPCC__

