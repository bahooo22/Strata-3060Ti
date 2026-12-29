// iq: grouped native expert kernels - gate/up and down, single and multi column

#pragma once

// ---------------------------------------------------------------- grouped native experts
constexpr int GU_ROWS = 8;     // rows per block (one warp each)

// Group g is computed by block row g % gridDim.y: rows y, y + gridDim.y, ... < *n_groups.  The callers size the
// launch for the most groups a call can have (cap: every entry its own expert), but the count is only known on the
// device, and a verify window's PCIe call usually has no group at all: with one block row per possible group every
// unused one was cap x (2 n_ff / 8 + n_embd / 8) blocks that started only to return.  A smaller gridDim.y strides
// instead.  Each group's rows are computed by the same warp code in the same order either way, so the results do
// not depend on gridDim.y (gridDim.y = cap_groups is the one-row-per-group launch).
template<int TG>
__global__ void __launch_bounds__(256) native_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_tok,
                                                        const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                        float* __restrict__ gate, float* __restrict__ up) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * GU_ROWS + warp;             // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        if (blob == nullptr) {
            iq_record_null_expert();
            if (lane == 0) {
                float* dst = is_up ? up : gate;
                for (int e = e0; e < e1; ++e) dst[(size_t) e * L.n_ff + r] = 0.0f;
            }
            continue;
        }
        const uint8_t* wr = blob + off;
        // NVFP4: the expert's global scales from the blob's tail; s_down goes on the down output (native_down_kernel):
        // folded into up it left the hidden near 1e-5, whose q8_1 block scale is an FP16 subnormal
        float scale = 1.0f;
        if constexpr (TG == 40) {
            if (L.tail_off) scale = ld_tail_f32(blob, L.tail_off, is_up ? 1 : 0);
        }
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, lane);
            if (lane == 0) (is_up ? up : gate)[(size_t) e * L.n_ff + r] = s * scale;
        }
    }
}

// native_gu_kernel with the group's entries taken GRP_NC at a time, each weight part decoded once per pass.
// A group has at most one entry per token of the window (kVerifyMaxT = 8; setup writes --spec 4, and a split window
// has halves of <= 4), so 4 takes such windows in one pass; 8 would take ~64-80 registers against ~48 (ptxas -v).
constexpr int GRP_NC = 4;

// SUB64: the 16-lane rows also for 64 calls a row (n_embd 2048, the IQ gate/up types; launch_gu sets it where
// iq_sub64_gu holds, with the 16-row grid of native_expert_grouped's gu_sub16_rows).
template<int TG, bool STAGE_GRID = kStageIqGrid<TG>, bool SUB16 = true, bool SUB64 = false>
__global__ void __launch_bounds__(256) native_gu_multi_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                              const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups,
                                                              const int32_t* __restrict__ ent_tok,
                                                              const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                              float* __restrict__ gate, float* __restrict__ up) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TG, STAGE_GRID>::value);
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, 256);
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    if constexpr (SUB16 && (TG == 144 || TG == 145)) {
        if (nb * Fmt<TG>::ipb == 160) {   // the trellis rows (tq_sub8_on): 160 dots at n_embd 2560, 8 lanes a row
            const int subwarp = threadIdx.x >> 3, t = threadIdx.x & 7;
            const int row = blockIdx.x * 32 + subwarp;            // 0 .. 2*n_ff
            if (row >= 2 * L.n_ff) return;
            const bool is_up = row >= L.n_ff;
            const int r = is_up ? row - (int) L.n_ff : row;
            const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
            float* dst = is_up ? up : gate;
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                if (e0 >= e1) continue;
                const uint8_t* blob = (const uint8_t*) grp_ptr[g];
                if (blob == nullptr) {
                    iq_record_null_expert();
                    if (t == 0) for (int e = e0; e < e1; ++e) dst[(size_t) e * L.n_ff + r] = 0.0f;
                    continue;
                }
                const uint8_t* wr = blob + w_off;
                const float sc = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, is_up ? 1 : 0) : 1.0f;
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    if (n == 1) {
                        const int off1[1] = { ent_tok[e] * 80 };
                        float s1[1];
                        row_dot_160_sub8<TG, 1, true, STAGE_GRID>(wr, xq, off1, 1, t, s1, s_grid);
                        if (t == 0) dst[(size_t) e * L.n_ff + r] = s1[0] * sc;
                    } else if (n == 2) {
                        const int off2[2] = { ent_tok[e] * 80, ent_tok[e + 1] * 80 };
                        float s2[2];
                        row_dot_160_sub8<TG, 2, true, STAGE_GRID>(wr, xq, off2, 2, t, s2, s_grid);
                        if (t < 2) dst[(size_t) (e + t) * L.n_ff + r] = s2[t] * sc;
                    } else if (n == 3) {
                        const int off3[3] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80 };
                        float s3[3];
                        row_dot_160_sub8<TG, 3, true, STAGE_GRID>(wr, xq, off3, 3, t, s3, s_grid);
                        if (t < 3) dst[(size_t) (e + t) * L.n_ff + r] = s3[t] * sc;
                    } else {
                        const int off4[4] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80, ent_tok[e + 3] * 80 };
                        float s4[4];
                        row_dot_160_sub8<TG, 4, true, STAGE_GRID>(wr, xq, off4, 4, t, s4, s_grid);
                        if (t < 4) dst[(size_t) (e + t) * L.n_ff + r] = s4[t] * sc;
                    }
                }
            }
            return;
        }
    } else if constexpr (SUB16) {
        if (xb == 80 && nb * Fmt<TG>::ipb == 80) {   // row_dot_80_sub16 covers exactly 80 dots (not the 128-value TQ blocks)
            const int subwarp = threadIdx.x >> 4, t = threadIdx.x & 15;
            const int row = blockIdx.x * 16 + subwarp;            // 0 .. 2*n_ff
            if (row >= 2 * L.n_ff) return;
            const bool is_up = row >= L.n_ff;
            const int r = is_up ? row - (int) L.n_ff : row;
            const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
            float* dst = is_up ? up : gate;
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                if (e0 >= e1) continue;
                const uint8_t* blob = (const uint8_t*) grp_ptr[g];
                if (blob == nullptr) {
                    iq_record_null_expert();
                    if (t == 0) for (int e = e0; e < e1; ++e) dst[(size_t) e * L.n_ff + r] = 0.0f;
                    continue;
                }
                const uint8_t* wr = blob + w_off;
                // NVFP4: the expert's s_gate / s_up on the FP32 output, as native_gu_kernel (1 otherwise: exact)
                const float sc = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, is_up ? 1 : 0) : 1.0f;
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    if (n == 1) {
                        const int off1[1] = { ent_tok[e] * 80 };
                        float s1[1];
                        row_dot_80_sub16<TG, 1, true, STAGE_GRID>(wr, xq, off1, 1, t, s1, s_grid);
                        if (t == 0) dst[(size_t) e * L.n_ff + r] = s1[0] * sc;
                    } else if (n == 2) {
                        const int off2[2] = { ent_tok[e] * 80, ent_tok[e + 1] * 80 };
                        float s2[2];
                        row_dot_80_sub16<TG, 2, true, STAGE_GRID>(wr, xq, off2, 2, t, s2, s_grid);
                        if (t < 2) dst[(size_t) (e + t) * L.n_ff + r] = s2[t] * sc;
                    } else if (n == 3) {
                        const int off3[3] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80 };
                        float s3[3];
                        row_dot_80_sub16<TG, 3, true, STAGE_GRID>(wr, xq, off3, 3, t, s3, s_grid);
                        if (t < 3) dst[(size_t) (e + t) * L.n_ff + r] = s3[t] * sc;
                    } else {
                        const int off4[4] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80, ent_tok[e + 3] * 80 };
                        float s4[4];
                        row_dot_80_sub16<TG, 4, true, STAGE_GRID>(wr, xq, off4, 4, t, s4, s_grid);
                        if (t < 4) dst[(size_t) (e + t) * L.n_ff + r] = s4[t] * sc;
                    }
                }
            }
            return;
        }
        if constexpr (SUB64) {   // the IQ gate/up types only (launch_gu: iq_sub64_gu)
            static_assert(kSub64Gu<TG>, "native_gu_multi_kernel: SUB64 is for the IQ gate/up types (no NVFP4 tail scale)");
            if (xb == 64 && nb * Fmt<TG>::ipb == 64) {   // SUB64 (iq_sub64_on, n_embd 2048): row_dot_80_sub16's 64-dot form
                const int subwarp = threadIdx.x >> 4, t = threadIdx.x & 15;
                const int row = blockIdx.x * 16 + subwarp;            // 0 .. 2*n_ff
                if (row >= 2 * L.n_ff) return;
                const bool is_up = row >= L.n_ff;
                const int r = is_up ? row - (int) L.n_ff : row;
                const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
                float* dst = is_up ? up : gate;
                for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                    const int e0 = grp_start[g], e1 = grp_start[g + 1];
                    if (e0 >= e1) continue;
                    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
                    if (blob == nullptr) {
                        iq_record_null_expert();
                        if (t == 0) for (int e = e0; e < e1; ++e) dst[(size_t) e * L.n_ff + r] = 0.0f;
                        continue;
                    }
                    const uint8_t* wr = blob + w_off;
                    for (int e = e0; e < e1; e += GRP_NC) {
                        const int n = min(GRP_NC, e1 - e);
                        if (n == 1) {
                            const int off1[1] = { ent_tok[e] * 64 };
                            float s1[1];
                            row_dot_80_sub16<TG, 1, true, STAGE_GRID, 64>(wr, xq, off1, 1, t, s1, s_grid);
                            if (t == 0) dst[(size_t) e * L.n_ff + r] = s1[0];
                        } else if (n == 2) {
                            const int off2[2] = { ent_tok[e] * 64, ent_tok[e + 1] * 64 };
                            float s2[2];
                            row_dot_80_sub16<TG, 2, true, STAGE_GRID, 64>(wr, xq, off2, 2, t, s2, s_grid);
                            if (t < 2) dst[(size_t) (e + t) * L.n_ff + r] = s2[t];
                        } else if (n == 3) {
                            const int off3[3] = { ent_tok[e] * 64, ent_tok[e + 1] * 64, ent_tok[e + 2] * 64 };
                            float s3[3];
                            row_dot_80_sub16<TG, 3, true, STAGE_GRID, 64>(wr, xq, off3, 3, t, s3, s_grid);
                            if (t < 3) dst[(size_t) (e + t) * L.n_ff + r] = s3[t];
                        } else {
                            const int off4[4] = { ent_tok[e] * 64, ent_tok[e + 1] * 64, ent_tok[e + 2] * 64, ent_tok[e + 3] * 64 };
                            float s4[4];
                            row_dot_80_sub16<TG, 4, true, STAGE_GRID, 64>(wr, xq, off4, 4, t, s4, s_grid);
                            if (t < 4) dst[(size_t) (e + t) * L.n_ff + r] = s4[t];
                        }
                    }
                }
                return;
            }
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // q4_lite (n_embd=2048 -> xb=64) IQ4_XS (TG=23) on sm_120+ wide builds: stage up to 4 group entries in smem (9 KB)
    // to avoid scattered global q8_1 reads in Wide-64 windows without spilling on flash_next or < sm_120.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 1200
    if constexpr (!kTqType<TG> && TG == 23 && strata::core::kCompiledGeometry.n_embd == 2048 && strata::kernels::kWindowMaxT > 8) {
        if (xb == 64) {
            constexpr int NC4 = 4;
            __shared__ uint32_t s_xq64[NC4 * 64 * 9];
            const block_q8_1* xs = reinterpret_cast<const block_q8_1*>(s_xq64);
            const int row = blockIdx.x * GU_ROWS + warp;
            const bool valid_row = row < 2 * L.n_ff;
            const bool is_up = row >= L.n_ff;
            const int r = is_up ? row - (int) L.n_ff : row;
            const size_t w_off = (is_up ? L.up_off : 0) + (size_t) (valid_row ? r : 0) * L.gu_row;
            float* dst = is_up ? up : gate;
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                if (e0 >= e1) continue;
                const uint8_t* blob = (const uint8_t*) grp_ptr[g];
                if (blob == nullptr) {
                    iq_record_null_expert();
                    iq_zero_gu_rows(gate, up, (int) L.n_ff, (int) blockIdx.x * GU_ROWS, GU_ROWS, e0, e1, threadIdx.x, 256);
                    continue;
                }
                const uint8_t* wr = blob + w_off;
                for (int e = e0; e < e1; e += NC4) {
                    const int n = min(NC4, e1 - e);
                    if (g > (int) blockIdx.y || e > e0) iq_sync_lds();
                    for (int i = 0; i < n; ++i) {
                        const uint32_t* src = reinterpret_cast<const uint32_t*>(xq + (size_t) ent_tok[e + i] * 64);
                        uint32_t* d = s_xq64 + i * (64 * 9);
                        for (int j = threadIdx.x; j < 64 * 9; j += 256) d[j] = src[j];
                    }
                    iq_sync_lds();
                    if (valid_row) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_multi<TG, 1, true, STAGE_GRID>(wr, xs, off1, 1, nb, lane, s1, s_grid);
                            if (lane == 0) dst[(size_t) e * L.n_ff + r] = s1[0];
                        } else if (n == 2) {
                            const int off2[2] = { 0, 64 };
                            float s2[2];
                            row_dot_multi<TG, 2, true, STAGE_GRID>(wr, xs, off2, 2, nb, lane, s2, s_grid);
                            if (lane < 2) dst[(size_t) (e + lane) * L.n_ff + r] = s2[lane];
                        } else if (n == 3) {
                            const int off3[3] = { 0, 64, 128 };
                            float s3[3];
                            row_dot_multi<TG, 3, true, STAGE_GRID>(wr, xs, off3, 3, nb, lane, s3, s_grid);
                            if (lane < 3) dst[(size_t) (e + lane) * L.n_ff + r] = s3[lane];
                        } else {
                            const int off4[4] = { 0, 64, 128, 192 };
                            float s4[4];
                            row_dot_multi<TG, 4, true, STAGE_GRID>(wr, xs, off4, 4, nb, lane, s4, s_grid);
                            if (lane < 4) dst[(size_t) (e + lane) * L.n_ff + r] = s4[lane];
                        }
                    }
                }
            }
            return;
        }
    }
#endif
    // cc 6.0 trellis experts (staged codebook): a block takes the row chunks blockIdx.x, + gridDim.x, ... so the 4 KB
    // codebook staging above is paid once for several chunks (the launch shrinks the grid to match); every other
    // launch has one chunk per block and this is the single pass it always was
    constexpr bool kRowLoop = kTqType<TG> && STAGE_GRID;
    if constexpr (kRowLoop) {
        // cc 6.0 trellis gate/up: the group's entries (GRP_NC at a time) are copied once to shared memory by the block, and the
        // block's row chunks all apply them from there: the apply reads each entry's q8_1 block with five 4-byte loads per
        // lane, which from global memory is what an extra entry costs on this card.  The same words, the same operations
        // in the same order (row_dot_multi), so the same sums.
        if (xb <= 80) {
            __shared__ uint32_t s_x[GRP_NC * 80 * 9];
            const block_q8_1* xs = reinterpret_cast<const block_q8_1*>(s_x);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const uint8_t* gp = (const uint8_t*) grp_ptr[g];
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                if (e0 >= e1) continue;
                if (gp == nullptr) {
                    iq_record_null_expert();
                    for (int rc = blockIdx.x; rc * GU_ROWS < 2 * L.n_ff; rc += gridDim.x) {
                        iq_zero_gu_rows(gate, up, (int) L.n_ff, rc * GU_ROWS, GU_ROWS, e0, e1, threadIdx.x, 256);
                    }
                    continue;
                }
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    __syncthreads();
                    for (int i = 0; i < n; ++i) {
                        const uint32_t* src = reinterpret_cast<const uint32_t*>(xq + (size_t) ent_tok[e + i] * xb);
                        for (int j = threadIdx.x; j < xb * 9; j += 256) s_x[i * xb * 9 + j] = src[j];
                    }
                    __syncthreads();
                    for (int rc = blockIdx.x; rc * GU_ROWS < 2 * L.n_ff; rc += gridDim.x) {
                        const int row = rc * GU_ROWS + warp;
                        if (row >= 2 * L.n_ff) continue;
                        const bool is_up = row >= L.n_ff;
                        const int r = is_up ? row - (int) L.n_ff : row;
                        const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
                        float* dst = is_up ? up : gate;
                        const uint8_t* wr = gp + w_off;
                        const float sc = (TG == 40 && L.tail_off) ? ld_tail_f32(gp, L.tail_off, is_up ? 1 : 0) : 1.0f;
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_multi<TG, 1, true, STAGE_GRID>(wr, xs, off1, 1, nb, lane, s1, s_grid);
                            if (lane == 0) dst[(size_t) e * L.n_ff + r] = s1[0] * sc;
                        } else if (n == 2) {
                            const int off2[2] = { 0, xb };
                            float s2[2];
                            row_dot_multi<TG, 2, true, STAGE_GRID>(wr, xs, off2, 2, nb, lane, s2, s_grid);
                            if (lane < 2) dst[(size_t) (e + lane) * L.n_ff + r] = s2[lane] * sc;
                        } else if (n == 3) {
                            const int off3[3] = { 0, xb, 2 * xb };
                            float s3[3];
                            row_dot_multi<TG, 3, true, STAGE_GRID>(wr, xs, off3, 3, nb, lane, s3, s_grid);
                            if (lane < 3) dst[(size_t) (e + lane) * L.n_ff + r] = s3[lane] * sc;
                        } else {
                            const int off4[4] = { 0, xb, 2 * xb, 3 * xb };
                            float s4[4];
                            row_dot_multi<TG, 4, true, STAGE_GRID>(wr, xs, off4, 4, nb, lane, s4, s_grid);
                            if (lane < 4) dst[(size_t) (e + lane) * L.n_ff + r] = s4[lane] * sc;
                        }
                    }
                }
            }
            return;
        }
    }
    for (int rc = blockIdx.x; ; rc += gridDim.x) {
    const int row = rc * GU_ROWS + warp;             // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) break;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // the group stride, as native_gu_kernel
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        if (blob == nullptr) {
            iq_record_null_expert();
            if (lane == 0) for (int e = e0; e < e1; ++e) dst[(size_t) e * L.n_ff + r] = 0.0f;
            continue;
        }
        const uint8_t* wr = blob + w_off;
        // NVFP4: the expert's s_gate / s_up on the FP32 output, as native_gu_kernel (1 otherwise: exact)
        const float sc = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, is_up ? 1 : 0) : 1.0f;
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = { ent_tok[e] * xb };
                float s1[1];
                row_dot_multi<TG, 1, true, STAGE_GRID>(wr, xq, off1, 1, nb, lane, s1, s_grid);
                if (lane == 0) dst[(size_t) e * L.n_ff + r] = s1[0] * sc;
            } else if (n == 2) {
                const int off2[2] = { ent_tok[e] * xb, ent_tok[e + 1] * xb };
                float s2[2];
                row_dot_multi<TG, 2, true, STAGE_GRID>(wr, xq, off2, 2, nb, lane, s2, s_grid);
                if (lane < 2) dst[(size_t) (e + lane) * L.n_ff + r] = s2[lane] * sc;
            } else if (n == 3) {
                const int off3[3] = { ent_tok[e] * xb, ent_tok[e + 1] * xb, ent_tok[e + 2] * xb };
                float s3[3];
                row_dot_multi<TG, 3, true, STAGE_GRID>(wr, xq, off3, 3, nb, lane, s3, s_grid);
                if (lane < 3) dst[(size_t) (e + lane) * L.n_ff + r] = s3[lane] * sc;
            } else {
                const int off4[4] = { ent_tok[e] * xb, ent_tok[e + 1] * xb, ent_tok[e + 2] * xb, ent_tok[e + 3] * xb };
                float s4[4];
                row_dot_multi<TG, 4, true, STAGE_GRID>(wr, xq, off4, 4, nb, lane, s4, s_grid);
                if (lane < 4) dst[(size_t) (e + lane) * L.n_ff + r] = s4[lane] * sc;
            }
        }
    }
    if constexpr (!kRowLoop) break;
    }
}

// APR (prism.hadamard): y = H_block (signs * x) per block of each row, block = blockDim.x (a power of two <= 1024),
// one thread block per (row block, row).  The butterflies are the CPU's (hadamard.cpp) in the same order, so the
// rotated values are the same floats.
template<typename T> __device__ __forceinline__ float ld_f(const T* p) { return (float) *p; }
template<> __device__ __forceinline__ float ld_f<__half>(const __half* p) { return __half2float(*p); }
template<typename T> __device__ __forceinline__ void st_f(T* p, float v) { *p = v; }
template<> __device__ __forceinline__ void st_f<__half>(__half* p, float v) { *p = __float2half(v); }
template<typename T>
__global__ void hadamard_rows_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t width,
                                     const float* __restrict__ signs, float scale) {
    extern __shared__ float hbuf[];
    const int n = blockDim.x, i = threadIdx.x;
    const int64_t col = (int64_t) blockIdx.x * n + i, at = (int64_t) blockIdx.y * width + col;
    float v = ld_f<T>(x + at);
    if (signs) v *= signs[col];
    hbuf[i] = v;
    for (int len = 1; len < n; len <<= 1) {
        __syncthreads();
        if ((i & len) == 0) {
            const float a = hbuf[i], c = hbuf[i + len];
            hbuf[i] = a + c;
            hbuf[i + len] = a - c;
        }
    }
    __syncthreads();
    st_f<T>(y + at, hbuf[i] * scale);
}

__global__ void swiglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ h,
                                      long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    h[i] = (g / (1.0f + __expf(-g))) * up[i];
}

template<int TD>
__global__ void __launch_bounds__(256) native_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                          const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ n_groups,
                                                          const int32_t* __restrict__ ent_dst,
                                                          const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                          float* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= L.n_embd) return;
    const size_t off = L.down_off + (size_t) r * L.d_row;
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // as native_gu_kernel
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        if (blob == nullptr) {
            iq_record_null_expert();
            if (lane == 0) for (int e = e0; e < e1; ++e) out[(size_t) ent_dst[e] * L.n_embd + r] = 0.0f;
            continue;
        }
        const uint8_t* wr = blob + off;
        const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;   // NVFP4: s_down
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot<TD>(wr, hq + (size_t) e * hb, nb, lane);
            if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s * sd;
        }
    }
}

// the 8-lane down rows: IQ4_NL's K = 40, NVFP4's K = 20
template<int TD, int NC, bool EXACT_N = false, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n, int t,
                                             float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    if constexpr (TD == 40) row_dot_20_sub8<TD, NC, EXACT_N, 20, STAGE_GRID>(row, x, off, n, t, s);
    else row_dot_40_sub8<TD, NC, EXACT_N, STAGE_GRID>(row, x, off, n, t, s, s_grid);
}

// native_down_kernel with the entries taken GRP_NC at a time.  NV16_SUB8: the 8-lane rows also for the IQ down types'
// 16 calls a row (n_ff 512; launch_down sets it where iq_sub64_d holds, with native_expert_grouped's 32-row grid);
// STAGE_TQ then stages the IQ codebook (stage_iq_grid), as for the trellis types.
template<int TD, bool SUB_DOWN = true, bool STAGE_TQ = false, bool NV16_SUB8 = false>
__global__ void __launch_bounds__(256) native_down_multi_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                const int32_t* __restrict__ grp_start,
                                                                const int32_t* __restrict__ n_groups,
                                                                const int32_t* __restrict__ ent_dst,
                                                                const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                                float* __restrict__ out) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    STRATA_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TD, STAGE_TQ>::value);   // the trellis codebook on a cc 6.0 card, else 4 unused words
    const uint32_t* s_grid = stage_iq_grid<TD, STAGE_TQ>(s_grid_buf, threadIdx.x, 256);
    STRATA_SHARED_ALIGN16_U32(s_hq_buf, GRP_NC * 20 * 9);   // 16-byte aligned: NV16_SUB8's int4 copy
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    if constexpr (NV16_SUB8) {
        // the IQ down rows of iq_sub64_on (n_ff 512: hb 16, 16 calls a row): 8 lanes a row, 32 rows a block (the launch's
        // d_rows), the chunk's q8_1 rows staged with 16-byte copies.  row_dot_20_sub8's 16-item tree is row_dot_multi's:
        // warp_sum's o = 16 step adds +0 (lanes 16-31 hold no call), then lane t + 8, then 4, 2, 1.
        static_assert(SUB_DOWN && kSub64Down<TD>, "native_down_multi_kernel: NV16_SUB8 is for the IQ down types");
        if (hb == 16 && nb * Fmt<TD>::ipb == 16) {
            const int r = blockIdx.x * 32 + (threadIdx.x >> 3);
            const int t = threadIdx.x & 7;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                if (e0 >= e1) continue;
                const uint8_t* blob = (const uint8_t*) grp_ptr[g];
                if (blob == nullptr) {
                    iq_record_null_expert();
                    iq_zero_down_rows(out, ent_dst, (int) L.n_embd, (int) blockIdx.x * 32, 32, e0, e1, threadIdx.x, 256);
                    continue;
                }
                const uint8_t* wr = blob + w_off;
                const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;   // NVFP4: s_down
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 16);
                    const int words = n * (16 * 9);   // <= GRP_NC * 20 * 9; a multiple of 4
                    if (g > (int) blockIdx.y || e > e0) iq_sync_lds();
                    if (((uintptr_t) src & 15u) == 0 && ((uintptr_t) s_hq_buf & 15u) == 0) {
                        const int4* src4 = reinterpret_cast<const int4*>(src);
                        int4* dst4 = reinterpret_cast<int4*>(s_hq_buf);
                        for (int i = threadIdx.x; i < (words >> 2); i += 256) dst4[i] = src4[i];
                    } else {
                        for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                    }
                    iq_sync_lds();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_20_sub8<TD, 1, true, 16, STAGE_TQ>(wr, s_hq, off1, 1, t, s1, nullptr, s_grid);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
                        } else if (n == 2) {
                            const int off2[2] = { 0, 16 };
                            float s2[2];
                            row_dot_20_sub8<TD, 2, true, 16, STAGE_TQ>(wr, s_hq, off2, 2, t, s2, nullptr, s_grid);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s2[t];
                        } else if (n == 3) {
                            const int off3[3] = { 0, 16, 32 };
                            float s3[3];
                            row_dot_20_sub8<TD, 3, true, 16, STAGE_TQ>(wr, s_hq, off3, 3, t, s3, nullptr, s_grid);
                            if (t < 3) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s3[t];
                        } else {
                            const int off4[4] = { 0, 16, 32, 48 };
                            float s4[4];
                            row_dot_20_sub8<TD, 4, true, 16, STAGE_TQ>(wr, s_hq, off4, 4, t, s4, nullptr, s_grid);
                            if (t < 4) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s4[t];
                        }
                    }
                }
            }
            return;
        }
    }
    if constexpr (SUB_DOWN && kTqType<TD> && STAGE_TQ) {
        // cc 6.0 trellis down rows (K = 40 dots at n_ff 640, the IQ4_NL row shape): 8 lanes a row, 32 rows a chunk, and a
        // block takes the chunks blockIdx.x, + gridDim.x, ... of one staged codebook and one staged set of activations
        // (the launch shrinks the grid to match).  The sums are row_dot_40_sub8's, as the IQ4_NL rows.
        if (hb == 20) {
            const int t = threadIdx.x & 7;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                if (e0 >= e1) continue;
                const uint8_t* gp = (const uint8_t*) grp_ptr[g];
                if (gp == nullptr) {
                    iq_record_null_expert();
                    for (int rc = blockIdx.x; rc * 32 < L.n_embd; rc += gridDim.x) {
                        iq_zero_down_rows(out, ent_dst, (int) L.n_embd, rc * 32, 32, e0, e1, threadIdx.x, 256);
                    }
                    continue;
                }
                const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(gp, L.tail_off, 2) : 1.0f;
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                    const int words = n * (20 * 9);
                    __syncthreads();
                    for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                    __syncthreads();
                    for (int rc = blockIdx.x; rc * 32 < L.n_embd; rc += gridDim.x) {
                        const int r = rc * 32 + (threadIdx.x >> 3);
                        if (r >= L.n_embd) continue;
                        const uint8_t* wr = gp + L.down_off + (size_t) r * L.d_row;
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_sub8<TD, 1, true, STAGE_TQ>(wr, s_hq, off1, 1, t, s1, s_grid);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                        } else if (n == 2) {
                            const int off2[2] = { 0, 20 };
                            float s2[2];
                            row_dot_sub8<TD, 2, true, STAGE_TQ>(wr, s_hq, off2, 2, t, s2, s_grid);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s2[t] * sd;
                        } else if (n == 3) {
                            const int off3[3] = { 0, 20, 40 };
                            float s3[3];
                            row_dot_sub8<TD, 3, true, STAGE_TQ>(wr, s_hq, off3, 3, t, s3, s_grid);
                            if (t < 3) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s3[t] * sd;
                        } else {
                            const int off4[4] = { 0, 20, 40, 60 };
                            float s4[4];
                            row_dot_sub8<TD, 4, true, STAGE_TQ>(wr, s_hq, off4, 4, t, s4, s_grid);
                            if (t < 4) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s4[t] * sd;
                        }
                    }
                }
            }
            return;
        }
    } else
    if constexpr (SUB_DOWN && (TD == 20 || TD == 40)) {   // IQ4_NL (K 40) and NVFP4 (K 20): 8-lane rows
        if (hb == 20) {
            const int r = blockIdx.x * 32 + (threadIdx.x >> 3);
            const int t = threadIdx.x & 7;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                if (e0 >= e1) continue;
                const uint8_t* blob = (const uint8_t*) grp_ptr[g];
                if (blob == nullptr) {
                    iq_record_null_expert();
                    iq_zero_down_rows(out, ent_dst, (int) L.n_embd, (int) blockIdx.x * 32, 32, e0, e1, threadIdx.x, 256);
                    continue;
                }
                const uint8_t* wr = blob + w_off;
                const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;   // NVFP4: s_down
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                    const int words = n * (20 * 9);
                    if (g > (int) blockIdx.y || e > e0) iq_sync_lds();
                    for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                    iq_sync_lds();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_sub8<TD, 1, true, STAGE_TQ>(wr, s_hq, off1, 1, t, s1, s_grid);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                        } else if (n == 2) {
                            const int off2[2] = { 0, 20 };
                            float s2[2];
                            row_dot_sub8<TD, 2, true, STAGE_TQ>(wr, s_hq, off2, 2, t, s2, s_grid);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s2[t] * sd;
                        } else if (n == 3) {
                            const int off3[3] = { 0, 20, 40 };
                            float s3[3];
                            row_dot_sub8<TD, 3, true, STAGE_TQ>(wr, s_hq, off3, 3, t, s3, s_grid);
                            if (t < 3) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s3[t] * sd;
                        } else {
                            const int off4[4] = { 0, 20, 40, 60 };
                            float s4[4];
                            row_dot_sub8<TD, 4, true, STAGE_TQ>(wr, s_hq, off4, 4, t, s4, s_grid);
                            if (t < 4) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s4[t] * sd;
                        }
                    }
                }
            }
            return;
        }
    } else if constexpr (SUB_DOWN && TD == 42) {
        if (hb == 20) {
            const int r = blockIdx.x * 16 + (threadIdx.x >> 4);
            const int t = threadIdx.x & 15;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                if (e0 >= e1) continue;
                const uint8_t* blob = (const uint8_t*) grp_ptr[g];
                if (blob == nullptr) {
                    iq_record_null_expert();
                    iq_zero_down_rows(out, ent_dst, (int) L.n_embd, (int) blockIdx.x * 16, 16, e0, e1, threadIdx.x, 256);
                    continue;
                }
                const uint8_t* wr = blob + w_off;
                const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;   // NVFP4: s_down
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                    const int words = n * (20 * 9);
                    if (g > (int) blockIdx.y || e > e0) iq_sync_lds();
                    for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                    iq_sync_lds();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_20_sub16<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                        } else if (n == 2) {
                            const int off2[2] = { 0, 20 };
                            float s2[2];
                            row_dot_20_sub16<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s2[t] * sd;
                        } else if (n == 3) {
                            const int off3[3] = { 0, 20, 40 };
                            float s3[3];
                            row_dot_20_sub16<TD, 3, true>(wr, s_hq, off3, 3, t, s3);
                            if (t < 3) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s3[t] * sd;
                        } else {
                            const int off4[4] = { 0, 20, 40, 60 };
                            float s4[4];
                            row_dot_20_sub16<TD, 4, true>(wr, s_hq, off4, 4, t, s4);
                            if (t < 4) out[(size_t) ent_dst[e + t] * L.n_embd + r] = s4[t] * sd;
                        }
                    }
                }
            }
            return;
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    const bool valid_r = (r < L.n_embd);
    const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // the group stride, as native_gu_kernel
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        if (blob == nullptr) {
            iq_record_null_expert();
            iq_zero_down_rows(out, ent_dst, (int) L.n_embd, (int) blockIdx.x * 8, 8, e0, e1, threadIdx.x, 256);
            continue;
        }
        const uint8_t* wr = blob + w_off;
        const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;   // NVFP4: s_down
        if (hb == 20) {
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = min(GRP_NC, e1 - e);
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                const int words = n * (20 * 9);
                if (g > (int) blockIdx.y || e > e0) iq_sync_lds();
                for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                iq_sync_lds();
                if (valid_r) {
                    if (n == 1) {
                        const int off1[1] = { 0 };
                        float s1[1];
                        row_dot_multi<TD, 1, true, STAGE_TQ>(wr, s_hq, off1, 1, nb, lane, s1, s_grid);
                        if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                    } else if (n == 2) {
                        const int off2[2] = { 0, 20 };
                        float s2[2];
                        row_dot_multi<TD, 2, true, STAGE_TQ>(wr, s_hq, off2, 2, nb, lane, s2, s_grid);
                        if (lane < 2) out[(size_t) ent_dst[e + lane] * L.n_embd + r] = s2[lane] * sd;
                    } else {
                        int off[GRP_NC];
#pragma unroll
                        for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * 20;
                        float s[GRP_NC];
                        row_dot_multi<TD, GRP_NC, false, STAGE_TQ>(wr, s_hq, off, n, nb, lane, s, s_grid);
#pragma unroll
                        for (int c = 0; c < GRP_NC; ++c)
                            if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c] * sd;
                    }
                }
            }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
        } else if constexpr (!SUB_DOWN && strata::core::kCompiledGeometry.n_ff == 512) {
            if (hb == 16) {
                constexpr int NC4 = GRP_NC;
                const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
                for (int e = e0; e < e1; e += NC4) {
                    const int n = min(NC4, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 16);
                    const int words = n * (16 * 9);
                    if (g > (int) blockIdx.y || e > e0) iq_sync_lds();
                    for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                    iq_sync_lds();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_multi<TD, 1, true, STAGE_TQ>(wr, s_hq, off1, 1, nb, lane, s1, s_grid);
                            if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                        } else if (n == 2) {
                            const int off2[2] = { 0, 16 };
                            float s2[2];
                            row_dot_multi<TD, 2, true, STAGE_TQ>(wr, s_hq, off2, 2, nb, lane, s2, s_grid);
                            if (lane < 2) out[(size_t) ent_dst[e + lane] * L.n_embd + r] = s2[lane] * sd;
                        } else {
                            int off4[NC4];
#pragma unroll
                            for (int c = 0; c < NC4; ++c) off4[c] = min(c, n - 1) * 16;
                            float s4[NC4];
                            row_dot_multi<TD, NC4, false, STAGE_TQ>(wr, s_hq, off4, n, nb, lane, s4, s_grid);
#pragma unroll
                            for (int c = 0; c < NC4; ++c)
                                if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s4[c] * sd;
                        }
                    }
                }
            } else if (valid_r) {
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    int off[GRP_NC];
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
                    float s[GRP_NC];
                    row_dot_multi<TD, GRP_NC, false, STAGE_TQ>(wr, hq, off, n, nb, lane, s, s_grid);
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c)
                        if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c] * sd;
                }
            }
#endif
        } else if (valid_r) {
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = min(GRP_NC, e1 - e);
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
                float s[GRP_NC];
                row_dot_multi<TD, GRP_NC, false, STAGE_TQ>(wr, hq, off, n, nb, lane, s, s_grid);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c] * sd;
            }
        }
    }
}

