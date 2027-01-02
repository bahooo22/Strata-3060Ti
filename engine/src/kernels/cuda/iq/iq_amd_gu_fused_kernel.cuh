// iq: iq_amd_gu_fused_kernel.cuh - native_gu_fused_kernel

#pragma once

// 16-byte activation and codebook copies (bitwise identical output).
template<int TG, int NT = 256, bool SKIP_HOT = false, bool NV64_SUB16 = false, bool SUB16_64 = false, int LNT = LDS_NT, int MAX_CNT = 99999, bool NVFP4_FAST = false, bool COPY16 = false>
__global__ void __launch_bounds__(NT) native_gu_fused_kernel(const unsigned long long* grp_ptr_,
                                                              const int32_t* grp_start_,
                                                              const int32_t* n_groups_,
                                                              const int32_t* ent_tok_,
                                                              const block_q8_1* xq_, NativeExpertLayout L,
                                                              block_q8_1* hq_,
                                                              const int32_t* cold_idx_ = nullptr) {
    pdl_wait();
    pdl_trigger();   // wait before trigger (REVIEW-NV S4)
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    const block_q8_1* STRATA_PDL_RESTRICT xq = xq_;
    block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    const int32_t* STRATA_PDL_RESTRICT cold_idx = cold_idx_;
    using F = Fmt<TG>;
    constexpr bool kHasGrid = (TG == 16 || TG == 17 || TG == 18 || TG == 21 || TG == 22);
    static_assert(NT == 256 || (NT == 512 && (!kHasGrid || TG == 21) && TG != 40));
    constexpr int kWarps = NT / 32, kPasses = 32 / kWarps;
    // Split-bank u32 grid (IQ2_XXS=512, IQ2_XS=1024, IQ2_S=2048); IQ3_XXS/IQ3_S omit sign masks on wave32 HIP.
#if STRATA_IQ_W32
    constexpr int kGridN = kHasGrid ? (TG == 22 ? 2048 : (TG == 17) ? 1024 : (TG == 16 || TG == 21) ? 512 : 256) : 1;
#else
    constexpr int kGridN = kHasGrid ? (TG == 22 ? 2048 : (TG == 17 || TG == 21) ? 1024 : 512) : 1;
#endif
    __shared__ uint32_t sgrid[kGridN];
    __shared__ float res[LNT][64];
    constexpr bool kGuQ2u = (TG == 10 && SUB16_64);
    __shared__ short2 sx_q2u[kGuQ2u ? LNT * 64 : 1];
    // 16-byte aligned for NV64_SUB16's int4 copy; its own name, as native_gu_lds_kernel declares sx_raw without the alignment
    extern __shared__ __align__(16) int sx_raw16[];
    int* const sx_raw = sx_raw16;
    const int n_total = *n_groups;
    if ((int) blockIdx.y >= n_total) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (!SKIP_HOT) {
        const int g0 = (int) blockIdx.y;
        if (grp_start[g0] >= grp_start[g0 + 1]) return;
    }
    if constexpr (COPY16 && (TG == 17 || TG == 22)) {
        stage_iq2_split16<(TG == 17 ? 512 : 1024)>(sgrid, TG == 17 ? iq2xs_grid : iq2s_grid, tid, NT);
    } else if constexpr (COPY16 && TG == 21 && STRATA_IQ_W32) {
        if ((((uintptr_t) sgrid | (uintptr_t) iq3s_grid) & 15u) == 0) {
            for (int i = tid; i < 512 / 4; i += NT) ((int4*) sgrid)[i] = ((const int4*) iq3s_grid)[i];
        } else {
            for (int i = tid; i < 512; i += NT) sgrid[i] = iq3s_grid[i];
        }
    } else if constexpr (TG == 16) {
        stage_iq2_split<256>(sgrid, iq2xxs_grid, tid, 256);
    } else if constexpr (TG == 17) {
        stage_iq2_split<512>(sgrid, iq2xs_grid, tid, 256);
    } else if constexpr (TG == 22) {
        stage_iq2_split<1024>(sgrid, iq2s_grid, tid, 256);
    } else if constexpr (TG == 18) {
        sgrid[tid] = iq3xxs_grid[tid];
#if !STRATA_IQ_W32
        stage_iq3xxs_masks(sgrid, tid, 256);
#endif
    } else if constexpr (TG == 21) {
        for (int i = tid; i < 512; i += NT) sgrid[i] = iq3s_grid[i];
#if !STRATA_IQ_W32
        if (tid < 256) {
            sgrid[512 + tid] = (uint32_t) nib_mask((uint32_t) tid);
            sgrid[768 + tid] = (uint32_t) nib_mask((uint32_t) tid >> 4);
        }
#endif
    }
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32), hb = (int) (L.n_ff / 32);
    const int r0 = blockIdx.x * 32;
    const block_q8_1* sx = (const block_q8_1*) sx_raw;
    constexpr bool kStageSplit = (TG == 16 || TG == 17 || TG == 18 || TG == 21 || TG == 22);
    constexpr bool kLoadFast = kStageSplit || (TG == 40 && NVFP4_FAST);
    for (int ci = (int) blockIdx.y; ci < n_total; ci += (int) gridDim.y) {
    const int g = (SKIP_HOT && cold_idx != nullptr) ? cold_idx[ci] : ci;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if constexpr (MAX_CNT < 99999) { if (e0 >= e1 || (e1 - e0) > MAX_CNT) continue; }
    else if (e0 >= e1) { if constexpr (SKIP_HOT) continue; else return; }
    if constexpr (SKIP_HOT) { if (cold_idx == nullptr && e1 - e0 > 8) continue; }
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    if (blob == nullptr) {
        iq_record_null_expert();
        iq_zero_hq_tile(hq, hb, (int) blockIdx.x, e0, e1, tid, NT);
        continue;
    }
    const float s_gate = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 0) : 1.0f;
    const float s_up   = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 1) : 1.0f;
    auto wrow = [&](int i) -> const uint8_t* {   // i < 32: gate row r0 + i, else up row r0 + i - 32
        return blob + (i < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (i & 31)) * L.gu_row;
    };
    const int kitems = nb * F::ipb;
    const bool use_sub16 = NT == 256 && kSplit<TG> && (kitems == 80 || (NV64_SUB16 && (TG == 40 || kSub64Gu<TG>) && kitems == 64) || (SUB16_64 && (kitems == 64 || kitems == 128)));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210
    // The sub16 pass pairs 16 gate rows with the corresponding 16 up rows.
    auto hint = [&](int p) {
        if constexpr (TG == 16 || TG == 18 || TG == 21 || TG == 22 || TG == 23) {
            if (p >= 4) return;
            const auto* first = wrow(16 * p);
            for (size_t byte = tid * 128; byte < 16 * L.gu_row; byte += NT * 128)
                asm volatile("prefetch.global.L1 [%0];" :: "l"(first + byte));
        }
    };
    hint(0);
    if (use_sub16) hint(2);
#endif
    for (int c0 = e0; c0 < e1; c0 += LNT) {
        const int cn = min(LNT, e1 - c0);
        iq_sync_lds_w32();
        for (int j = 0; j < cn; ++j) {
            const int* src = (const int*) (xq + (size_t) ent_tok[c0 + j] * xb);
            int* dst = sx_raw + j * xb * 9;
            if constexpr ((NV64_SUB16 && TG != 40) || COPY16) {
                // 16-byte copies where both ends allow them (the destination row too: xb * 9 words a row)
                if ((xb & 3) == 0 && ((uintptr_t) src & 15u) == 0 && ((uintptr_t) dst & 15u) == 0) {
                    const int4* src4 = (const int4*) src;
                    int4* dst4 = (int4*) dst;
                    for (int i = tid; i < (xb * 9) >> 2; i += NT) dst4[i] = src4[i];
                } else {
                    for (int i = tid; i < xb * 9; i += NT) dst[i] = src[i];
                }
            } else {
                for (int i = tid; i < xb * 9; i += NT) dst[i] = src[i];
            }
        }
        if constexpr (kGuQ2u) {
            if (xb <= 64) {
                for (int b = tid; b < cn * xb; b += NT) {
                    const int j = b / xb, bi = b % xb;
                    const int* u = (const int*) (xq + (size_t) ent_tok[c0 + j] * xb + bi)->qs;
                    int u0 = 0, u1 = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        u0 = ggml_cuda_dp4a(0x01010101, u[k], u0);
                        u1 = ggml_cuda_dp4a(0x01010101, u[k + 4], u1);
                    }
                    sx_q2u[b] = make_short2((short) u0, (short) u1);
                }
            }
        }
        iq_sync_lds_w32();
        const short2* gu_q2u_ptr = (kGuQ2u && xb <= 64) ? sx_q2u : nullptr;
        if (use_sub16) {
            // 16-lane sub-warp dual-row (gate+up pair): 16 pairs/pass x 2 passes = 64 rows, 100% active lanes (0 idle
            // lanes on k=64..79), halves shared activation reads, bitwise identical addition tree to warp_sum!
            const int sub = tid >> 4;
            const int t16 = tid & 15;
            for (int p = 0; p < 2; ++p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210
                if (c0 == e0 && p == 0) { hint(1); hint(3); }
#endif
                const int i0 = p * 16 + sub;
                const int i1 = 32 + i0;
                const uint8_t* w0 = wrow(i0);
                const uint8_t* w1 = wrow(i1);
                auto pass16 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    if constexpr (kSplit<TG>) {
                        int off[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) off[j] = j * xb;
                        float s0[NTC], s1[NTC];
                        if constexpr (NV64_SUB16 && TG == 40) {
                            row_dot2_80_sub16<TG, NTC, true, kLoadFast, 64>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                            (const uint32_t*) sgrid);
                        } else if (kitems == 80) {
                            row_dot2_80_sub16<TG, NTC, true, kLoadFast>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                        (const uint32_t*) sgrid);
                        } else if constexpr (NV64_SUB16) {   // kSub64Gu<TG>, kitems == 64 (the branch's test)
                            row_dot2_64_sub16<TG, NTC, true, kLoadFast>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                        (const uint32_t*) sgrid);
                        } else if constexpr (SUB16_64) {
                            if (kitems == 64) {
                                row_dot2_64_sub16<TG, NTC, true, kLoadFast>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                            (const uint32_t*) sgrid, gu_q2u_ptr);
                            } else {
                                row_dot2_sub16<TG, NTC, 128, true, kLoadFast>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                              (const uint32_t*) sgrid, gu_q2u_ptr);
                            }
                        }
                        if (t16 == 0) {
#pragma unroll
                            for (int j = 0; j < NTC; ++j) { res[j][i0] = s0[j]; res[j][i1] = s1[j]; }
                        }
                    }
                };
                if constexpr (LNT == 8) {
                    switch (cn) {
                        case 1: pass16(std::integral_constant<int, 1>{}); break;
                        case 2: pass16(std::integral_constant<int, 2>{}); break;
                        case 3: pass16(std::integral_constant<int, 3>{}); break;
                        case 4: pass16(std::integral_constant<int, 4>{}); break;
                        case 5: pass16(std::integral_constant<int, 5>{}); break;
                        case 6: pass16(std::integral_constant<int, 6>{}); break;
                        case 7: pass16(std::integral_constant<int, 7>{}); break;
                        default: pass16(std::integral_constant<int, 8>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass16(std::integral_constant<int, 1>{}); break;
                        case 2: pass16(std::integral_constant<int, 2>{}); break;
                        case 3: pass16(std::integral_constant<int, 3>{}); break;
                        default: pass16(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
        } else {
            for (int p = 0; p < kPasses; ++p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210
                if (c0 == e0) hint(p + 1);
#endif
                const int i0 = p * (2 * kWarps) + warp, i1 = i0 + kWarps;
                const uint8_t* w0 = wrow(i0);
                const uint8_t* w1 = wrow(i1);
                auto pass = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                    for (int k = lane; k < nb * F::ipb; k += 32) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        if constexpr (kSplit<TG>) {
                            const auto rw0 = Split<TG>::template load<kLoadFast>(w0, kbx, iqs, (const uint32_t*) sgrid);
                            const auto rw1 = Split<TG>::template load<kLoadFast>(w1, kbx, iqs, (const uint32_t*) sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                                s0[j] += Split<TG>::apply(rw0, xk, iqs);
                                s1[j] += Split<TG>::apply(rw1, xk, iqs);
                            }
                        } else {
                            // The fallback is also instantiated for K-quant types whose DotG<TG>
                            // has no specialization (e.g. 8/12/13); use the existing Split<TG>
                            // traits, which perform the same dot arithmetic, so nvcc never forms
                            // an incomplete type here.
                            const auto rw0 = Split<TG>::load(w0, kbx, iqs, nullptr);
                            const auto rw1 = Split<TG>::load(w1, kbx, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                                s0[j] += Split<TG>::apply(rw0, xk, iqs);
                                s1[j] += Split<TG>::apply(rw1, xk, iqs);
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = warp_sum(s0[j]), b = warp_sum(s1[j]);
                        if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                    }
                };
                if constexpr (LNT == 8) {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        case 4: pass(std::integral_constant<int, 4>{}); break;
                        case 5: pass(std::integral_constant<int, 5>{}); break;
                        case 6: pass(std::integral_constant<int, 6>{}); break;
                        case 7: pass(std::integral_constant<int, 7>{}); break;
                        default: pass(std::integral_constant<int, 8>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        default: pass(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
        }
        iq_sync_lds_w32();
        if (warp < cn) {   // swiglu_entries_kernel + quantize_q8_1_kernel, one block of 32 h values per entry
            const float gg = res[warp][lane] * s_gate, uu = res[warp][32 + lane] * s_up;
            float xi;
            if constexpr (SUB16_64) {
                xi = rdna23_swiglu_prod(gg, uu);
            } else {
#if defined(__HIPCC__)
                xi = (gg / (1.0f + __expf(-gg))) * uu;
#else
                xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
#endif
            }
            const float amax = warp_max(fabsf(xi));
            const float sum = warp_sum(xi);
            const float d = q8_1_finite(amax / 127.0f);   // #606, as q8_1_store: finite blocks bit for bit
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
    if constexpr (!SKIP_HOT) break;
    }
}

