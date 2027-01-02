// iq: iq_amd_down_lds_kernel.cuh - native_down_lds_kernel

#pragma once

template<int TD, int NT = 256, bool SKIP_HOT = false, bool NV16_SUB8 = false, bool HALO_SUB512 = false, int LNT = LDS_NT, bool R97_SUB8 = false, int MAX_CNT = 99999, bool FIXED_IQ = false, bool NVFP4_FAST = false>
__global__ void __launch_bounds__(NT) native_down_lds_kernel(const unsigned long long* grp_ptr_,
                                                              const int32_t* grp_start_,
                                                              const int32_t* n_groups_,
                                                              const int32_t* ent_dst_,
                                                              const block_q8_1* hq_, NativeExpertLayout L,
                                                              float* out_,
                                                              const int32_t* cold_idx_ = nullptr) {
    pdl_wait();
    pdl_trigger();   // wait before trigger (REVIEW-NV S4)
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;   // write-only after pdl_wait(); keeps TD=20 at STACK:0
    const int32_t* STRATA_PDL_RESTRICT cold_idx = cold_idx_;
    using F = Fmt<TD>;
    static_assert(NT == 256 || (NT == 512 && (TD == 8 || TD == 12 || TD == 13 || TD == 14 || TD == 21)));
    constexpr int kWarps = NT / 32;
    constexpr bool kStageSplit = (TD == 16 || TD == 17 || TD == 18 || TD == 21 || TD == 22);
    constexpr bool kLoadFast = kStageSplit || (TD == 40 && NVFP4_FAST);
#if STRATA_IQ_W32
    constexpr int kGridN = (TD == 22) ? 2048 : (TD == 17) ? 1024 : (TD == 16 || TD == 21) ? 512 : (TD == 18) ? 256 : 1;
#else
    constexpr int kGridN = (TD == 22) ? 2048 : (TD == 17 || TD == 21) ? 1024 : (TD == 16 || TD == 18) ? 512 : 1;
#endif
    __shared__ uint32_t sgrid[kGridN];
    constexpr bool kDownQ2u = (TD == 10 && R97_SUB8);
    __shared__ short2 sh_q2u[kDownQ2u ? LNT * 16 : 1];
    extern __shared__ __align__(16) int sh_raw[];   // LDS_NT entries x hb blocks of q8_1 (16-byte aligned: NV16_SUB8's int4 copy)
    const int n_total = *n_groups;
    if ((int) blockIdx.y >= n_total) return;
    if constexpr (!SKIP_HOT) {
        const int g0 = (int) blockIdx.y;
        if (grp_start[g0] >= grp_start[g0 + 1]) return;
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (TD == 16) {
        stage_iq2_split<256>(sgrid, iq2xxs_grid, tid, 256);
    } else if constexpr (TD == 17) {
        stage_iq2_split<512>(sgrid, iq2xs_grid, tid, 256);
    } else if constexpr (TD == 22) {
        stage_iq2_split<1024>(sgrid, iq2s_grid, tid, 256);
    } else if constexpr (TD == 18) {
        sgrid[tid] = iq3xxs_grid[tid];
#if !STRATA_IQ_W32
        stage_iq3xxs_masks(sgrid, tid, 256);
#endif
    } else if constexpr (TD == 21) {
        for (int i = tid; i < 512; i += NT) sgrid[i] = iq3s_grid[i];
#if !STRATA_IQ_W32
        if (tid < 256) {
            sgrid[512 + tid] = (uint32_t) nib_mask((uint32_t) tid);
            sgrid[768 + tid] = (uint32_t) nib_mask((uint32_t) tid >> 4);
        }
#endif
    }
    constexpr int fixed_ff = 512;
    const int nb = FIXED_IQ ? fixed_ff / F::qk : (int) (L.n_ff / F::qk);
    const int hb = FIXED_IQ ? fixed_ff / 32 : (int) (L.n_ff / 32);
    const int n_items = nb * F::ipb;
    const int nrow = FIXED_IQ ? 2048 : (int) L.n_embd;
    const block_q8_1* sh = (const block_q8_1*) sh_raw;
    constexpr bool kDownSplit = kSplit<TD> || (TD == 7);
    constexpr bool kCanSub8 = kDownSplit && (TD != 8);
    constexpr bool kCanSub16 = kSplit<TD> && (TD != 40 && TD != 42 && TD != 20);
#if defined(__HIPCC__)
    constexpr bool kSub16Prefetch = true;    // measured on gfx1031
#else
    constexpr bool kSub16Prefetch = false;   // not measured on NVIDIA, where it adds registers (sm_86: 73 -> 82 to 78 -> 97)
#endif
    const bool use_sub8 = NT == 256 && kCanSub8 && (n_items == 40 || n_items == 20 || n_items == 24 ||
                                     (NV16_SUB8 && (TD == 40 || kStageSplit) && n_items == 16) ||
                                     (R97_SUB8 && (TD == 10 || TD == 11 || TD == 21 || TD == 23 || TD == 42) && n_items == 16));
    const bool use_sub16 = (FIXED_IQ || NT == 256) && kCanSub16 && !use_sub8 &&
                           (n_items == 80 || n_items == 16 || n_items == 48 || (HALO_SUB512 && (n_items == 32 || n_items == 64)));
    for (int ci = (int) blockIdx.y; ci < n_total; ci += (int) gridDim.y) {
    const int g = (SKIP_HOT && cold_idx != nullptr) ? cold_idx[ci] : ci;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if constexpr (MAX_CNT < 99999) { if (e0 >= e1 || (e1 - e0) > MAX_CNT) continue; }
    else if (e0 >= e1) { if constexpr (SKIP_HOT) continue; else return; }
    if constexpr (SKIP_HOT) { if (cold_idx == nullptr && e1 - e0 > 8) continue; }
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    if (blob == nullptr) {
        iq_record_null_expert();
        iq_zero_down_rows(out, ent_dst, nrow, (int) blockIdx.x * LDS_RB, LDS_RB, e0, e1, tid, NT);
        continue;
    }
    const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210
    // The sub8 pass reads two consecutive sets of 16 rows; the warp pass reads one.
    auto hint = [&](int p) {
        if constexpr (TD == 20 || TD == 42) {
            const int row = blockIdx.x * LDS_RB + 16 * p;
            if (p >= LDS_RB / 16 || row + 16 > nrow) return;
            const auto* first = blob + L.down_off + (size_t) row * L.d_row;
            for (size_t byte = tid * 128; byte < 16 * L.d_row; byte += NT * 128)
                asm volatile("prefetch.global.L1 [%0];" :: "l"(first + byte));
        }
    };
    hint(0);
    if (use_sub8) hint(1);
#endif
    for (int c0 = e0; c0 < e1; c0 += LNT) {
        const int cn = min(LNT, e1 - c0);
        __syncthreads();
        {
            const int* src = (const int*) (hq + (size_t) c0 * hb);   // the chunk's entries are contiguous
            const int words = cn * hb * 9;
            if constexpr (NV16_SUB8 && kStageSplit) {   // (NVFP4's NV16_SUB8 keeps its word copy)
                // 16-byte copies where both ends allow them (sh_raw is declared 16-byte aligned; the source is checked)
                if ((words & 3) == 0 && ((uintptr_t) src & 15u) == 0 && ((uintptr_t) sh_raw & 15u) == 0) {
                    const int4* src4 = (const int4*) src;
                    int4* dst4 = (int4*) sh_raw;
                    for (int i = tid; i < (words >> 2); i += NT) dst4[i] = src4[i];
                } else {
                    for (int i = tid; i < words; i += NT) sh_raw[i] = src[i];
                }
            } else {
                for (int i = tid; i < words; i += NT) sh_raw[i] = src[i];
            }
        }
        if constexpr (kDownQ2u) {
            if (hb <= 16) {
                for (int b = tid; b < cn * hb; b += NT) {
                    const int* u = (const int*) (hq + (size_t) c0 * hb + b)->qs;
                    int u0 = 0, u1 = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        u0 = ggml_cuda_dp4a(0x01010101, u[k], u0);
                        u1 = ggml_cuda_dp4a(0x01010101, u[k + 4], u1);
                    }
                    sh_q2u[b] = make_short2((short) u0, (short) u1);
                }
            }
        }
        __syncthreads();
        const short2* q2u_ptr = (kDownQ2u && hb <= 16) ? sh_q2u : nullptr;
        if constexpr (kCanSub8) if (use_sub8) {
            // 8-lane sub-warp (4 rows/warp = 32 rows/block in 2 passes of 32 = 64 rows), 100% active lanes + hoisted load!
            const int sub_row = (tid >> 3);   // 0..31 within block
            const int slane = tid & 7;        // 0..7 within sub-warp
            for (int p = 0; p < 2; ++p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210
                if (c0 == e0 && p == 0) { hint(2); hint(3); }
#endif
                const int r = blockIdx.x * LDS_RB + p * 32 + sub_row;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                auto pass8 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s[NTC];
                    if constexpr (NV16_SUB8 && kStageSplit) {   // the IQ down rows of iq_sub64_on (n_ff 512: 16 items)
                        if (n_items == 16) {
                            int off[NTC];
#pragma unroll
                            for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                            row_dot_20_sub8<TD, NTC, true, 16, kStageSplit>(w, sh, off, NTC, slane, s, nullptr, sgrid);
                            if (slane == 0) {
#pragma unroll
                                for (int j = 0; j < NTC; ++j)
                                    out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = s[j];
                            }
                            return;
                        }
                    }
                    if constexpr (kSplit<TD> && (TD == 20)) {
                        if (n_items == 40) {
                            int off[NTC];
#pragma unroll
                            for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                            row_dot_40_sub8<TD, NTC, true, kStageSplit>(w, sh, off, NTC, slane, s, sgrid);
                            if (slane == 0) {
#pragma unroll
                                for (int j = 0; j < NTC; ++j)
                                    out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = s[j];
                            }
                            return;
                        }
                    }
                    if constexpr (kSplit<TD> && (TD == 40 || TD == 42 || (R97_SUB8 && (TD == 10 || TD == 11 || TD == 23)))) {
                        if (n_items == 20 || (((NV16_SUB8 && TD == 40) || (R97_SUB8 && (TD == 10 || TD == 11 || TD == 23 || TD == 42))) && n_items == 16)) {
                            int off[NTC];
#pragma unroll
                            for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                            if constexpr ((NV16_SUB8 && TD == 40) || (R97_SUB8 && (TD == 10 || TD == 11 || TD == 23 || TD == 42))) {
                                if (n_items == 16) row_dot_20_sub8<TD, NTC, true, 16, kLoadFast>(w, sh, off, NTC, slane, s, q2u_ptr);
                                else row_dot_20_sub8<TD, NTC, true, 20, kLoadFast>(w, sh, off, NTC, slane, s, q2u_ptr);
                            } else {
                                row_dot_20_sub8<TD, NTC, true, 20, kLoadFast>(w, sh, off, NTC, slane, s, q2u_ptr);
                            }
                            if (slane == 0) {
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    float v = s[j];
                                    if constexpr (TD == 40) v *= sd;
                                    out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                                }
                            }
                            return;
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                    for (int k = slane; k < n_items; k += 8) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        if constexpr (kSplit<TD>) {
                            const auto rw = Split<TD>::template load<kLoadFast>(w, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                s[j] += Split<TD>::apply(rw, xk, iqs);
                            }
                        } else if constexpr (TD == 7) {
                            const auto rw = S27<7>::load(w, kbx, iqs);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                s[j] += S27<7>::apply(rw, xk, iqs);
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        float v = subwarp_sum<8>(s[j]);
                        if (slane == 0) {
                            if constexpr (TD == 40) v *= sd;
                            out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                        }
                    }
                };
                if constexpr (LNT == 16) {
                    switch (cn) {
                        case 1:  pass8(std::integral_constant<int, 1>{});  break;
                        case 2:  pass8(std::integral_constant<int, 2>{});  break;
                        case 3:  pass8(std::integral_constant<int, 3>{});  break;
                        case 4:  pass8(std::integral_constant<int, 4>{});  break;
                        case 5:  pass8(std::integral_constant<int, 5>{});  break;
                        case 6:  pass8(std::integral_constant<int, 6>{});  break;
                        case 7:  pass8(std::integral_constant<int, 7>{});  break;
                        case 8:  pass8(std::integral_constant<int, 8>{});  break;
                        case 9:  pass8(std::integral_constant<int, 9>{});  break;
                        case 10: pass8(std::integral_constant<int, 10>{}); break;
                        case 11: pass8(std::integral_constant<int, 11>{}); break;
                        case 12: pass8(std::integral_constant<int, 12>{}); break;
                        case 13: pass8(std::integral_constant<int, 13>{}); break;
                        case 14: pass8(std::integral_constant<int, 14>{}); break;
                        case 15: pass8(std::integral_constant<int, 15>{}); break;
                        default: pass8(std::integral_constant<int, 16>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass8(std::integral_constant<int, 1>{}); break;
                        case 2: pass8(std::integral_constant<int, 2>{}); break;
                        case 3: pass8(std::integral_constant<int, 3>{}); break;
                        default: pass8(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
            continue;
        }
        if constexpr (kSub16Prefetch && kCanSub16 && (TD == 10 || TD == 11)) if (use_sub16 && n_items == 16) {
            // A 16-item row (Q2_K / Q3_K down of an n_ff 512 expert) is one item per lane, so the 4 passes below
            // were 4 serialized DRAM round trips.  Load all 4 passes' items first, then the same per-row arithmetic
            // (0 + apply, subwarp_sum<16>, one write per row): bitwise the same outputs.
            const int sub_row = tid >> 4, t16 = tid & 15;
            const int kbx = t16 / F::ipb, iqs = F::step * (t16 % F::ipb);
            typename Split<TD>::W rw[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = min((int) blockIdx.x * LDS_RB + p * 16 + sub_row, nrow - 1);
                rw[p] = Split<TD>::template load<kStageSplit>(blob + L.down_off + (size_t) r * L.d_row, kbx, iqs, sgrid);
            }
            auto pass16p = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int r = blockIdx.x * LDS_RB + p * 16 + sub_row;
                    float s[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        s[j] = 0.0f;
                        s[j] += Split<TD>::apply(rw[p], sh + (size_t) j * hb + kbx * (F::qk / 32), iqs);
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float v = subwarp_sum<16>(s[j]);
                        if (t16 == 0 && r < nrow) out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                    }
                }
            };
            if constexpr (LNT == 8) {
                switch (cn) {
                    case 1: pass16p(std::integral_constant<int, 1>{}); break;
                    case 2: pass16p(std::integral_constant<int, 2>{}); break;
                    case 3: pass16p(std::integral_constant<int, 3>{}); break;
                    case 4: pass16p(std::integral_constant<int, 4>{}); break;
                    case 5: pass16p(std::integral_constant<int, 5>{}); break;
                    case 6: pass16p(std::integral_constant<int, 6>{}); break;
                    case 7: pass16p(std::integral_constant<int, 7>{}); break;
                    default: pass16p(std::integral_constant<int, 8>{}); break;
                }
            } else {
                switch (cn) {
                    case 1: pass16p(std::integral_constant<int, 1>{}); break;
                    case 2: pass16p(std::integral_constant<int, 2>{}); break;
                    case 3: pass16p(std::integral_constant<int, 3>{}); break;
                    default: pass16p(std::integral_constant<int, 4>{}); break;
                }
            }
            continue;
        }
        if constexpr (kCanSub16) if (use_sub16) {
            // 16-lane sub-warp (2 rows/warp = 16 rows/pass x 4 passes = 64 rows), 100% active lanes + hoisted load!
            const int sub_row = (tid >> 4);   // 0..15 within block
            const int t16 = tid & 15;         // 0..15 within sub-warp
            for (int pass_index = 0; pass_index < LDS_RB / (NT / 16); ++pass_index) {
                const int r = blockIdx.x * LDS_RB + pass_index * (NT / 16) + sub_row;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                auto pass16 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    if constexpr (kSplit<TD>) {
                        float s[NTC];
                        if constexpr (TD == 8) {
                            if (n_items == 80) {
                                int off[NTC];
#pragma unroll
                                for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                                row_dot_80_sub16<TD, NTC, true, kStageSplit>(w, sh, off, NTC, t16, s, sgrid);
                                if (t16 == 0) {
#pragma unroll
                                    for (int j = 0; j < NTC; ++j)
                                        out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = s[j];
                                }
                                return;
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                        for (int k = t16; k < n_items; k += 16) {
                            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                            const auto rw = Split<TD>::template load<kLoadFast>(w, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                s[j] += Split<TD>::apply(rw, xk, iqs);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            float v = subwarp_sum<16>(s[j]);
                            if (t16 == 0) {
                                if constexpr (TD == 40) v *= sd;
                                out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                            }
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
            continue;
        }
        for (int p = 0; p < LDS_RB / (2 * kWarps); ++p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210
            if (c0 == e0) hint(p + 1);
#endif
            const int r0 = blockIdx.x * LDS_RB + p * (2 * kWarps) + warp, r1 = r0 + kWarps;
            if (r0 >= nrow) break;
            const bool two = r1 < nrow;
            const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
            const uint8_t* w1 = blob + L.down_off + (size_t) (two ? r1 : r0) * L.d_row;
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    if constexpr (kSplit<TD>) {
                        const auto rw0 = Split<TD>::template load<kLoadFast>(w0, kbx, iqs, sgrid);
                        const auto rw1 = Split<TD>::template load<kLoadFast>(w1, kbx, iqs, sgrid);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                            s0[j] += Split<TD>::apply(rw0, xk, iqs);
                            s1[j] += Split<TD>::apply(rw1, xk, iqs);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                            const float a = F::dot(w0, xk, kbx, iqs);
                            const float b = F::dot(w1, xk, kbx, iqs);
                            s0[j] += a;
                            s1[j] += b;
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]) * sd, b = warp_sum(s1[j]) * sd;
                    if (lane == 0) {
                        out[(size_t) ent_dst[c0 + j] * L.n_embd + r0] = a;
                        if (two) out[(size_t) ent_dst[c0 + j] * L.n_embd + r1] = b;
                    }
                }
            };
            switch (cn) {
                case 1: pass(std::integral_constant<int, 1>{}); break;
                case 2: pass(std::integral_constant<int, 2>{}); break;
                case 3: pass(std::integral_constant<int, 3>{}); break;
                default: pass(std::integral_constant<int, 4>{}); break;
            }
        }
    }
    if constexpr (!SKIP_HOT) break;
    }
}

// ---- 8: mode 7's gate/up with SwiGLU and the q8_1 quantization in the epilogue.  A block takes h rows
// [r0, r0 + 32): gate rows r0.. and up rows r0.. (64 weight rows, the same per-(row, entry) sums as mode 7), so
// one 32-lane warp per entry holds exactly one q8_1 block of h and runs quantize_q8_1_kernel's own code on it -
// bitwise the separate kernels' hq, two launches fewer per call.
// Hoists Split<TG>::load outside the per-entry loop (j = 0..NTC-1) so multi-token verify hits decode weights ONCE
// instead of NTC times, and supports all Unsloth K-quants, Q8_0, IQ*, Q2_0, and NVFP4 with exact tail scales.
// STRATA_GU_NT512: native_gu_fused_kernel and native_down_lds_kernel with 16 warps a block (512 threads) for the K-quant / Q8_0 experts of an n_embd 2048 model (Qwen4-35B-A3B's Unsloth GGUFs):
// the same per-row arithmetic, so the logits are bit-identical; 1 = on, 0 = off, unset = on for compute capability 12.0 and 8.9 (decode, interleaved A/B, 5 pairs each, 5/5 faster: RTX 5090 UD-Q4_K_XL +4.6 %,
// UD-Q6_K_XL +8.4 %; RTX 4090 +1.9 % / +6.1 %), off elsewhere (the other cards are not measured).  Decided per card (the card the calling thread is on).
bool gu_nt512() {
    static const int env = [] { const char* v = std::getenv("STRATA_GU_NT512"); return v == nullptr || v[0] == '\0' ? -1 : (v[0] != '0' ? 1 : 0); }();
    if (env >= 0) return env == 1;
#if defined(__HIPCC__)
    if (strata::core::kqp_amd_dec()) return false;
#endif
    static int per_dev[64];   // 0 unknown, 1 off, 2 on
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        per_dev[dev] = (major == 12 && minor == 0) || (major == 8 && minor == 9) ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

[[maybe_unused]] static bool kqp_sm120_dev() {
#if !defined(__HIPCC__)
    static std::atomic<int> per_dev[64]{};   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = per_dev[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        int maj = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj >= 12;
        if (!ok) (void) cudaGetLastError();
        cur = ok ? 2 : 1;
        per_dev[dev].store(cur, std::memory_order_release);
    }
    return cur == 2;
#else
    return false;
#endif
}

__device__ __forceinline__ float rdna23_swiglu_prod(float gg, float uu) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
    return (gg / (1.0f + __expf(-gg))) * uu;
#else
    return __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
#endif
}

