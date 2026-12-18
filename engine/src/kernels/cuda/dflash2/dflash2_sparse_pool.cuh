// dflash2: the 128K QSA-Sparse drafter KV pool and Eagle-3 feature adapter banner section - its own anonymous namespace with the strided/pool/sparse/eagle kernels (moves wholesale; the inner AMD guard 4118-4375 stays inside).

#pragma once

// ============================================================================
// R9700 Addition 1: 128K QSA-Sparse Drafter KV Pool & Eagle-3 Feature Adapter
// ============================================================================
namespace {

__global__ void tap_rows_strided_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t out_stride,
                                        int64_t n, int hc, int stride) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    const int64_t src_r = (int64_t) r * (int64_t) stride;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[((size_t) src_r * hc + c) * n + i];
    out[(size_t) r * out_stride + i] = s / (float) hc;
}

__global__ void iota_pos_strided_kernel(int32_t* __restrict__ pos, int32_t* __restrict__ slot_ids,
                                        int32_t pos0, int stride, int32_t slot0, int pool_cap, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    pos[i] = pos0 + i * stride;
    if (slot_ids != nullptr) slot_ids[i] = (slot0 + i) % pool_cap;
}

__global__ void kv_pool_write_bf16_kernel(const float* __restrict__ kin, const float* __restrict__ vin,
                                          const float* __restrict__ gk, const int32_t* __restrict__ pos,
                                          const int32_t* __restrict__ slot_ids, const float* __restrict__ table,
                                          uint16_t* __restrict__ kpool, uint16_t* __restrict__ vpool, int pool_cap,
                                          int heads, float eps, int32_t* __restrict__ pos_to_slot, int pos_map_cap) {
#if STRATA_DF2_TC_SM80 || STRATA_DF2_WMMA_GFX12
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float gval = gk[d];
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    y[d] = v;
    __syncthreads();
    (void) table;
    const int slot = slot_ids[r];
    if (slot < 0 || slot >= pool_cap) return;
    const size_t at = ((size_t) h * pool_cap + slot) * HD + d;
    // Store PRE-ROPE RMSNorm'd K so SelfExtend virtual RoPE rotates into in-distribution [0..2047] window!
    const float kval = v;
    const float vval = vin[((size_t) r * heads + h) * HD + d];
#if STRATA_DF2_TC_SM80
    const __nv_bfloat16 kb = __float2bfloat16_rn(kval);
    const __nv_bfloat16 vb = __float2bfloat16_rn(vval);
    uint16_t ku, vu;
    memcpy(&ku, &kb, 2);
    memcpy(&vu, &vb, 2);
#else
    const uint16_t ku = df2_f32_to_bf16_rn_hip(kval);
    const uint16_t vu = df2_f32_to_bf16_rn_hip(vval);
#endif
    kpool[at] = ku;
    vpool[at] = vu;
    if (pos_to_slot != nullptr && h == 0 && d == 0) {
        const int32_t p = pos[r];
        if (p >= 0 && p < pos_map_cap) pos_to_slot[p] = slot;
    }
#else
    (void) kin; (void) vin; (void) gk; (void) pos; (void) slot_ids; (void) table;
    (void) kpool; (void) vpool; (void) pool_cap; (void) heads; (void) eps; (void) pos_to_slot; (void) pos_map_cap;
#endif
}

__global__ void kv_ring_bf16_dual_kernel(const float* __restrict__ kin, const float* __restrict__ vin,
                                         const float* __restrict__ gk, const int32_t* __restrict__ pos,
                                         const float* __restrict__ table,
                                         uint16_t* __restrict__ kring, uint16_t* __restrict__ vring, int ring_slots,
                                         uint16_t* __restrict__ kpool, uint16_t* __restrict__ vpool, int pool_cap,
                                         const int32_t* __restrict__ long_slot0,
                                         int32_t* __restrict__ pos_to_slot, int pos_map_cap,
                                         int heads, float eps, int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr) {
#if STRATA_DF2_TC_SM80 || STRATA_DF2_WMMA_GFX12
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ float red[4];
    __shared__ float y[HD];
    const float gval = gk[d];
    const float x = kin[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int32_t p = pos[r];
    const int rslot = (int) (p % ring_slots);
    const size_t rat = ((size_t) h * ring_slots + rslot) * HD + d;
    const float kval = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    const float vval = vin[((size_t) r * heads + h) * HD + d];
#if STRATA_DF2_TC_SM80
    const __nv_bfloat16 kb = __float2bfloat16_rn(kval);
    const __nv_bfloat16 kbp = __float2bfloat16_rn(v);
    const __nv_bfloat16 vb = __float2bfloat16_rn(vval);
    uint16_t ku, ku_pre, vu;
    memcpy(&ku, &kb, 2);
    memcpy(&ku_pre, &kbp, 2);
    memcpy(&vu, &vb, 2);
#else
    const uint16_t ku = df2_f32_to_bf16_rn_hip(kval);
    const uint16_t ku_pre = df2_f32_to_bf16_rn_hip(v);
    const uint16_t vu = df2_f32_to_bf16_rn_hip(vval);
#endif
    kring[rat] = ku;
    vring[rat] = vu;
    if (tag != nullptr && h == 0 && d == 0) tag[rslot] = ((int64_t) *epoch_ptr << 32) | (int64_t) p;
    if (kpool != nullptr && vpool != nullptr && pool_cap > 0 && long_slot0 != nullptr) {
        const int32_t ls0 = *long_slot0;
        if (ls0 >= 0) {
            const int lslot = (ls0 + r) % pool_cap;
            const size_t lat = ((size_t) h * pool_cap + lslot) * HD + d;
            kpool[lat] = ku_pre;
            vpool[lat] = vu;
            if (pos_to_slot != nullptr && h == 0 && d == 0 && p >= 0 && p < pos_map_cap) {
                pos_to_slot[p] = lslot;
            }
        }
    }
#else
    (void) kin; (void) vin; (void) gk; (void) pos; (void) table; (void) kring; (void) vring; (void) ring_slots;
    (void) kpool; (void) vpool; (void) pool_cap; (void) long_slot0; (void) pos_to_slot; (void) pos_map_cap;
    (void) heads; (void) eps; (void) tag; (void) epoch_ptr;
#endif
}

__device__ __forceinline__ int32_t df2_lookup_long_slot(const int32_t* __restrict__ pos_to_slot, int pos_map_cap,
                                                        int32_t p, int local_lo, int stride) {
    if (p < 0 || p >= local_lo || p >= pos_map_cap) return -1;
    int32_t sl = pos_to_slot[p];
    if (sl >= 0) return sl;
    if (stride > 1) {
        const int32_t pl = (p / stride) * stride;
        if (pl >= 0 && pl < local_lo && pl < pos_map_cap) {
            sl = pos_to_slot[pl];
            if (sl >= 0) return sl;
        }
        if (pl + stride < local_lo && pl + stride < pos_map_cap) {
            sl = pos_to_slot[pl + stride];
            if (sl >= 0) return sl;
        }
    }
    return -1;
}

__global__ void __launch_bounds__(256) build_sparse_slots_kernel(
    const int32_t* __restrict__ qsa_sel_row, int sel_cap,
    const int32_t* __restrict__ pos_to_slot, int pos_map_cap,
    const int32_t* __restrict__ anchor_pos, int local_keep, int max_long, int stride,
    int32_t* __restrict__ out_slots, int32_t* __restrict__ out_nlong) {
    __shared__ int32_t mapped[2064];
    const int tid = threadIdx.x;
    const int s = *anchor_pos;
    const int local_lo = (s > local_keep) ? (s - local_keep) : 0;
    const int cap_clamped = (sel_cap > 2064) ? 2064 : sel_cap;
    const int max_clamped = (max_long > 1024) ? 1024 : max_long;

    if (local_lo <= 0 || max_clamped <= 0) {
        if (tid == 0) *out_nlong = 0;
        return;
    }

    // Parallel lookup of QSA layer-39 selected positions -> long pool slots
    if (qsa_sel_row != nullptr && cap_clamped > 0) {
        for (int i = tid; i < cap_clamped; i += 256) {
            const int32_t p = qsa_sel_row[i];
            mapped[i] = df2_lookup_long_slot(pos_to_slot, pos_map_cap, p, local_lo, stride);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int cnt = 0;
        int32_t last_sl = -1;
        // 1) Up to 32 prompt-start sink anchors (system/header tokens at pos 0..511)
        const int sink_lim = (local_lo < 512) ? local_lo : 512;
        const int sink_step = (stride > 1) ? stride : 1;
        int sink_max_pos = -1;
        for (int p = 0; p < sink_lim && cnt < 32 && cnt < max_clamped; p += sink_step) {
            const int32_t sl = pos_to_slot[p];
            if (sl >= 0 && sl != last_sl) {
                out_slots[cnt++] = sl;
                last_sl = sl;
                sink_max_pos = p;
            }
        }
        // 2) Deduplicate ALL target QSA layer-39 long-range slots in-place inside mapped[], then cover the ENTIRE
        //    0..128K span (never truncating the second half of the prompt when qsa_sel_row has > max_long hits!).
        if (qsa_sel_row != nullptr && cap_clamped > 0 && cnt < max_clamped) {
            int n_uniq = 0;
            int32_t prev_u = last_sl;
            for (int i = 0; i < cap_clamped; ++i) {
                const int32_t p = qsa_sel_row[i];
                if (p <= sink_max_pos || p >= local_lo) continue;
                const int32_t sl = mapped[i];
                if (sl >= 0 && sl != prev_u) {
                    mapped[n_uniq++] = sl;
                    prev_u = sl;
                }
            }
            const int rem = max_clamped - cnt;
            if (n_uniq <= rem) {
                for (int k = 0; k < n_uniq; ++k) out_slots[cnt++] = mapped[k];
                if (n_uniq > 0) last_sl = mapped[n_uniq - 1];
            } else {
                // Keep full proportional coverage across the entire 128K prompt + prioritize recent long-range tail
                const int n_tail = rem / 2;
                const int n_head = rem - n_tail;
                const int head_avail = n_uniq - n_tail;
                for (int k = 0; k < n_head; ++k) {
                    const int idx = (int) (((int64_t) k * head_avail) / n_head);
                    out_slots[cnt++] = mapped[idx];
                }
                for (int k = head_avail; k < n_uniq && cnt < max_clamped; ++k) {
                    out_slots[cnt++] = mapped[k];
                }
                last_sl = mapped[n_uniq - 1];
            }
        }
        // 3) Global landmark fallback when QSA selection is unavailable or concentrated purely in local window
        if (cnt < 64 && local_lo > sink_max_pos + 64) {
            const int target_fb = (max_clamped < 256) ? max_clamped : 256;
            const int span = local_lo - (sink_max_pos + 1);
            const int want = target_fb - cnt;
            const int step = (span / want > sink_step) ? (span / want) : sink_step;
            for (int p = sink_max_pos + sink_step; p < local_lo && cnt < target_fb; p += step) {
                const int32_t sl = df2_lookup_long_slot(pos_to_slot, pos_map_cap, p, local_lo, stride);
                if (sl >= 0 && sl != last_sl) {
                    out_slots[cnt++] = sl;
                    last_sl = sl;
                }
            }
        }
        *out_nlong = cnt;
    }
}

#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(128) attn_part_wmma_gfx12_sparse_kernel(
    const float* __restrict__ q,
    const uint16_t* __restrict__ kring, const uint16_t* __restrict__ vring,
    const uint16_t* __restrict__ kpool, const uint16_t* __restrict__ vpool, int pool_cap,
    const int32_t* __restrict__ sparse_slots, const int32_t* __restrict__ n_long_ptr, int local_keep,
    const float* __restrict__ kdraft, const float* __restrict__ vdraft, const int32_t* __restrict__ n_draft_kv_ptr,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window, int kv_heads, int groups_per_kv,
    float* __restrict__ part, const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, bool causal) {
#if STRATA_DF2_WMMA_GFX12
    __shared__ __align__(16) _Float16 Qs[32 * AS_H];
    __shared__ __align__(16) union {
        _Float16 Ks[32 * AS_H];
        _Float16 Vt[HD * VS_H];
    } KV;
    __shared__ __align__(16) _Float16 Ps[32 * PS_H];
    __shared__ float Sc[32 * 33];
    __shared__ float m_s[32], l_s[32], corr_s[32];
    __shared__ unsigned char kvalid[32];

    const int qgroup = blockIdx.x, chunk = blockIdx.y, br = blockIdx.z, tid = threadIdx.x;
    if (br > 0) {
        q    += (size_t) br * kDf2Rows * (size_t) (gridDim.x * 4) * HD;
        kblk += (size_t) br * kDf2Rows * (size_t) kv_heads * HD;
        vblk += (size_t) br * kDf2Rows * (size_t) kv_heads * HD;
        part += (size_t) br * (size_t) gridDim.y * (size_t) gridDim.x * 32u * 130u;
    }
    const int kvh = qgroup / groups_per_kv;
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int s = *anchor_pos;
    int n_long = (n_long_ptr != nullptr && kpool != nullptr) ? *n_long_ptr : 0;
    if (n_long < 0) n_long = 0;
    if (n_long > 1024) n_long = 1024;
    const int loc_win = (n_long > 0) ? local_keep : (window - 1);
    const int local_lo = (s - loc_win > 0) ? (s - loc_win) : 0;
    const int n_local = s - local_lo;
    int n_dkv = (n_draft_kv_ptr != nullptr && kdraft != nullptr) ? *n_draft_kv_ptr : 0;
    if (n_dkv < 0) n_dkv = 0;
    if (n_dkv > kDf2Rows) n_dkv = kDf2Rows;
    const int n_ctx_loc = n_long + n_local;
    const int n_ctx_all = n_ctx_loc + n_dkv;
    const int nkeys = n_ctx_all + kDf2Rows;
    const int k_begin = chunk * kDf2Chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * gridDim.x + qgroup) * 32) * 130;
    if (k_begin >= nkeys) return;
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {
        const int a = i / (HD / 4), d4 = i % (HD / 4);
        const int row = a >> 2, g = a & 3;
        const float4 v = *reinterpret_cast<const float4*>(q + ((size_t) row * (gridDim.x * 4) + qgroup * 4 + g) * HD + d4 * 4);
        _Float16 h4[4] = {(_Float16) (v.x * scale), (_Float16) (v.y * scale), (_Float16) (v.z * scale), (_Float16) (v.w * scale)};
        *reinterpret_cast<uint2*>(&Qs[a * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    const int q_tile = (wave >> 1) * 16;
    const int k_tile = (wave & 1) * 16;
    const int d_base = (wave & 1) * 64;
    df2_f8 O[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) O[dt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_end = min(k_begin + kDf2Chunk, nkeys);
    auto pack_f4_h4 = [](float4 f) -> uint2 {
        _Float16 h4[4] = {(_Float16) f.x, (_Float16) f.y, (_Float16) f.z, (_Float16) f.w};
        return *reinterpret_cast<const uint2*>(h4);
    };
    auto unpack_bf4_h4 = [](uint2 b4) -> uint2 {
        _Float16 h4[4] = {
            (_Float16) __uint_as_float(b4.x << 16),
            (_Float16) __uint_as_float(b4.x & 0xFFFF0000u),
            (_Float16) __uint_as_float(b4.y << 16),
            (_Float16) __uint_as_float(b4.y & 0xFFFF0000u)
        };
        return *reinterpret_cast<const uint2*>(h4);
    };
    auto fetch_h4 = [&](int k0, uint2 (&reg)[8], const uint16_t* ring16, const uint16_t* pool16,
                        const float* draft_kv, const float* blk) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = u * 128 + tid;
            const int t = idx >> 5, d4 = idx & 31;
            const int k = k0 + t;
            if (k < n_long) {
                const int sl = (sparse_slots != nullptr) ? sparse_slots[k] : k;
                const size_t off = ((size_t) kvh * pool_cap + sl) * HD + d4 * 4;
                reg[u] = unpack_bf4_h4(*reinterpret_cast<const uint2*>(pool16 + off));
            } else if (k < n_ctx_loc) {
                const int lk = k - n_long;
                const size_t off = ((size_t) kvh * ring_slots + (local_lo + lk) % ring_slots) * HD + d4 * 4;
                reg[u] = unpack_bf4_h4(*reinterpret_cast<const uint2*>(ring16 + off));
            } else if (k < n_ctx_all) {
                reg[u] = pack_f4_h4(*reinterpret_cast<const float4*>(draft_kv + ((size_t) (k - n_ctx_loc) * kv_heads + kvh) * HD + d4 * 4));
            } else if (k < nkeys) {
                reg[u] = pack_f4_h4(*reinterpret_cast<const float4*>(blk + ((size_t) (k - n_ctx_all) * kv_heads + kvh) * HD + d4 * 4));
            } else {
                reg[u] = make_uint2(0u, 0u);
            }
        }
    };

    uint2 kreg[8], vreg[8];
    fetch_h4(k_begin, kreg, kring, kpool, kdraft, kblk);

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = u * 128 + tid;
            const int t = idx >> 5, d4 = idx & 31;
            *reinterpret_cast<uint2*>(&KV.Ks[t * AS_H + d4 * 4]) = kreg[u];
        }
        if (tid < 32) {
            const int k = k0 + tid;
            if (k >= n_long && k < n_ctx_loc && tag != nullptr) {
                const int lk = k - n_long;
                kvalid[tid] = (tag[(local_lo + lk) % ring_slots] == (ep | (int64_t) (local_lo + lk))) ? 1 : 0;
            } else {
                kvalid[tid] = 1;
            }
        }
        fetch_h4(k0, vreg, vring, vpool, vdraft, vblk);
        __syncthreads();

        df2_f8 sc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int d = 0; d < HD; d += 16) {
            const df2_h8 a = df2_ld_h8(&Qs[(q_tile + l16) * AS_H + d + 8 * hi]);
            const df2_h8 b = df2_ld_h8(&KV.Ks[(k_tile + l16) * AS_H + d + 8 * hi]);
            sc = df2_wmma_f16_g12(a, b, sc);
        }
        const int kt = k_tile + l16;
        const int k_abs = k0 + kt;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int qi = q_tile + 8 * hi + v;
            const int row = qi >> 2;
            bool ok = (k_abs < nkeys);
            if (ok) {
                if (k_abs < n_long) ok = true;
                else if (k_abs < n_ctx_loc) ok = (n_long > 0 || (local_lo + (k_abs - n_long)) > (s + row - window)) && kvalid[kt];
                else if (k_abs < n_ctx_all) ok = true;
                else ok = df2_block_key_visible(causal, row, k_abs - n_ctx_all);
            }
            Sc[qi * 33 + kt] = ok ? sc[v] : -INFINITY;
        }
        __syncthreads();

        {
            const int qi = tid >> 2, sub = tid & 3;
            float vv[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { vv[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, vv[u]); }
            tmax = fmaxf(tmax, s26ts::xmov<1>(tmax));
            tmax = fmaxf(tmax, s26ts::xmov<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = vv[u] == -INFINITY ? 0.0f : __expf(vv[u] - mn);
                ph[u] = (_Float16) p;
                psum += p;
            }
            *reinterpret_cast<uint4*>(&Ps[qi * PS_H + sub * 8]) = *reinterpret_cast<const uint4*>(ph);
            psum += s26ts::xmov<1>(psum);
            psum += s26ts::xmov<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();

#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int idx = u * 128 + tid;
            const int t = idx >> 5, d4 = idx & 31;
            const _Float16* h4 = reinterpret_cast<const _Float16*>(&vreg[u]);
            KV.Vt[(d4 * 4 + 0) * VS_H + t] = h4[0];
            KV.Vt[(d4 * 4 + 1) * VS_H + t] = h4[1];
            KV.Vt[(d4 * 4 + 2) * VS_H + t] = h4[2];
            KV.Vt[(d4 * 4 + 3) * VS_H + t] = h4[3];
        }
        if (k0 + 32 < k_end) fetch_h4(k0 + 32, kreg, kring, kpool, kdraft, kblk);
        __syncthreads();

#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float cr = corr_s[q_tile + 8 * hi + v];
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) O[dt][v] *= cr;
        }
        const df2_h8 pa0 = df2_ld_h8(&Ps[(q_tile + l16) * PS_H + 8 * hi]);
        const df2_h8 pa1 = df2_ld_h8(&Ps[(q_tile + l16) * PS_H + 16 + 8 * hi]);
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const df2_h8 vb0 = df2_ld_h8(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 8 * hi]);
            const df2_h8 vb1 = df2_ld_h8(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 16 + 8 * hi]);
            O[dt] = df2_wmma_f16_g12(pa0, vb0, O[dt]);
            O[dt] = df2_wmma_f16_g12(pa1, vb1, O[dt]);
        }
    }
    __syncthreads();
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int col = d_base + dt * 16 + l16;
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int qi = q_tile + 8 * hi + v;
            pbase[(size_t) qi * 130 + 2 + col] = O[dt][v];
        }
    }
#else
    (void) q; (void) kring; (void) vring; (void) kpool; (void) vpool; (void) pool_cap;
    (void) sparse_slots; (void) n_long_ptr; (void) local_keep; (void) kdraft; (void) vdraft; (void) n_draft_kv_ptr;
    (void) kblk; (void) vblk; (void) anchor_pos; (void) ring_slots; (void) window; (void) kv_heads;
    (void) groups_per_kv; (void) part; (void) tag; (void) epoch_ptr; (void) causal;
    __builtin_trap();
#endif
}

__global__ void attn_merge_sparse_kernel(const float* __restrict__ part, const int32_t* __restrict__ anchor_pos,
                                         const int32_t* __restrict__ n_long_ptr, int local_keep,
                                         const int32_t* __restrict__ n_draft_kv_ptr, int window,
                                         int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int a = blockIdx.x, br = blockIdx.y;
    if (br > 0) part += (size_t) br * (size_t) kDf2MaxChunks * (size_t) gridDim.x * 130u;
    const int qgroup = a >> 5, qi = a & 31, d = threadIdx.x;
    const int s = *anchor_pos;
    int n_long = (n_long_ptr != nullptr) ? *n_long_ptr : 0;
    if (n_long < 0) n_long = 0;
    if (n_long > 1024) n_long = 1024;
    const int loc_win = (n_long > 0) ? local_keep : (window - 1);
    const int local_lo = (s - loc_win > 0) ? (s - loc_win) : 0;
    int n_dkv = (n_draft_kv_ptr != nullptr) ? *n_draft_kv_ptr : 0;
    if (n_dkv < 0) n_dkv = 0;
    if (n_dkv > kDf2Rows) n_dkv = kDf2Rows;
    const int nkeys = n_long + (s - local_lo) + n_dkv + kDf2Rows;
    int nchunks = (nkeys + kDf2Chunk - 1) / kDf2Chunk;
    if (nchunks > kDf2MaxChunks) nchunks = kDf2MaxChunks;
    float M = -INFINITY;
    for (int c = 0; c < nchunks; ++c) M = fmaxf(M, part[((size_t) c * gridDim.x + a) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < nchunks; ++c) {
        const float* p = part + ((size_t) c * gridDim.x + a) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const int row = br * kDf2Rows + (qi >> 2), g = qi & 3;
    const int q_heads = gridDim.x / kDf2Rows;
    quant_block(L > 0.0f ? o / L : 0.0f, (qgroup * 4 + g) * (HD / 32) + (d >> 5), row, q_heads * HD, xq, xd);
}
#endif

struct Df2PoolPtrs {
    const uint16_t* kp[8];
    const uint16_t* vp[8];
};

__global__ void __launch_bounds__(128) gather_rope_sparse_kv_kernel(
    Df2PoolPtrs ptrs, int pool_cap,
    const int32_t* __restrict__ sparse_slots, const int32_t* __restrict__ n_long_ptr,
    const int32_t* __restrict__ anchor_pos, int local_keep, int max_long,
    const double* __restrict__ rope_inv,
    uint16_t* __restrict__ ksparse_all, uint16_t* __restrict__ vsparse_all,
    int kv_heads) {
    const int k = blockIdx.x;
    const int lh = blockIdx.y;
    const int l = lh / kv_heads;
    const int h = lh % kv_heads;
    const int d = threadIdx.x;
    const int n_long = *n_long_ptr;
    if (k >= n_long || k >= max_long) return;
    const int sl = sparse_slots[k];
    if (sl < 0 || sl >= pool_cap) return;

    __shared__ float y[HD];
    const size_t src_off = ((size_t) h * pool_cap + sl) * HD + d;
    const uint16_t kb = ptrs.kp[l][src_off];
    const uint16_t vb = ptrs.vp[l][src_off];
    const float v = __uint_as_float((uint32_t) kb << 16);
    y[d] = v;
    __syncthreads();

    // SelfExtend in-window virtual RoPE position: p_virt in [local_lo - n_long, local_lo - 1]
    // so every block query s+row sees relative distance in [local_keep+1, 2047] subset [0, 2047]!
    const int s = *anchor_pos;
    const int local_lo = (s > local_keep) ? (s - local_keep) : 0;
    const int p_virt = local_lo - (n_long - k);
    const int i = d & 63;
    const double ang = (double) p_virt * rope_inv[i];
    const float c = (float) cos(ang);
    const float sn = (float) sin(ang);
    const float kval = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
#if STRATA_DF2_TC_SM80
    const __nv_bfloat16 kro = __float2bfloat16_rn(kval);
    uint16_t ku;
    memcpy(&ku, &kro, 2);
#elif STRATA_DF2_WMMA_GFX12
    const uint16_t ku = df2_f32_to_bf16_rn_hip(kval);
#else
    const uint16_t ku = (uint16_t) (__float_as_uint(kval) >> 16);
#endif
    const size_t dst_off = (((size_t) l * kv_heads + h) * max_long + k) * HD + d;
    ksparse_all[dst_off] = ku;
    vsparse_all[dst_off] = vb;
}

__global__ void eagle_gather_quant_kernel(const float* __restrict__ fn, const int32_t* __restrict__ src_row0_ptr,
                                          const int32_t* __restrict__ n_prefix_ptr, int N,
                                          int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), r = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= N) return;
    const int n_pref = *n_prefix_ptr;
    const int src_r = *src_row0_ptr + r;
    const float v = (r < n_pref && src_r >= 0 && src_r < kDf2Rows) ? fn[(size_t) src_r * N + blk * 32 + lane] : 0.0f;
    quant_block(v, blk, r, N, xq, xd);
}

__global__ void eagle_inject_kernel(float* __restrict__ h, const float* __restrict__ feat,
                                    const int32_t* __restrict__ n_prefix_ptr, int N) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= N || r >= *n_prefix_ptr) return;
    h[(size_t) r * N + c] += feat[(size_t) r * N + c];
}

}  // namespace
