// mmvq: native_mmvq_variants_ld_cs.cuh - ld_cs_s32/s8 helpers

#pragma once

#if !defined(__HIPCC__)
__device__ __forceinline__ int ld_cs_s32(const void* p) {
    int r;
    asm("ld.global.cs.s32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ int ld_cs_s8(const void* p) {
    int r;
    asm("ld.global.cs.s8 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ int ld_cs_u16(const void* p) {
    int r;
    asm("ld.global.cs.u16 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ uint2 ld_cs_u2(const void* p) {
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// 1-warp-per-row packed Q6_K interleaved kernel (H2 2-block hoist + ld.global.cs streaming weight loads):
// 0 __syncthreads, 0 shared memory, 100% coalesced 128B ql / 64B qh loads, vectorized x_il (NC=2..8) or plain x_q8_1 (NC=1).
// Same 4-lane virtual-warp accumulation tree ((acc[0]+acc[1])+acc[2])+acc[3] + warp_sum -> bitwise identical to IlQ6K and
// native_q6_k_mmvq_kernel. Measured 224-231.5 GB/s across T=1..6 on GB10 (sm_121).
template<int NC>
__launch_bounds__(4 * WARP, 4)
__global__ void native_q6_k_packed_w1_il_kernel(const int* __restrict__ ql, const int* __restrict__ qh,
                                                const int8_t* __restrict__ sc, const half* __restrict__ dpl,
                                                const int* __restrict__ xq, const float* __restrict__ xd,
                                                float* __restrict__ y, int n_in, int n_out) {
    const int lane = int(threadIdx.x) & (WARP - 1);
    const int row = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    if (row >= n_out) return;
    const auto x = q8_1_cols<NC, false>(xq, xd, n_in / Q8K);
    const int bpr = n_in / 256;
    const std::size_t blk0 = std::size_t(row) * std::size_t(bpr);
    const int scale_offset = 8 * (lane / 16) + (lane % 16) / 4;
    const int qh_word = 8 * (lane / 16) + lane % 8;
    const int vh_shift = 2 * ((lane % 16) / 8);
    const int xb = 4 * (lane / 16) + (lane % 16) / 8;
    const int xp = lane % 8;
    float acc[4][NC];
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[v][c] = 0.0f;
    for (int k0 = 0; k0 < bpr; k0 += 4) {
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            int vl[2], vh[2], sc0[2], sc1[2], du[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int kbx = min(k0 + pair * 2 + q, bpr - 1);
                const std::size_t blk = blk0 + std::size_t(kbx);
                vl[q] = ld_cs_s32(ql + blk * 32 + lane);
                vh[q] = ld_cs_s32(qh + blk * 16 + qh_word) >> vh_shift;
                sc0[q] = ld_cs_s8(sc + blk * 16 + scale_offset);
                sc1[q] = ld_cs_s8(sc + blk * 16 + scale_offset + 4);
                du[q] = ld_cs_u16(dpl + blk);
            }
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int v = pair * 2 + q;
                const int kbx = k0 + v;
                if (kbx < bpr) {
                    const float d = __half2float(__ushort_as_half((unsigned short) du[q]));
                    const int b0 = kbx * 8 + xb;
                    int u0[NC], u1[NC];
                    float d0[NC], d1[NC];
                    x.qat(x.qbase(b0, xp), u0);
                    x.qat(x.qbase(b0 + 2, xp), u1);
                    x.dat(x.dbase(b0), d0);
                    x.dat(x.dbase(b0 + 2), d1);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const int uc[2] = {u0[c], u1[c]};
                        const float dc[2] = {d0[c], d1[c]};
                        acc[v][c] += q6_q8_dot_fast(vl[q], vh[q], uc, sc0[q], sc1[q], d, dc);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float s = ((acc[0][c] + acc[1][c]) + acc[2][c]) + acc[3][c];
        s = warp_sum(s);
        if (lane == 0) y[std::size_t(c) * std::size_t(n_out) + row] = s;
    }
}

bool q6_packed_w1_on() {
    static int per_dev[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev);
        per_dev[dev] = strata::is_sm121(maj, mnr) ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

template<int NC>
void q6_packed_w1_launch(const Q6Packed& w, const int* xq, const float* xd, float* y, cudaStream_t s) {
    const unsigned grid = unsigned((w.n_out + 3) / 4);
    native_q6_k_packed_w1_il_kernel<NC><<<grid, 4 * WARP, 0, s>>>(w.ql, w.qh, w.sc, w.d, xq, xd, y, w.n_in, w.n_out);
}

bool q6_packed_mmvq_il(const void* weights, const void* x_q8_1, const void* x_il, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q6_packed_registry();
    if (registry.empty() || g_q6_bypass || ncols < 1 || ncols > 8 || (ncols > 1 && !g_multi_exact)) return false;
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, ncols, 256);
    validate_pointer(y);
    validate_stream(stream);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ncols == 1) {
        validate_pointer(x_q8_1);
        q6_packed_w1_launch<1>(found->second, static_cast<const int*>(x_q8_1), nullptr, y, s);
        launch_check();
        return true;
    }
    validate_pointer(x_il);
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    switch (ncols) {
        case 2: q6_packed_w1_launch<2>(found->second, parts.bm, parts.d, y, s); break;
        case 3: q6_packed_w1_launch<3>(found->second, parts.bm, parts.d, y, s); break;
        case 4: q6_packed_w1_launch<4>(found->second, parts.bm, parts.d, y, s); break;
        case 5: q6_packed_w1_launch<5>(found->second, parts.bm, parts.d, y, s); break;
        case 6: q6_packed_w1_launch<6>(found->second, parts.bm, parts.d, y, s); break;
        case 7: q6_packed_w1_launch<7>(found->second, parts.bm, parts.d, y, s); break;
        case 8: q6_packed_w1_launch<8>(found->second, parts.bm, parts.d, y, s); break;
        default: return false;
    }
    launch_check();
    return true;
}

// ============================ STRATA_Q45_PACKED=1: planar Q4_K / Q5_K decode layout ============================
// Planar per-block layout (exact same byte count as GGUF: 144 B/block Q4_K, 176 B/block Q5_K, each plane 256-byte
// aligned):
//   qs_u2: [nb_total][16] uint2, indexed by l16 = lane & 15 -> 16 consecutive lanes read 128 contiguous bytes via
//          ld.global.cs.v2.u32 (100% coalesced).
//   qh   : [nb_total][8] uint32_t (Q5_K only; nullptr for Q4_K).
//   sc   : [nb_total][3] uint32_t (12-byte scales).
//   dm   : [nb_total] uint32_t (half2 dm).
// 1-warp-per-row kernel with 4 virtual warps (acc[4][NC], ((acc[0]+acc[1])+acc[2])+acc[3] + warp_sum) and H2 2-block
// hoist -> bitwise identical to native_q4_k_mmvq_kernel / native_q5_k_mmvq_kernel / native_mmvq_multi_kernel / IlQ4K / IlQ5K.
struct Q45Packed {
    int type;
    const uint2* qs;
    const uint32_t* qh;
    const uint32_t* sc;
    const uint32_t* dm;
    int n_in, n_out;
};
std::unordered_map<const void*, Q45Packed>& q45_packed_registry() {
    static std::unordered_map<const void*, Q45Packed> registry;
    return registry;
}

template<bool IS_Q5, int NC, bool PLAIN_X>
__launch_bounds__(4 * WARP, 4)
__global__ void native_q45_k_packed_w1_il_kernel(const uint2* __restrict__ qs, const uint32_t* __restrict__ qh,
                                                 const uint32_t* __restrict__ sc, const uint32_t* __restrict__ dm,
                                                 const void* __restrict__ xq_or_plain, const float* __restrict__ xd,
                                                 float* __restrict__ y, int n_in, int n_out) {
    const int lane = int(threadIdx.x) & (WARP - 1);
    const int row = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    if (row >= n_out) return;
    const int bpr = n_in / 256;
    const int x_stride = n_in / Q8K;
    const std::size_t blk0 = std::size_t(row) * std::size_t(bpr);
    const int l16 = lane & 15;
    const int half_w = lane >> 4;        // 0 or 1
    const int bq8_off = 2 * (l16 >> 2);  // 0, 2, 4, 6
    const int qp = l16 & 3;              // 0..3
    const int j = bq8_off >> 1;          // 0..3
    const uint32_t hi_mask = uint32_t(-int32_t(j >= 2));

    float acc[4][NC];
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[v][c] = 0.0f;

    const auto x_il_acc = q8_1_cols<NC, false>(PLAIN_X ? nullptr : static_cast<const int*>(xq_or_plain), xd, x_stride);
    const auto* x_plain = static_cast<const Q81Block*>(xq_or_plain);

    for (int k0 = 0; k0 < bpr; k0 += 8) {
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            uint2 vl[2];
            int vh0[2], vh1[2];
            uint32_t w0[2], w1[2], w2[2], dmi[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int v = pair * 2 + q;
                const int kbx = min(k0 + 2 * v + half_w, bpr - 1);
                const std::size_t blk = blk0 + std::size_t(kbx);
                vl[q] = ld_cs_u2(qs + blk * 16 + l16);
                if constexpr (IS_Q5) {
                    vh0[q] = int(ld_cs_s32(qh + blk * 8 + qp)) >> bq8_off;
                    vh1[q] = int(ld_cs_s32(qh + blk * 8 + qp + 4)) >> bq8_off;
                }
                w0[q] = uint32_t(ld_cs_s32(sc + blk * 3 + 0));
                w1[q] = uint32_t(ld_cs_s32(sc + blk * 3 + 1));
                w2[q] = uint32_t(ld_cs_s32(sc + blk * 3 + 2));
                dmi[q] = uint32_t(ld_cs_s32(dm + blk));
            }
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int v = pair * 2 + q;
                const int kbx = k0 + 2 * v + half_w;
                if (kbx < bpr) {
                    const uint32_t s0 = (j & 1) ? (w0[q] >> 16) : (w0[q] & 0xFFFFu);
                    const uint32_t s2 = (j & 1) ? (w1[q] >> 16) : (w1[q] & 0xFFFFu);
                    const uint32_t s4 = (j & 1) ? (w2[q] >> 16) : (w2[q] & 0xFFFFu);
                    uint16_t aux[2];
                    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi_mask) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi_mask));
                    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi_mask) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi_mask));
                    const uint8_t* scb = reinterpret_cast<const uint8_t*>(aux);
                    half2 hdm;
                    std::memcpy(&hdm, &dmi[q], 4);
                    const int v_arr[2] = {int(vl[q].x), int(vl[q].y)};
                    const int vh_arr[2] = {IS_Q5 ? vh0[q] : 0, IS_Q5 ? vh1[q] : 0};
                    const int kby = kbx * 8 + bq8_off;
                    if constexpr (PLAIN_X) {
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            int uc[4];
                            float dc[2];
#pragma unroll
                            for (int i = 0; i < 2; ++i) {
                                const Q81Block* xb = x_plain + std::size_t(c) * std::size_t(x_stride) + kby + i;
                                dc[i] = __low2float(__ldg(&xb->ds));
                                const int* q8 = reinterpret_cast<const int*>(xb->qs) + qp;
                                uc[2 * i + 0] = __ldg(q8 + 0);
                                uc[2 * i + 1] = __ldg(q8 + 4);
                            }
                            if constexpr (IS_Q5) acc[v][c] += q5_q8_dot_impl(v_arr, vh_arr, uc, scb, scb + 2, hdm, dc);
                            else acc[v][c] += q4_q8_dot_impl(v_arr, uc, scb, scb + 2, hdm, dc);
                        }
                    } else {
                        int u0[2][NC], u1[2][NC];
                        float d8[2][NC];
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            x_il_acc.qat(x_il_acc.qbase(kby + i, qp), u0[i]);
                            x_il_acc.qat(x_il_acc.qbase(kby + i, qp + 4), u1[i]);
                            x_il_acc.dat(x_il_acc.dbase(kby + i), d8[i]);
                        }
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const int uc[4] = {u0[0][c], u1[0][c], u0[1][c], u1[1][c]};
                            const float dc[2] = {d8[0][c], d8[1][c]};
                            if constexpr (IS_Q5) acc[v][c] += q5_q8_dot_impl(v_arr, vh_arr, uc, scb, scb + 2, hdm, dc);
                            else acc[v][c] += q4_q8_dot_impl(v_arr, uc, scb, scb + 2, hdm, dc);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float s = ((acc[0][c] + acc[1][c]) + acc[2][c]) + acc[3][c];
        s = warp_sum(s);
        if (lane == 0) y[std::size_t(c) * std::size_t(n_out) + row] = s;
    }
}

template<bool IS_Q5, int NC, bool PLAIN_X>
void q45_packed_w1_launch(const Q45Packed& w, const void* xq, const float* xd, float* y, cudaStream_t s) {
    const unsigned grid = unsigned((w.n_out + 3) / 4);
    native_q45_k_packed_w1_il_kernel<IS_Q5, NC, PLAIN_X><<<grid, 4 * WARP, 0, s>>>(
        w.qs, w.qh, w.sc, w.dm, xq, xd, y, w.n_in, w.n_out);
}

template<bool IS_Q5>
bool q45_packed_mmvq_dispatch(const void* weights, const void* x_q8_1, const void* x_il, float* y,
                              int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q45_packed_registry();
    if (registry.empty() || ncols < 1 || ncols > 8 || (ncols > 1 && !g_multi_exact)) return false;
    const auto found = registry.find(weights);
    const int want_type = IS_Q5 ? 13 : 12;
    if (found == registry.end() || found->second.type != want_type ||
        found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, ncols, 256);
    validate_pointer(y);
    validate_stream(stream);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ncols == 1 || x_il == nullptr) {
        validate_pointer(x_q8_1);
        switch (ncols) {
            case 1: q45_packed_w1_launch<IS_Q5, 1, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 2: q45_packed_w1_launch<IS_Q5, 2, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 3: q45_packed_w1_launch<IS_Q5, 3, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 4: q45_packed_w1_launch<IS_Q5, 4, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 5: q45_packed_w1_launch<IS_Q5, 5, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 6: q45_packed_w1_launch<IS_Q5, 6, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 7: q45_packed_w1_launch<IS_Q5, 7, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 8: q45_packed_w1_launch<IS_Q5, 8, true>(found->second, x_q8_1, nullptr, y, s); break;
            default: return false;
        }
        launch_check();
        return true;
    }
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    switch (ncols) {
        case 2: q45_packed_w1_launch<IS_Q5, 2, false>(found->second, parts.bm, parts.d, y, s); break;
        case 3: q45_packed_w1_launch<IS_Q5, 3, false>(found->second, parts.bm, parts.d, y, s); break;
        case 4: q45_packed_w1_launch<IS_Q5, 4, false>(found->second, parts.bm, parts.d, y, s); break;
        case 5: q45_packed_w1_launch<IS_Q5, 5, false>(found->second, parts.bm, parts.d, y, s); break;
        case 6: q45_packed_w1_launch<IS_Q5, 6, false>(found->second, parts.bm, parts.d, y, s); break;
        case 7: q45_packed_w1_launch<IS_Q5, 7, false>(found->second, parts.bm, parts.d, y, s); break;
        case 8: q45_packed_w1_launch<IS_Q5, 8, false>(found->second, parts.bm, parts.d, y, s); break;
        default: return false;
    }
    launch_check();
    return true;
}

// Planar IQ4_XS: qs_u4 [nb][8] (128 B/block, 256-B aligned -> 32 lanes read 512 contiguous bytes via ld.global.cs.v4.u32),
// meta_u2 [nb] ({half d, uint16_t scales_h, uint8_t scales_l[4]} = 8 B/block via ld.global.cs.v2.u32).
// Exact 4 virtual warps (step 16 blocks) + warp_sum -> bitwise identical to native_iq4_xs_mmvq_kernel / IQ4XSTraits / IlIQ4XS.
template<int NC, bool PLAIN_X>
__launch_bounds__(4 * WARP, 4)
__global__ void native_iq4_xs_packed_w1_il_kernel(const uint4* __restrict__ qs, const uint2* __restrict__ meta,
                                                  const void* __restrict__ xq_or_plain, const float* __restrict__ xd,
                                                  float* __restrict__ y, int n_in, int n_out) {
    const int lane = int(threadIdx.x) & (WARP - 1);
    const int row = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    if (row >= n_out) return;
    const int bpr = n_in / 256;
    const int x_stride = n_in / Q8K;
    const std::size_t blk0 = std::size_t(row) * std::size_t(bpr);
    const int sb = lane & 7;      // 0..7 (32-elem subblock)
    const int grp = lane >> 3;    // 0..3 (block within 4-block group)

    float acc[4][NC];
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[v][c] = 0.0f;

    const auto x_il_acc = q8_1_cols<NC, true>(PLAIN_X ? nullptr : static_cast<const int*>(xq_or_plain), xd, x_stride);
    const auto* x_plain = static_cast<const Q81Block*>(xq_or_plain);

    for (int k0 = 0; k0 < bpr; k0 += 16) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int kbx = k0 + 4 * v + grp;
            if (kbx < bpr) {
                const std::size_t blk = blk0 + std::size_t(kbx);
                const uint4 qv = ld_cs_u4(qs + blk * 8 + sb);
                const uint2 mv = ld_cs_u2(meta + blk);
                half dh;
                const uint16_t dh_u = uint16_t(mv.x & 0xffffu);
                std::memcpy(&dh, &dh_u, 2);
                const float dw = __half2float(dh);
                const uint32_t sh = mv.x >> 16;
                const int ls = int((mv.y >> (4 * sb)) & 0x0fu) | int(((sh >> (2 * sb)) & 0x03u) << 4);
                const int scale_i = ls - 32;
                const int2 v_arr[4] = {
                    iq4_table_lookup(int(qv.x)),
                    iq4_table_lookup(int(qv.y)),
                    iq4_table_lookup(int(qv.z)),
                    iq4_table_lookup(int(qv.w)),
                };
                const int kby = kbx * 8 + sb;
                if constexpr (PLAIN_X) {
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const Q81Block* xb = x_plain + std::size_t(c) * std::size_t(x_stride) + kby;
                        const int* q8 = reinterpret_cast<const int*>(xb->qs);
                        int sumi = 0;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            sumi = STRATA_DP4A(v_arr[j].x, __ldg(q8 + j), sumi);
                            sumi = STRATA_DP4A(v_arr[j].y, __ldg(q8 + j + 4), sumi);
                        }
                        sumi *= scale_i;
                        acc[v][c] += (dw * __low2float(__ldg(&xb->ds))) * sumi;
                    }
                } else {
                    int sumi[NC];
#pragma unroll
                    for (int c = 0; c < NC; ++c) sumi[c] = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int u0[NC], u1[NC];
                        x_il_acc.u(kby, j, u0);
                        x_il_acc.u(kby, j + 4, u1);
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            sumi[c] = STRATA_DP4A(v_arr[j].x, u0[c], sumi[c]);
                            sumi[c] = STRATA_DP4A(v_arr[j].y, u1[c], sumi[c]);
                        }
                    }
                    float d8[NC];
                    x_il_acc.scales(kby, d8);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        sumi[c] *= scale_i;
                        acc[v][c] += (dw * d8[c]) * sumi[c];
                    }
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float s = ((acc[0][c] + acc[1][c]) + acc[2][c]) + acc[3][c];
        s = warp_sum(s);
        if (lane == 0) y[std::size_t(c) * std::size_t(n_out) + row] = s;
    }
}

template<int NC, bool PLAIN_X>
void iq4_xs_packed_w1_launch(const Q45Packed& w, const void* xq, const float* xd, float* y, cudaStream_t s) {
    const unsigned grid = unsigned((w.n_out + 3) / 4);
    native_iq4_xs_packed_w1_il_kernel<NC, PLAIN_X><<<grid, 4 * WARP, 0, s>>>(
        reinterpret_cast<const uint4*>(w.qs), reinterpret_cast<const uint2*>(w.sc), xq, xd, y, w.n_in, w.n_out);
}

bool iq4_xs_packed_mmvq_dispatch(const void* weights, const void* x_q8_1, const void* x_il, float* y,
                                 int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q45_packed_registry();
    if (registry.empty() || ncols < 1 || ncols > 8 || (ncols > 1 && !g_multi_exact)) return false;
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.type != 23 ||
        found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, ncols, 256);
    validate_pointer(y);
    validate_stream(stream);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ncols == 1 || x_il == nullptr) {
        validate_pointer(x_q8_1);
        switch (ncols) {
            case 1: iq4_xs_packed_w1_launch<1, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 2: iq4_xs_packed_w1_launch<2, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 3: iq4_xs_packed_w1_launch<3, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 4: iq4_xs_packed_w1_launch<4, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 5: iq4_xs_packed_w1_launch<5, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 6: iq4_xs_packed_w1_launch<6, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 7: iq4_xs_packed_w1_launch<7, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 8: iq4_xs_packed_w1_launch<8, true>(found->second, x_q8_1, nullptr, y, s); break;
            default: return false;
        }
        launch_check();
        return true;
    }
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    switch (ncols) {
        case 2: iq4_xs_packed_w1_launch<2, false>(found->second, parts.pm, parts.d, y, s); break;
        case 3: iq4_xs_packed_w1_launch<3, false>(found->second, parts.pm, parts.d, y, s); break;
        case 4: iq4_xs_packed_w1_launch<4, false>(found->second, parts.pm, parts.d, y, s); break;
        case 5: iq4_xs_packed_w1_launch<5, false>(found->second, parts.pm, parts.d, y, s); break;
        case 6: iq4_xs_packed_w1_launch<6, false>(found->second, parts.pm, parts.d, y, s); break;
        case 7: iq4_xs_packed_w1_launch<7, false>(found->second, parts.pm, parts.d, y, s); break;
        case 8: iq4_xs_packed_w1_launch<8, false>(found->second, parts.pm, parts.d, y, s); break;
        default: return false;
    }
    launch_check();
    return true;
}
#endif

template<int NCOLS>
void q6_packed_launch(const Q6Packed& w, const Q81Block* x, float* y, cudaStream_t s) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if constexpr (NCOLS >= 4 && NCOLS <= 16) {
        if (strata::core::r9700_q4_q6p_r97() || strata::core::kqp_amd_dec()) {
            const int grid = (std::min)(w.n_out, q6p_grid());
            native_q6_k_packed_r97_direct_kernel<NCOLS><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(
                w.ql, w.qh, w.sc, w.d, x, y, w.n_in, w.n_out, grid);
            return;
        }
    }
#endif
    const int grid = (std::min)(w.n_out, q6p_grid());
    if (s26_tsum_on())
        native_q6_k_packed_kernel<NCOLS, true><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.ql, w.qh, w.sc, w.d, x, y, w.n_in,
                                                                                          w.n_out, grid);
    else
        native_q6_k_packed_kernel<NCOLS><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.ql, w.qh, w.sc, w.d, x, y, w.n_in,
                                                                                    w.n_out, grid);
}

