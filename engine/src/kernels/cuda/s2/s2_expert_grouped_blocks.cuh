// s2: part of the s2_expert_grouped monolith: the P6 grouped kernels (gu/down and the staged t variants) with the group constants and stage_chunk, in their own anonymous namespace (monolith lines 809-1197)
// s2_expert_grouped_blocks.cuh - part of the s2_expert_grouped monolith: the P6 grouped kernels (gu/down and the staged t variants) with the group constants and stage_chunk, in their own anonymous namespace (monolith lines 809-1197)

#pragma once

namespace {
// Plan v0.3 P6: experts GROUPED - one blob pointer per group (a VRAM slot or a mapped host blob read over PCIe),
// every entry of the group (a token routed to that expert) computed from ONE read of each row.  Per entry the
// arithmetic is `row_dot_s2_q8`'s, chunk by chunk in the same lane order, so every entry is bitwise the per-entry
// hit kernel's.
constexpr int GU_CHUNKS = (H / 32 + 31) / 32;   // 3: chunks of a gate/up row per lane (80 chunks / 32 lanes)
constexpr int GMAX = 8;                          // entries per group (tokens routed to one expert in a window)
// a group holds one entry per token of the window routed to its expert, and a kernel keeps at most GMAX of them
// (`min(..., GMAX)`): a longer group would drop entries without a word.  A window of 9..16 rows can route more tokens
// than that to one expert, so `moe_grouped_s2` takes the window's largest group and runs the kernel again with
// SKIP = GMAX over the entries from the GMAX-th on (the staging is GMAX entries wide in shared memory: 51 KB at 16
// would not compile on CUDA, whose static limit is 48 KB).  Every entry's output is its own dot products, so the
// passes are bitwise the one wide pass; SKIP = 0 is the kernel as it was.
constexpr int kGroupPasses = (kVerifyMaxT + GMAX - 1) / GMAX;
static_assert(kGroupPasses * GMAX >= kVerifyMaxT, "a verify window's group can exceed the passes' entries");
constexpr int GU_ROWS = 32;                      // gate/up rows per block: 4 per warp
constexpr int D_ROWS = 64;                       // down rows per block: 8 per warp

// One activation chunk's contribution, `row_dot_s2_q8`'s inner body with the 32 int8 of the chunk already in
// aligned words: same dp4a sequence, same float expression, so the result is bitwise the per-entry kernel's.
__device__ __forceinline__ float chunk_dot(uint2 cb, const int* xw, float dw, float dx) {
    const uint8_t* cbytes = (const uint8_t*) &cb;
    int s = 0, hx = 0;
    const int ones = 0x01010101;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned cbyte = cbytes[j];
        const int cw = (int) ((cbyte & 3u) | (((cbyte >> 2) & 3u) << 8) | (((cbyte >> 4) & 3u) << 16) |
                              (((cbyte >> 6) & 3u) << 24));
        s = STRATA_DP4A(cw, xw[j], s);
        hx = STRATA_DP4A(ones, xw[j], hx);
    }
    return dw * dx * (float) (s - hx);
}

// Gate/up: a block = GU_ROWS rows of ONE group.  The group's activations (each entry's token row of x_q8_0 and
// its fp32 scales) are staged once into shared memory as aligned words; each warp then walks its rows, loading
// each lane's code chunks once and dotting them with every entry.
template <int SKIP>
__global__ void __launch_bounds__(256) gu_grouped_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                         const int32_t* __restrict__ grp_start,
                                                         const int32_t* __restrict__ n_groups,
                                                         const int32_t* __restrict__ ent_tok,
                                                         const uint8_t* __restrict__ x_q8_0,
                                                         const float* __restrict__ x_scales,
                                                         float* __restrict__ gate_up, int cap_entries) {
    __shared__ int xs_q[GMAX][H / 4];          // the entries' int8 activations as words (2560 B each)
    __shared__ float xs_d[GMAX][H / 32];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g] + SKIP, ne = min(grp_start[g + 1] - e0, GMAX);
    if (SKIP > 0 && ne <= 0) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < ne * (H / 32); i += blockDim.x) {
        const int k = i / (H / 32), c = i - k * (H / 32);
        const uint8_t* xb = x_q8_0 + (size_t) ent_tok[e0 + k] * (size_t) (H / 32) * 34 + (size_t) c * 34;
        xs_d[k][c] = x_scales ? x_scales[(size_t) ent_tok[e0 + k] * (H / 32) + c] : f16_at(xb);
        const int8_t* q = (const int8_t*) (xb + 2);
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            int v;
            memcpy(&v, q + 4 * w, 4);
            xs_q[k][c * 8 + w] = v;
        }
    }
    s2_sync_lds();
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * GU_ROWS;
    for (int rr = warp; rr < GU_ROWS; rr += 8) {
        const int i = row0 + rr;
        const uint8_t* codes = blob + (size_t) i * ROW_GU;
        const uint8_t* scales = blob + O_GU_SCALES + (size_t) i * SC_GU * 2;
        uint2 cb[GU_CHUNKS];
        float dw[GU_CHUNKS];
#pragma unroll
        for (int q = 0; q < GU_CHUNKS; ++q) {
            const int c = lane + 32 * q;
            if (c < H / 32) {
                cb[q] = *(const uint2*) (codes + (size_t) c * 8);
                dw[q] = f16_at(scales + (size_t) (c >> 1) * 2);
            }
        }
        for (int k = 0; k < ne; ++k) {
            float acc = 0.0f;
#pragma unroll
            for (int q = 0; q < GU_CHUNKS; ++q) {
                const int c = lane + 32 * q;
                if (c >= H / 32) break;
                acc += chunk_dot(cb[q], &xs_q[k][c * 8], dw[q], xs_d[k][c]);
            }
            const float sum = warp_sum(acc);
            if (lane == 0) {
                const int e = e0 + k, r = i >> 1;
                const size_t base = (i & 1) ? ((size_t) cap_entries * FF + (size_t) e * FF) : ((size_t) e * FF);
                gate_up[base + (size_t) r] = sum;
            }
        }
    }
}

// Down: a block = D_ROWS rows of ONE group; the entries' quantized intermediates staged once.  A down row is 20
// chunks, so lanes 0..19 each hold one chunk, as in the per-entry kernel.
template <int SKIP>
__global__ void __launch_bounds__(256) down_grouped_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                           const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups,
                                                           const int32_t* __restrict__ ent_dst,
                                                           const uint8_t* __restrict__ h_q8_0,
                                                           const float* __restrict__ h_scales,
                                                           float* __restrict__ out) {
    __shared__ int hs_q[GMAX][FF / 4];
    __shared__ float hs_d[GMAX][FF / 32];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g] + SKIP, ne = min(grp_start[g + 1] - e0, GMAX);
    if (SKIP > 0 && ne <= 0) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < ne * (FF / 32); i += blockDim.x) {
        const int k = i / (FF / 32), c = i - k * (FF / 32);
        const uint8_t* xb = h_q8_0 + (size_t) (e0 + k) * (size_t) (FF / 32) * 34 + (size_t) c * 34;
        hs_d[k][c] = h_scales ? h_scales[(size_t) (e0 + k) * (FF / 32) + c] : f16_at(xb);
        const int8_t* q = (const int8_t*) (xb + 2);
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            int v;
            memcpy(&v, q + 4 * w, 4);
            hs_q[k][c * 8 + w] = v;
        }
    }
    s2_sync_lds();
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * D_ROWS;
    for (int rr = warp; rr < D_ROWS; rr += 8) {
        const int r = row0 + rr;
        const uint8_t* codes = blob + O_D_CODES + (size_t) r * ROW_D;
        const uint8_t* scales = blob + O_D_SCALES + (size_t) r * SC_D * 2;
        const int c = lane;
        uint2 cb = make_uint2(0, 0);
        float dw = 0.0f;
        if (c < FF / 32) {
            cb = *(const uint2*) (codes + (size_t) c * 8);
            dw = f16_at(scales + (size_t) (c >> 1) * 2);
        }
        for (int k = 0; k < ne; ++k) {
            float acc = 0.0f;
            if (c < FF / 32) acc += chunk_dot(cb, &hs_q[k][c * 8], dw, hs_d[k][c]);
            const float sum = warp_sum(acc);
            if (lane == 0) out[(size_t) ent_dst[e0 + k] * H + r] = sum;
        }
    }
}

// ---- The grouped kernels with the staged activations laid out for the reads.
//
// **THE LAYOUT ABOVE IS AN 8-WAY BANK CONFLICT.**  `xs_q[k][c * 8 + j]` puts lane `L`'s word `j` at `8L + j`, so
// lanes `L, L + 4, L + 8, ...` share a bank on every one of the chunk's eight reads; and `chunk_dot` recomputes
// `hx`, which depends on the entry alone, for every row.  Here the staging writes, once per (entry, chunk):
//
//     xs_w[j][k * NC + c]   word j of the regrouped chunk (`load_x_chunk`), so lanes read consecutive words
//     xs_dh[k * NC + c]     (dx, hx) - one 64-bit read per chunk instead of a float and eight `dp4a`
//
// Word-major, the staging writes are consecutive as well (the flat index `i` IS `k * NC + c`), so neither side
// conflicts and no padding is needed.  Each warp takes its rows TWO at a time (adjacent rows: gate `r` and up `r`,
// or down rows `r, r + 1`), so every shared read serves both; the codes of both are expanded once per row, not
// once per entry.  Per (row, entry) the lane's chunks, their order, the float expression and the shuffle
// reduction are the kernels' above, so every output is bitwise theirs.

// Stages chunk `i = k * NC + c` of a group: its regrouped words at `xs_w[j * STRIDE + i]` and (dx, hx) at `xs_dh[i]`.
template <int STRIDE>
__device__ __forceinline__ void stage_chunk(const uint8_t* __restrict__ xb, float dx, int* xs_w, int2* xs_dh, int i) {
    int X[8];
    const int hx = load_x_chunk(xb, X);
#pragma unroll
    for (int j = 0; j < 8; ++j) xs_w[j * STRIDE + i] = X[j];
    xs_dh[i] = make_int2(__float_as_int(dx), hx);
}

template <int SKIP, int MAX_E = GMAX>
__global__ void __launch_bounds__(256) gu_grouped_t_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                           const int32_t* __restrict__ grp_start,
                                                           const int32_t* __restrict__ n_groups,
                                                           const int32_t* __restrict__ ent_tok,
                                                           const uint8_t* __restrict__ x_q8_0,
                                                           const float* __restrict__ x_scales,
                                                           float* __restrict__ gate_up, int cap_entries) {
    constexpr int NC = H / 32;
    __shared__ int xs_w[8 * MAX_E * NC];
    __shared__ int2 xs_dh[MAX_E * NC];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g] + SKIP, ne = min(grp_start[g + 1] - e0, GMAX);
    if (ne <= 0) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * GU_ROWS;                 // even: a pair is always (gate r, up r)
    if constexpr (MAX_E == 1) {
        for (int k = 0; k < ne; ++k) {
            if (k > 0) s2_sync_lds();
            if (t < NC) {
                const int tok = ent_tok[e0 + k];
                const uint8_t* xb = x_q8_0 + (size_t) tok * (size_t) NC * 34 + (size_t) t * 34;
                const float dx = x_scales ? x_scales[(size_t) tok * NC + t] : f16_ld(xb);
                stage_chunk<NC>(xb, dx, xs_w, xs_dh, t);
            }
            s2_sync_lds();
#pragma unroll 1
            for (int pp = warp; pp < GU_ROWS / 2; pp += 8) {
                const int i = row0 + 2 * pp;
                const uint8_t* codes = blob + (size_t) i * ROW_GU;
                const uint8_t* scales = blob + O_GU_SCALES + (size_t) i * SC_GU * 2;
                float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
                for (int q = 0; q < GU_CHUNKS; ++q) {
                    const int c = lane + 32 * q;
                    if (c < NC) {
                        int m0[8], m1[8], X[8];
                        expand_codes(*(const uint2*) (codes + (size_t) c * 8), m0);
                        expand_codes(*(const uint2*) (codes + ROW_GU + (size_t) c * 8), m1);
                        const float dw0 = f16_ld(scales + (size_t) (c >> 1) * 2);
                        const float dw1 = f16_ld(scales + SC_GU * 2 + (size_t) (c >> 1) * 2);
#pragma unroll
                        for (int j = 0; j < 8; ++j) X[j] = xs_w[j * NC + c];
                        const int2 dh = xs_dh[c];
                        const float dx = __int_as_float(dh.x);
                        acc0 += dw0 * dx * (float) (chunk_s(m0, X) - dh.y);
                        acc1 += dw1 * dx * (float) (chunk_s(m1, X) - dh.y);
                    }
                }
                const float s0 = warp_sum(acc0);
                const float s1 = warp_sum(acc1);
                if (lane == 0) {
                    const int e = e0 + k, r = i >> 1;
                    gate_up[(size_t) e * FF + (size_t) r] = s0;
                    gate_up[(size_t) cap_entries * FF + (size_t) e * FF + (size_t) r] = s1;
                }
            }
        }
    } else {
        for (int i = t; i < ne * NC; i += blockDim.x) {
            const int k = i / NC, c = i - k * NC;
            const int tok = ent_tok[e0 + k];
            const uint8_t* xb = x_q8_0 + (size_t) tok * (size_t) NC * 34 + (size_t) c * 34;
            const float dx = x_scales ? x_scales[(size_t) tok * NC + c] : f16_ld(xb);
            stage_chunk<MAX_E * NC>(xb, dx, xs_w, xs_dh, i);
        }
        s2_sync_lds();
        for (int pp = warp; pp < GU_ROWS / 2; pp += 8) {
            const int i = row0 + 2 * pp;
            const uint8_t* codes = blob + (size_t) i * ROW_GU;
            const uint8_t* scales = blob + O_GU_SCALES + (size_t) i * SC_GU * 2;
            int m0[GU_CHUNKS][8], m1[GU_CHUNKS][8];
            float dw0[GU_CHUNKS], dw1[GU_CHUNKS];
#pragma unroll
            for (int q = 0; q < GU_CHUNKS; ++q) {
                const int c = lane + 32 * q;
                if (c < NC) {
                    expand_codes(*(const uint2*) (codes + (size_t) c * 8), m0[q]);
                    expand_codes(*(const uint2*) (codes + ROW_GU + (size_t) c * 8), m1[q]);
                    dw0[q] = f16_ld(scales + (size_t) (c >> 1) * 2);
                    dw1[q] = f16_ld(scales + SC_GU * 2 + (size_t) (c >> 1) * 2);
                }
            }
            for (int k = 0; k < ne; ++k) {
                float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
                for (int q = 0; q < GU_CHUNKS; ++q) {
                    const int c = lane + 32 * q;
                    if (c >= NC) break;
                    const int at = k * NC + c;
                    int X[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) X[j] = xs_w[j * (MAX_E * NC) + at];
                    const int2 dh = xs_dh[at];
                    const float dx = __int_as_float(dh.x);
                    acc0 += dw0[q] * dx * (float) (chunk_s(m0[q], X) - dh.y);
                    acc1 += dw1[q] * dx * (float) (chunk_s(m1[q], X) - dh.y);
                }
                const float s0 = warp_sum(acc0);
                const float s1 = warp_sum(acc1);
                if (lane == 0) {
                    const int e = e0 + k, r = i >> 1;
                    gate_up[(size_t) e * FF + (size_t) r] = s0;
                    gate_up[(size_t) cap_entries * FF + (size_t) e * FF + (size_t) r] = s1;
                }
            }
        }
    }
}

template <int SKIP, int MAX_E = GMAX>
__global__ void __launch_bounds__(256) down_grouped_t_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                             const int32_t* __restrict__ grp_start,
                                                             const int32_t* __restrict__ n_groups,
                                                             const int32_t* __restrict__ ent_dst,
                                                             const uint8_t* __restrict__ h_q8_0,
                                                             const float* __restrict__ h_scales,
                                                             float* __restrict__ out) {
    constexpr int NC = FF / 32;
    __shared__ int hs_w[8 * MAX_E * NC];
    __shared__ int2 hs_dh[MAX_E * NC];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g] + SKIP, ne = min(grp_start[g + 1] - e0, GMAX);
    if (ne <= 0) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * D_ROWS;
    if constexpr (MAX_E == 1) {
        for (int k = 0; k < ne; ++k) {
            if (k > 0) s2_sync_lds();
            if (t < NC) {
                const uint8_t* xb = h_q8_0 + (size_t) (e0 + k) * (size_t) NC * 34 + (size_t) t * 34;
                const float dx = h_scales ? h_scales[(size_t) (e0 + k) * NC + t] : f16_ld(xb);
                stage_chunk<NC>(xb, dx, hs_w, hs_dh, t);
            }
            s2_sync_lds();
            for (int pp = warp; pp < D_ROWS / 2; pp += 8) {
                const int r = row0 + 2 * pp;
                const uint8_t* codes = blob + O_D_CODES + (size_t) r * ROW_D;
                const uint8_t* scales = blob + O_D_SCALES + (size_t) r * SC_D * 2;
                const int c = lane;
                float acc0 = 0.0f, acc1 = 0.0f;
                if (c < NC) {
                    int m0[8], m1[8], X[8];
                    expand_codes(*(const uint2*) (codes + (size_t) c * 8), m0);
                    expand_codes(*(const uint2*) (codes + ROW_D + (size_t) c * 8), m1);
                    const float dw0 = f16_ld(scales + (size_t) (c >> 1) * 2);
                    const float dw1 = f16_ld(scales + SC_D * 2 + (size_t) (c >> 1) * 2);
#pragma unroll
                    for (int j = 0; j < 8; ++j) X[j] = hs_w[j * NC + c];
                    const int2 dh = hs_dh[c];
                    const float dx = __int_as_float(dh.x);
                    acc0 += dw0 * dx * (float) (chunk_s(m0, X) - dh.y);
                    acc1 += dw1 * dx * (float) (chunk_s(m1, X) - dh.y);
                }
                const float s0 = warp_sum(acc0);
                const float s1 = warp_sum(acc1);
                if (lane == 0) {
                    const size_t o = (size_t) ent_dst[e0 + k] * H + (size_t) r;
                    out[o] = s0;
                    out[o + 1] = s1;
                }
            }
        }
    } else {
        for (int i = t; i < ne * NC; i += blockDim.x) {
            const int k = i / NC, c = i - k * NC;
            const uint8_t* xb = h_q8_0 + (size_t) (e0 + k) * (size_t) NC * 34 + (size_t) c * 34;
            const float dx = h_scales ? h_scales[(size_t) (e0 + k) * NC + c] : f16_ld(xb);
            stage_chunk<MAX_E * NC>(xb, dx, hs_w, hs_dh, i);
        }
        s2_sync_lds();
        for (int pp = warp; pp < D_ROWS / 2; pp += 8) {
            const int r = row0 + 2 * pp;
            const uint8_t* codes = blob + O_D_CODES + (size_t) r * ROW_D;
            const uint8_t* scales = blob + O_D_SCALES + (size_t) r * SC_D * 2;
            const int c = lane;                                // lanes 0..19 hold one chunk each, as above
            int m0[8], m1[8];
            float dw0 = 0.0f, dw1 = 0.0f;
            if (c < NC) {
                expand_codes(*(const uint2*) (codes + (size_t) c * 8), m0);
                expand_codes(*(const uint2*) (codes + ROW_D + (size_t) c * 8), m1);
                dw0 = f16_ld(scales + (size_t) (c >> 1) * 2);
                dw1 = f16_ld(scales + SC_D * 2 + (size_t) (c >> 1) * 2);
            }
            for (int k = 0; k < ne; ++k) {
                float acc0 = 0.0f, acc1 = 0.0f;
                if (c < NC) {
                    const int at = k * NC + c;
                    int X[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) X[j] = hs_w[j * (MAX_E * NC) + at];
                    const int2 dh = hs_dh[at];
                    const float dx = __int_as_float(dh.x);
                    acc0 += dw0 * dx * (float) (chunk_s(m0, X) - dh.y);
                    acc1 += dw1 * dx * (float) (chunk_s(m1, X) - dh.y);
                }
                const float s0 = warp_sum(acc0);
                const float s1 = warp_sum(acc1);
                if (lane == 0) {
                    const size_t o = (size_t) ent_dst[e0 + k] * H + (size_t) r;
                    out[o] = s0;
                    out[o + 1] = s1;
                }
            }
        }
    }
}
}  // namespace
