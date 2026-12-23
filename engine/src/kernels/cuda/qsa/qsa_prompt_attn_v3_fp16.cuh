// qsa: v3 (FP16 KV, G == 8, sm_80+) - SmemFp16V3, the transposed 1-warp-per-query fp16 prompt attention kernel and launch_fp16_v3.

#pragma once

// ---- v3 (FP16 KV, G == 8, sm_80+): transposed 1-warp-per-query m16n8k16 with cp.async.ca 2 KiB K/V ring ----
// Placing 16 KV cells on m16n8k16 A-rows and all G = 8 query heads on B-cols eliminates the 2x M-row padding
// waste of prompt_attn_kernel<0>, keeps zero __syncthreads() in the K/V loop, transposes V in hardware via
// ldmatrix.m8n8.x4.trans, caches cross-query KV gathers in L1 (cp.async.ca), and fuses the CUDA output gate
// (qsa_prompt_attn_batch_gated) directly into the FP16 epilogue (eliminating the FP32 attn round-trip).
// STRATA_QSA_PA_V3: 1 = Ozaki hi+lo (FP32-level accuracy), 2 = single-FP16 (FlashAttention accuracy), unset or 0 = off.
// REVIEW-NV B2c: its bits differ from launch<0>, so it is opt-in on every card (it ran by default with --kv fp16 and n_q >= 256 on sm_80+).
[[maybe_unused]] constexpr int V3_WARPS = 4;
[[maybe_unused]] constexpr int V3_THREADS = V3_WARPS * 32;
[[maybe_unused]] constexpr int V3_BLOCK = 16;
[[maybe_unused]] constexpr int V3_SLICE = 64;
[[maybe_unused]] constexpr int V3_SLICES = HD / V3_SLICE;
[[maybe_unused]] constexpr int V3_AHEAD = 1;
[[maybe_unused]] constexpr int V3_RING = V3_AHEAD + 1;
[[maybe_unused]] constexpr int64_t V3_MIN_Q = 256;

[[maybe_unused]] __device__ __forceinline__ void cp_async16_ca(uint32_t smem_addr, const void* gmem, bool valid) {
#if !STRATA_PA_SM80
    (void) smem_addr; (void) gmem; (void) valid;
    __trap();
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem), "r"(valid ? 16 : 0) : "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void cp_async_commit_v3() {
#if STRATA_PA_SM80
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void cp_async_wait1_v3() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void cp_async_wait0_v3() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void ldmatrix_x4_v3(uint32_t* a, uint32_t smem_addr) {
#if !STRATA_PA_SM80
    (void) a; (void) smem_addr;
    __trap();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem_addr) : "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void ldmatrix_x4_trans_v3(uint32_t* a, uint32_t smem_addr) {
#if !STRATA_PA_SM80
    (void) a; (void) smem_addr;
    __trap();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem_addr) : "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ void ldmatrix_x2_v3(uint32_t* b, uint32_t smem_addr) {
#if !STRATA_PA_SM80
    (void) b; (void) smem_addr;
    __trap();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(b[0]), "=r"(b[1]) : "r"(smem_addr) : "memory");
#endif
}

[[maybe_unused]] __device__ __forceinline__ float rcp_exact_v3(float d) {
#if STRATA_PA_SM80
    // 2-step Newton-Raphson from rcp.approx.ftz.f32: <=0.5 ULP exact for normal d >= 1 without div.rn reg spike.
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    r = fmaf(r, fmaf(-d, r, 1.0f), r);
    return fmaf(r, fmaf(-d, r, 1.0f), r);
#else
    return 1.0f / d;
#endif
}
[[maybe_unused]] __device__ __forceinline__ float sigmoid_gate_v3(float g) {
    // Matches engine/src/prefill/kernels.cu gate_attn_kernel to <=0.5 ULP FP16 without CALL.REL.NOINC or reg spill.
    const float e = exp2f(-fabsf(g) * 1.4426950408889634f);
    const float r = rcp_exact_v3(1.0f + e);
    return g >= 0.0f ? r : e * r;
}

template <bool OZAKI>
struct SmemFp16V3 {
    __align__(16) __half kv[V3_WARPS][V3_RING][V3_BLOCK][V3_SLICE];
    __align__(16) __half ql[V3_WARPS][8][HD];
};
template <>
struct SmemFp16V3<false> {
    __align__(16) __half kv[V3_WARPS][V3_RING][V3_BLOCK][V3_SLICE];
};

template <bool GATE, bool OZAKI>
__global__ void __launch_bounds__(V3_THREADS, 3)
prompt_attn_fp16_v3_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                           const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                           float* __restrict__ attn, int cap, int n_q_chunk, const float* __restrict__ qf,
                           uint16_t* __restrict__ o16, int64_t ld16) {
#if STRATA_PA_SM80
    if constexpr (G != 8) {
        (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
        (void) attn; (void) cap; (void) n_q_chunk; (void) qf; (void) o16; (void) ld16;
        return;
    } else {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        SmemFp16V3<OZAKI>& S = *reinterpret_cast<SmemFp16V3<OZAKI>*>(smem_raw);
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int qi = (int) blockIdx.x * V3_WARPS + warp;
        const int kvh = (int) blockIdx.y;
        if (qi >= n_q_chunk) return;

        const int n_head = n_kv_heads * G;
        const float* const q_row = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        const int32_t* const id_row = ids + (size_t) qi * cap;
        const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        const int gid = lane >> 2;
        const int tig = lane & 3;

        // Power-of-two prescale of q into [8192, 16384) so hi/lo halves avoid FP16 overflow and subnormals.
        float qm = 0.0f;
#pragma unroll
        for (int i = 0; i < (G * HD) / (32 * 4); ++i) {
            const float4 v = *reinterpret_cast<const float4*>(q_row + (size_t) (i * 32 + lane) * 4);
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
        int qe = 0;
        if (qm > 0.0f) frexpf(qm, &qe);
        const float qup = qm > 0.0f ? ldexpf(1.0f, 14 - qe) : 0.0f;
        const float qdown = qm > 0.0f ? ldexpf(scale_log2, qe - 14) : 0.0f;

        uint32_t qh_reg[HD / 8];
#pragma unroll
        for (int i = 0; i < HD / 8; ++i) {
            const int col = 8 * i + 2 * tig;
            float2 v = *reinterpret_cast<const float2*>(q_row + (size_t) gid * HD + col);
            v.x *= qup;
            v.y *= qup;
            const __half2 hi = __floats2half2_rn(v.x, v.y);
            qh_reg[i] = *reinterpret_cast<const uint32_t*>(&hi);
            if constexpr (OZAKI) {
                const float2 hf = __half22float2(hi);
                const __half2 lo = __floats2half2_rn(v.x - hf.x, v.y - hf.y);
                const int swz_c16 = i ^ gid;
                *reinterpret_cast<uint32_t*>(&S.ql[warp][gid][swz_c16 * 8 + 2 * tig]) =
                    *reinterpret_cast<const uint32_t*>(&lo);
            }
        }
        if constexpr (OZAKI) __syncwarp();

        float acc[HD / 16][4];
#pragma unroll
        for (int dt = 0; dt < HD / 16; ++dt) acc[dt][0] = acc[dt][1] = acc[dt][2] = acc[dt][3] = 0.0f;
        float m_row0 = -INFINITY, m_row1 = -INFINITY;
        float l_sum0 = 0.0f, l_sum1 = 0.0f;

        if (n > 0) {
            const uint32_t ring_base = (uint32_t) __cvta_generic_to_shared(&S.kv[warp][0][0][0]);
            const int matrix = lane >> 3;
            const int matrix_row = lane & 7;
            long long row_id[4] = {-1, -1, -1, -1};
            int issued = 0;

            auto issue = [&]() {
                const int slice = issued++;
                if (((slice >> 3) << 4) < n) {
                    const int part = slice & (2 * V3_SLICES - 1);
                    if (part == 0) {
                        const int blk = slice / (2 * V3_SLICES);
                        const bool pow2_pg = (page_size & (page_size - 1)) == 0;
                        const int pg_shift = __ffs(page_size) - 1;
                        const int pg_mask = page_size - 1;
                        const int base_c = blk * V3_BLOCK + matrix * 4;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int c = base_c + i;
                            long long r = -1;
                            if (c < n) {
                                const int cell = __ldg(id_row + c);
                                if (cell >= 0) {
                                    const int pg_idx = pow2_pg ? (cell >> pg_shift) : (int) ((unsigned) cell / (unsigned) page_size);
                                    const int pg_off = pow2_pg ? (cell & pg_mask) : (int) ((unsigned) cell % (unsigned) page_size);
                                    const long long page = (long long) __ldg(p.page_table + pg_idx);
                                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + pg_off;
                                }
                            }
                            row_id[i] = r;
                        }
                    }
                    const uint16_t* const pool =
                        (part < V3_SLICES ? p.k_pool : p.v_pool) + (part & (V3_SLICES - 1)) * V3_SLICE + matrix_row * 8;
                    const uint32_t slot = ring_base + (uint32_t) (slice & 1) * (V3_BLOCK * V3_SLICE * 2);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int row = matrix * 4 + i;
                        const long long r = row_id[i];
                        const bool ok = r >= 0;
                        const uint32_t dst = slot + (uint32_t) (row * (V3_SLICE * 2) + ((matrix_row ^ (row & 7)) << 4));
                        const void* src = pool + (ok ? (size_t) r * HD : (size_t) 0);
                        cp_async16_ca(dst, src, ok);
                    }
                }
                cp_async_commit_v3();
            };

            issue();  // prime slice 0 into slot 0
            for (int c0 = 0; c0 < n; c0 += V3_BLOCK) {
                float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int sl = 0; sl < V3_SLICES; ++sl) {
                    issue();
                    cp_async_wait1_v3();
                    __syncwarp();
                    const uint32_t slot = ring_base + (uint32_t) (issued & 1) * (V3_BLOCK * V3_SLICE * 2);
                    float sh[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float slo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int tl = 0; tl < 4; ++tl) {
                        uint32_t ka[4];
                        const uint32_t k_row_off = (uint32_t) (((matrix & 1) * 8 + matrix_row) * (V3_SLICE * 2));
                        ldmatrix_x4_v3(ka, slot + k_row_off + (uint32_t) (((2 * tl + (matrix >> 1)) ^ matrix_row) << 4));
                        if(p.storage==memory::KvFormat::Bf16)kv16::to_mma(ka);
                        const int chunk = sl * 4 + tl;
                        const uint32_t qb_hi[2] = {qh_reg[2 * chunk], qh_reg[2 * chunk + 1]};
                        if constexpr (OZAKI) {
                            mma16816(sh, ka, qb_hi);
                            uint32_t qb_lo[2];
                            const int swz_c16 = (2 * chunk + (matrix & 1)) ^ matrix_row;
                            const uint32_t ql_base = (uint32_t) __cvta_generic_to_shared(&S.ql[warp][0][0]);
                            ldmatrix_x2_v3(qb_lo, ql_base + (uint32_t) (matrix_row * HD * 2) + (uint32_t) (swz_c16 << 4));
                            mma16816(slo, ka, qb_lo);
                        } else {
                            mma16816(sc, ka, qb_hi);
                        }
                    }
                    if constexpr (OZAKI) {
                        sc[0] += sh[0] + slo[0];
                        sc[1] += sh[1] + slo[1];
                        sc[2] += sh[2] + slo[2];
                        sc[3] += sh[3] + slo[3];
                    }
                    __syncwarp();
                }

                // Online softmax across the 16 cells of this block in registers (8 lanes per head via xor 4/8/16).
                const bool v0 = (c0 + gid) < n;
                const bool v1 = (c0 + gid + 8) < n;
                const float s00 = v0 ? sc[0] * qdown : -INFINITY;
                const float s01 = v0 ? sc[1] * qdown : -INFINITY;
                const float s10 = v1 ? sc[2] * qdown : -INFINITY;
                const float s11 = v1 ? sc[3] * qdown : -INFINITY;

                float mx0 = fmaxf(s00, s10);
                float mx1 = fmaxf(s01, s11);
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) {
                    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
                    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
                }
                const float m_old0 = m_row0, m_old1 = m_row1;
                m_row0 = fmaxf(m_old0, mx0);
                m_row1 = fmaxf(m_old1, mx1);
                const float a0 = m_old0 == -INFINITY ? 0.0f : exp2f(m_old0 - m_row0);
                const float a1 = m_old1 == -INFINITY ? 0.0f : exp2f(m_old1 - m_row1);
                const float p00 = s00 == -INFINITY ? 0.0f : exp2f(s00 - m_row0);
                const float p01 = s01 == -INFINITY ? 0.0f : exp2f(s01 - m_row1);
                const float p10 = s10 == -INFINITY ? 0.0f : exp2f(s10 - m_row0);
                const float p11 = s11 == -INFINITY ? 0.0f : exp2f(s11 - m_row1);

                float sum0 = p00 + p10;
                float sum1 = p01 + p11;
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) {
                    sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
                    sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
                }
                l_sum0 = fmaf(l_sum0, a0, sum0);
                l_sum1 = fmaf(l_sum1, a1, sum1);

                // Scale P by 2^14 (exact IEEE-754 exponent shift) to keep small weights & Ozaki lo halves out of subnormals.
                const float sp00 = p00 * 16384.0f, sp01 = p01 * 16384.0f;
                const float sp10 = p10 * 16384.0f, sp11 = p11 * 16384.0f;
                const __half2 h0 = __floats2half2_rn(sp00, sp01);
                const __half2 h1 = __floats2half2_rn(sp10, sp11);
                const uint32_t rh0 = *reinterpret_cast<const uint32_t*>(&h0);
                const uint32_t rh1 = *reinterpret_cast<const uint32_t*>(&h1);
                const int src0 = (tig << 3) | (gid >> 1);
                const int src1 = src0 | 4;
                const uint32_t prmt_sel = (gid & 1) ? 0x7632u : 0x5410u;
                uint32_t pbh[2];
                pbh[0] = __byte_perm(__shfl_sync(0xffffffffu, rh0, src0), __shfl_sync(0xffffffffu, rh0, src1), prmt_sel);
                pbh[1] = __byte_perm(__shfl_sync(0xffffffffu, rh1, src0), __shfl_sync(0xffffffffu, rh1, src1), prmt_sel);
                uint32_t pbl[2] = {0u, 0u};
                if constexpr (OZAKI) {
                    const float2 f0 = __half22float2(h0);
                    const float2 f1 = __half22float2(h1);
                    const __half2 l0 = __floats2half2_rn(sp00 - f0.x, sp01 - f0.y);
                    const __half2 l1 = __floats2half2_rn(sp10 - f1.x, sp11 - f1.y);
                    const uint32_t rl0 = *reinterpret_cast<const uint32_t*>(&l0);
                    const uint32_t rl1 = *reinterpret_cast<const uint32_t*>(&l1);
                    pbl[0] = __byte_perm(__shfl_sync(0xffffffffu, rl0, src0), __shfl_sync(0xffffffffu, rl0, src1), prmt_sel);
                    pbl[1] = __byte_perm(__shfl_sync(0xffffffffu, rl1, src0), __shfl_sync(0xffffffffu, rl1, src1), prmt_sel);
                }

                if (c0 > 0 && __any_sync(0xffffffffu, a0 != 1.0f || a1 != 1.0f)) {
#pragma unroll
                    for (int dt = 0; dt < HD / 16; ++dt) {
                        acc[dt][0] *= a0;
                        acc[dt][1] *= a1;
                        acc[dt][2] *= a0;
                        acc[dt][3] *= a1;
                    }
                }

#pragma unroll
                for (int sl = 0; sl < V3_SLICES; ++sl) {
                    issue();
                    cp_async_wait1_v3();
                    __syncwarp();
                    const uint32_t slot = ring_base + (uint32_t) (issued & 1) * (V3_BLOCK * V3_SLICE * 2);
#pragma unroll
                    for (int tl = 0; tl < 4; ++tl) {
                        uint32_t va[4];
                        const uint32_t v_row_off = (uint32_t) (((matrix >> 1) * 8 + matrix_row) * (V3_SLICE * 2));
                        ldmatrix_x4_trans_v3(va, slot + v_row_off + (uint32_t) (((2 * tl + (matrix & 1)) ^ matrix_row) << 4));
                        if(p.storage==memory::KvFormat::Bf16)kv16::to_mma(va);
                        const int dt = sl * 4 + tl;
                        if constexpr (OZAKI) {
                            float tmph[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            float tmpl[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma16816(tmph, va, pbh);
                            mma16816(tmpl, va, pbl);
                            acc[dt][0] += tmph[0] + tmpl[0];
                            acc[dt][1] += tmph[1] + tmpl[1];
                            acc[dt][2] += tmph[2] + tmpl[2];
                            acc[dt][3] += tmph[3] + tmpl[3];
                        } else {
                            mma16816(acc[dt], va, pbh);
                        }
                    }
                    __syncwarp();
                }
            }
            cp_async_wait0_v3();
            __syncwarp();
        }

        // Coalesced epilogue staged through warp-private 4 KiB kv ring buffer (8 x 68 floats = 2,176 B <= 4,096 B).
        const float inv0 = l_sum0 > 0.0f ? rcp_exact_v3(l_sum0) * (1.0f / 16384.0f) : 0.0f;
        const float inv1 = l_sum1 > 0.0f ? rcp_exact_v3(l_sum1) * (1.0f / 16384.0f) : 0.0f;
        float (*ep)[68] = reinterpret_cast<float (*)[68]>(&S.kv[warp][0][0][0]);
        int qi_e = (int) blockIdx.x * V3_WARPS + warp;
        asm("" : "+r"(qi_e));
        const int kvh_e = (int) blockIdx.y;
        const int nh_e = n_kv_heads * G;
        float* const attn_row = GATE ? nullptr : (attn + (size_t) qi_e * nh_e * HD + (size_t) kvh_e * G * HD);
        const float* const qf_base = GATE ? (qf + (size_t) qi_e * nh_e * (2 * HD) + (size_t) kvh_e * G * (2 * HD) + HD) : nullptr;
        uint16_t* const o16_base = GATE ? (o16 + (size_t) qi_e * ld16 + (size_t) kvh_e * G * HD) : nullptr;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const int tile = pass * 4 + dt;
                const int dl0 = dt * 16 + gid;
                const int dl1 = dl0 + 8;
                ep[2 * tig][dl0] = acc[tile][0] * inv0;
                ep[2 * tig + 1][dl0] = acc[tile][1] * inv1;
                ep[2 * tig][dl1] = acc[tile][2] * inv0;
                ep[2 * tig + 1][dl1] = acc[tile][3] * inv1;
            }
            __syncwarp();
            const int d_abs = pass * 64 + 2 * lane;
#pragma unroll 1
            for (int h = 0; h < G; ++h) {
                const float a0 = ep[h][2 * lane];
                const float a1 = ep[h][2 * lane + 1];
                if constexpr (GATE) {
                    const float2 gv = *reinterpret_cast<const float2*>(qf_base + (size_t) h * (2 * HD) + d_abs);
                    const uint16_t u0 = __half_as_ushort(__float2half_rn(a0 * sigmoid_gate_v3(gv.x)));
                    const uint16_t u1 = __half_as_ushort(__float2half_rn(a1 * sigmoid_gate_v3(gv.y)));
                    uint16_t* const op = o16_base + (size_t) h * HD + d_abs;
                    op[0] = u0;
                    op[1] = u1;
                } else {
                    *reinterpret_cast<float2*>(attn_row + (size_t) h * HD + d_abs) = make_float2(a0, a1);
                }
            }
            __syncwarp();
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) n_q_chunk; (void) qf; (void) o16; (void) ld16;
    __trap();
#endif
}

[[maybe_unused]] inline int pa_v3_mode() {
    static const int mode = [] {
        const char* e = std::getenv("STRATA_QSA_PA_V3");
        if (e == nullptr || e[0] == '\0') return 0;   // opt-in (REVIEW-NV B2c)
        return std::atoi(e);
    }();
    return mode;
}

template <bool GATE, bool OZAKI>
bool launch_fp16_v3(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                    const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* qf = nullptr,
                    uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    if constexpr (G != 8) {
        (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) st;
        (void) qf; (void) o16; (void) ld16;
        return false;
    } else {
        static std::atomic<int> ready[64]{};   // 0 unknown, 1 ok (binaryVersion >= 80), -1 unavailable
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
            cudaGetLastError();
            return false;
        }
        int st_dev = ready[dev].load(std::memory_order_acquire);
        if (st_dev == 0) {
            cudaFuncAttributes fa{};
            const bool ok = cudaFuncGetAttributes(&fa, prompt_attn_fp16_v3_kernel<GATE, OZAKI>) == cudaSuccess &&
                            fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
            if (ok) {
                cudaFuncSetAttribute(prompt_attn_fp16_v3_kernel<GATE, OZAKI>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, OZAKI ? 100 : 50);
            }
            cudaGetLastError();
            st_dev = ok ? 1 : -1;
            ready[dev].store(st_dev, std::memory_order_release);
        }
        if (st_dev < 0 || n_q < V3_MIN_Q) return false;
        const int bytes = (int) sizeof(SmemFp16V3<OZAKI>);
        const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
        constexpr int64_t MAX_Q = 65535LL * V3_WARPS;
        for (int64_t q0 = 0; q0 < n_q; q0 += MAX_Q) {
            const int64_t nb = n_q - q0 < MAX_Q ? n_q - q0 : MAX_Q;
            const unsigned gx = (unsigned) ((nb + V3_WARPS - 1) / V3_WARPS);
            strata::dispatch::Stats::get().note(pools.storage==memory::KvFormat::Bf16?"kv_v3_bf16":"kv_v3_fp16");
            prompt_attn_fp16_v3_kernel<GATE, OZAKI><<<dim3(gx, (unsigned) s.n_head_kv), V3_THREADS, bytes, st>>>(
                q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
                (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
                GATE ? (qf + q0 * s.n_head * 2 * HD) : nullptr, GATE ? (o16 + q0 * ld16) : nullptr, ld16);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "qsa_prompt_attn_batch (fp16 v3): %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        return true;
    }
}

