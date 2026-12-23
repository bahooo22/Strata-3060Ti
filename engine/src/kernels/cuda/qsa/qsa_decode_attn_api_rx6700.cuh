// qsa: qsa_decode_attn - the public qsa_prompt_attn_rx6700_batch (its internal __HIPCC__/#else/#endif guard).

#pragma once


bool qsa_prompt_attn_rx6700_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                  int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (n_q < 16 || !strata::core::rdna23_rx6700xt() || qsa_pools_fp8(pools) ||
        pools.k_q4 != nullptr || pools.v_q4 != nullptr || s.head_dim != HD ||
        s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !q || !ids || !steps || !pools.page_table || !attn)
        return false;
    const int kv_mode = pools.k_q != nullptr ? 1 : 0;
    if (kv_mode == 1 && (!pools.v_q || !pools.k_scale || !pools.v_scale)) return false;
    if (kv_mode == 0 && (!pools.k_pool || !pools.v_pool)) return false;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_q, (unsigned) s.n_head_kv);
    cudaStream_t st = (cudaStream_t) stream;
    if (strata::core::rdna23_exact()) {
        if (kv_mode == 1)
            attn_prompt_rx6700_exact_kernel<1><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                           (int) s.page_size, scale, attn, (int) cap);
        else
            attn_prompt_rx6700_exact_kernel<0><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                           (int) s.page_size, scale, attn, (int) cap);
    } else {
        if (kv_mode == 1)
            attn_prompt_rx6700_fast_kernel<1><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                          (int) s.page_size, scale, attn, (int) cap);
        else
            attn_prompt_rx6700_fast_kernel<0><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, (int) s.n_head_kv,
                                                                          (int) s.page_size, scale, attn, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_rx6700_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) stream;
    return false;
#endif
}

namespace {

constexpr int kVerifyShareMax = 32;
constexpr int kVerifyMGrp = 2;   // 2 verify rows/CTA for scalar path; 4 verify rows/CTA for FP16 TC INT8 path
constexpr int kVerifyTcMGrp = 4;

#if !defined(__HIPCC__)
struct VerifySharedTcSmem {
    union {
        struct {
            __align__(16) __half qh[kVerifyTcMGrp][G][HD + 8];
            __align__(16) __half ql[kVerifyTcMGrp][G][HD + 8];
        } q;
        struct {
            __align__(16) int8_t sv[16][HD + 16];
            float svs[16][4];
        } v;
    } u;
    float sp[kVerifyTcMGrp][G][CHUNK + 1];
    long long srow[CHUNK];
    int32_t scell[CHUNK];
    int32_t s_max_pos[kVerifyTcMGrp];
    float s_qmax[kVerifyTcMGrp][WARPS];
    float s_qdown[kVerifyTcMGrp];
};

// Shared-prefix FP16 Tensor-Core verify attention chunk kernel (sm_80+, G==8, HD==256, KV_MODE==1):
// Shares each loaded K/V chunk across up to 4 verify rows per CTA with per-row causal masking,
// 8 query heads as MMA N=8 columns, exact offset-binary INT8->FP16 unpack, and hi+lo FP16 split.
__global__ void __launch_bounds__(THREADS)
attn_verify_shared_tc_i8_chunk_kernel(const float* q_, QsaAttnPools p, const int32_t* shared_ids_,
                                      const int32_t* d_shared_n_, const int32_t* steps_,
                                      int n_kv_heads, int page_size, float scale,
                                      float* part_acc_, float* part_m_, float* part_l_,
                                      int n_chunks, int n_q, long long scratch_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (G == 8 && HD == 256 && KV_Q8_GROUP == 64 && CHUNK == 64) {
        pdl_trigger();
        pdl_wait();
        const float* STRATA_PDL_RESTRICT_SM90 q = q_;
        const int32_t* STRATA_PDL_RESTRICT_SM90 shared_ids = shared_ids_;
        const int32_t* STRATA_PDL_RESTRICT_SM90 d_shared_n = d_shared_n_;
        const int32_t* STRATA_PDL_RESTRICT_SM90 steps = steps_;
        float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
        float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
        float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;

        const int chunk = (int) blockIdx.x;
        const int kvh = (int) blockIdx.y;
        const int m0 = (int) blockIdx.z * kVerifyTcMGrp;
        const int nm = min(kVerifyTcMGrp, n_q - m0);
        if (nm <= 0) return;

        const int t = (int) threadIdx.x;
        const int lane = t & 31;
        const int warp = t >> 5;
        const int gid = lane >> 2;
        const int tig = lane & 3;
        const int n_head = n_kv_heads * G;
        const int slot = kvh * n_chunks + chunk;

        const int raw_ids = __ldg(d_shared_n);
        const int max_ids = n_chunks * CHUNK;
        const int n_ids = raw_ids < max_ids ? raw_ids : max_ids;
        const int c0 = chunk * CHUNK;
        const int n_here = min(CHUNK, n_ids - c0);
        if (n_here <= 0) {
            if (t < G) {
                for (int mi = 0; mi < nm; ++mi) {
                    const int m = m0 + mi;
                    part_m[(size_t) m * scratch_stride + slot * G + t] = -FLT_MAX;
                    part_l[(size_t) m * scratch_stride + slot * G + t] = 0.0f;
                }
            }
            return;
        }

        extern __shared__ __align__(16) unsigned char smem_raw[];
        VerifySharedTcSmem& S = *reinterpret_cast<VerifySharedTcSmem*>(smem_raw);
        auto& u = S.u;
        auto& sp = S.sp;
        auto& srow = S.srow;
        auto& scell = S.scell;
        auto& s_max_pos = S.s_max_pos;
        auto& s_qmax = S.s_qmax;
        auto& s_qdown = S.s_qdown;

        for (int mi = 0; mi < nm; ++mi) {
            const float* qm = q + (size_t) (m0 + mi) * (size_t) n_head * HD + (size_t) (kvh * G) * HD;
            float qmv = 0.0f;
            for (int i = t; i < G * HD; i += THREADS) qmv = fmaxf(qmv, fabsf(qm[i]));
            qmv = warp_max(qmv);
            if (lane == 0) s_qmax[mi][warp] = qmv;
        }
        if (t < CHUNK) {
            long long r = -1;
            int32_t cell = 0x7fffffff;
            if (t < n_here) {
                cell = __ldg(shared_ids + c0 + t);
                const long long page = (long long) __ldg(p.page_table + cell / page_size);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
            scell[t] = cell;
        }
        if (t < nm) s_max_pos[t] = __ldg(steps + (size_t) (m0 + t) * kStepCount + kStepPos);
        __syncthreads();

        for (int mi = 0; mi < nm; ++mi) {
            float qmax = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) qmax = fmaxf(qmax, s_qmax[mi][w]);
            int qe = 0;
            if (qmax > 0.0f) frexpf(qmax, &qe);
            const float qup = qmax > 0.0f ? ldexpf(1.0f, 14 - qe) : 0.0f;
            if (t == 0) s_qdown[mi] = qmax > 0.0f ? ldexpf(scale, qe - 14) : 0.0f;
            const float* qm = q + (size_t) (m0 + mi) * (size_t) n_head * HD + (size_t) (kvh * G) * HD;
            for (int i = t; i < G * HD; i += THREADS) {
                const int h = i / HD;
                const int d = i % HD;
                const float x = qm[i] * qup;
                const __half hi = __float2half_rn(x);
                u.q.qh[mi][h][d] = hi;
                u.q.ql[mi][h][d] = __float2half_rn(x - __half2float(hi));
            }
        }
        __syncthreads();

        // Score pass: warp_c = 0..3 owns 16 cells, warp_k = 0..1 owns 2 scale groups (128 dims).
        // Each K block is loaded ONCE into registers and multiplied against all nm <= 4 verify rows!
        const int warp_c = warp & 3;
        const int warp_k = warp >> 2;
        const int c_base = warp_c * 16;
        const long long r0 = srow[c_base + gid];
        const long long r1 = srow[c_base + gid + 8];
        const int32_t cell0 = scell[c_base + gid];
        const int32_t cell1 = scell[c_base + gid + 8];
        float tot[kVerifyTcMGrp][4];
#pragma unroll
        for (int mi = 0; mi < kVerifyTcMGrp; ++mi)
            tot[mi][0] = tot[mi][1] = tot[mi][2] = tot[mi][3] = 0.0f;

#pragma unroll
        for (int sgl = 0; sgl < 2; ++sgl) {
            const int sg = warp_k * 2 + sgl;
            const int d_sg = sg * 64;
            const float sc0 = r0 >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r0 * 4 + sg))) : 0.0f;
            const float sc1 = r1 >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r1 * 4 + sg))) : 0.0f;
            uint32_t ka[4][4];
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int d0 = d_sg + ks * 16;
                ka[ks][0] = r0 >= 0 ? i8x2_to_h2_dec((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p.k_q + r0 * HD + d0 + 2 * tig))) : 0u;
                ka[ks][1] = r1 >= 0 ? i8x2_to_h2_dec((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p.k_q + r1 * HD + d0 + 2 * tig))) : 0u;
                ka[ks][2] = r0 >= 0 ? i8x2_to_h2_dec((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p.k_q + r0 * HD + d0 + 8 + 2 * tig))) : 0u;
                ka[ks][3] = r1 >= 0 ? i8x2_to_h2_dec((uint32_t) __ldg(reinterpret_cast<const uint16_t*>(p.k_q + r1 * HD + d0 + 8 + 2 * tig))) : 0u;
            }
            for (int mi = 0; mi < nm; ++mi) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int d0 = d_sg + ks * 16;
                    uint32_t bh[2], bl[2];
                    bh[0] = *reinterpret_cast<const uint32_t*>(&u.q.qh[mi][gid][d0 + 2 * tig]);
                    bh[1] = *reinterpret_cast<const uint32_t*>(&u.q.qh[mi][gid][d0 + 8 + 2 * tig]);
                    bl[0] = *reinterpret_cast<const uint32_t*>(&u.q.ql[mi][gid][d0 + 2 * tig]);
                    bl[1] = *reinterpret_cast<const uint32_t*>(&u.q.ql[mi][gid][d0 + 8 + 2 * tig]);
                    mma16816_f16_dec(acc, ka[ks], bh);
                    mma16816_f16_dec(acc, ka[ks], bl);
                }
                tot[mi][0] = fmaf(acc[0], sc0, tot[mi][0]);
                tot[mi][1] = fmaf(acc[1], sc0, tot[mi][1]);
                tot[mi][2] = fmaf(acc[2], sc1, tot[mi][2]);
                tot[mi][3] = fmaf(acc[3], sc1, tot[mi][3]);
            }
        }
        const int h0 = 2 * tig;
        if (warp_k == 0) {
            for (int mi = 0; mi < nm; ++mi) {
                sp[mi][h0][c_base + gid] = tot[mi][0];
                sp[mi][h0 + 1][c_base + gid] = tot[mi][1];
                sp[mi][h0][c_base + gid + 8] = tot[mi][2];
                sp[mi][h0 + 1][c_base + gid + 8] = tot[mi][3];
            }
        }
        __syncthreads();
        if (warp_k == 1) {
            for (int mi = 0; mi < nm; ++mi) {
                const float qd = s_qdown[mi];
                const int32_t mp = s_max_pos[mi];
                const bool ok0 = (r0 >= 0 && cell0 <= mp);
                const bool ok1 = (r1 >= 0 && cell1 <= mp);
                sp[mi][h0][c_base + gid] = ok0 ? (sp[mi][h0][c_base + gid] + tot[mi][0]) * qd : -FLT_MAX;
                sp[mi][h0 + 1][c_base + gid] = ok0 ? (sp[mi][h0 + 1][c_base + gid] + tot[mi][1]) * qd : -FLT_MAX;
                sp[mi][h0][c_base + gid + 8] = ok1 ? (sp[mi][h0][c_base + gid + 8] + tot[mi][2]) * qd : -FLT_MAX;
                sp[mi][h0 + 1][c_base + gid + 8] = ok1 ? (sp[mi][h0 + 1][c_base + gid + 8] + tot[mi][3]) * qd : -FLT_MAX;
            }
        }
        __syncthreads();

        // Per-(verify row, head) chunk softmax in place in sp[mi][h][0..63].
        const int total_mh = nm * G;
        for (int mh = warp; mh < total_mh; mh += WARPS) {
            const int mi = mh / G;
            const int h = mh % G;
            const int m = m0 + mi;
            const float a = sp[mi][h][lane];
            const float b = sp[mi][h][lane + 32];
            const float mx = warp_max(fmaxf(a, b));
            const bool va = (lane < n_here && srow[lane] >= 0 && scell[lane] <= s_max_pos[mi] && a > -FLT_MAX * 0.5f);
            const bool vb = (lane + 32 < n_here && srow[lane + 32] >= 0 && scell[lane + 32] <= s_max_pos[mi] && b > -FLT_MAX * 0.5f);
            const float ea = va ? __expf(a - mx) : 0.0f;
            const float eb = vb ? __expf(b - mx) : 0.0f;
            sp[mi][h][lane] = ea;
            sp[mi][h][lane + 32] = eb;
            const float l = warp_sum(ea + eb);
            if (lane == 0) {
                part_m[(size_t) m * scratch_stride + slot * G + h] = (l > 0.0f) ? mx : -FLT_MAX;
                part_l[(size_t) m * scratch_stride + slot * G + h] = l;
            }
        }
        __syncthreads();

        // Value pass: each of 8 warps owns 32 output dims (4 N-tiles of 8), V loaded ONCE across all nm <= 4 rows!
        float out_acc[kVerifyTcMGrp][4][2];
#pragma unroll
        for (int mi = 0; mi < kVerifyTcMGrp; ++mi)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) { out_acc[mi][nt][0] = 0.0f; out_acc[mi][nt][1] = 0.0f; }

        const int sg = warp >> 1;
        const int d_warp = warp * 32;
        for (int cc = 0; cc < n_here; cc += 16) {
            {
                const int ci = t >> 4;
                const int pc = t & 15;
                const long long r = (cc + ci < n_here) ? srow[cc + ci] : -1;
                *reinterpret_cast<uint4*>(&u.v.sv[ci][pc * 16]) =
                    (r >= 0) ? __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc) : make_uint4(0u, 0u, 0u, 0u);
            }
            if (t < 64) {
                const int ci = t >> 2;
                const int sgi = t & 3;
                const long long r = (cc + ci < n_here) ? srow[cc + ci] : -1;
                u.v.svs[ci][sgi] = (r >= 0) ? __half2float(__ushort_as_half(__ldg(p.v_scale + r * 4 + sgi))) : 0.0f;
            }
            __syncthreads();

            uint32_t bv[4][2];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = d_warp + nt * 8 + gid;
                const uint32_t v01 = ((uint32_t) (uint8_t) u.v.sv[2 * tig][col]) |
                                     ((uint32_t) (uint8_t) u.v.sv[2 * tig + 1][col] << 8);
                const uint32_t v23 = ((uint32_t) (uint8_t) u.v.sv[8 + 2 * tig][col]) |
                                     ((uint32_t) (uint8_t) u.v.sv[8 + 2 * tig + 1][col] << 8);
                bv[nt][0] = i8x2_to_h2_dec(v01);
                bv[nt][1] = i8x2_to_h2_dec(v23);
            }
            const float vs0 = u.v.svs[2 * tig][sg];
            const float vs1 = u.v.svs[2 * tig + 1][sg];
            const float vs2 = u.v.svs[8 + 2 * tig][sg];
            const float vs3 = u.v.svs[8 + 2 * tig + 1][sg];
            for (int mi = 0; mi < nm; ++mi) {
                const float p0 = sp[mi][gid][cc + 2 * tig] * vs0;
                const float p1 = sp[mi][gid][cc + 2 * tig + 1] * vs1;
                const float p2 = sp[mi][gid][cc + 8 + 2 * tig] * vs2;
                const float p3 = sp[mi][gid][cc + 8 + 2 * tig + 1] * vs3;
                float pmx = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
                pmx = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 1));
                pmx = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 2));
                if (__any_sync(0xffffffffu, pmx > 0.0f)) {
                    int pe = 0;
                    if (pmx > 0.0f) frexpf(pmx, &pe);
                    const float pup = pmx > 0.0f ? ldexpf(1.0f, 14 - pe) : 0.0f;
                    const float pdown = pmx > 0.0f ? ldexpf(1.0f, pe - 14) : 0.0f;
                    const float x0 = p0 * pup, x1 = p1 * pup, x2 = p2 * pup, x3 = p3 * pup;
                    const __half h_0 = __float2half_rn(x0), h_1 = __float2half_rn(x1);
                    const __half h_2 = __float2half_rn(x2), h_3 = __float2half_rn(x3);
                    __half2 hh0 = __halves2half2(h_0, h_1), hh1 = __halves2half2(h_2, h_3);
                    uint32_t pa[4];
                    pa[0] = *reinterpret_cast<uint32_t*>(&hh0);
                    pa[1] = pack_h2_dec(x0 - __half2float(h_0), x1 - __half2float(h_1));
                    pa[2] = *reinterpret_cast<uint32_t*>(&hh1);
                    pa[3] = pack_h2_dec(x2 - __half2float(h_2), x3 - __half2float(h_3));
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        float vc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        mma16816_f16_dec(vc, pa, bv[nt]);
                        out_acc[mi][nt][0] = fmaf(vc[0] + vc[2], pdown, out_acc[mi][nt][0]);
                        out_acc[mi][nt][1] = fmaf(vc[1] + vc[3], pdown, out_acc[mi][nt][1]);
                    }
                }
            }
            __syncthreads();
        }
        for (int mi = 0; mi < nm; ++mi) {
            float* dst = part_acc + (size_t) (m0 + mi) * scratch_stride + ((size_t) slot * G + gid) * HD + d_warp;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                dst[nt * 8 + 2 * tig] = out_acc[mi][nt][0];
                dst[nt * 8 + 2 * tig + 1] = out_acc[mi][nt][1];
            }
        }
    }
#else
    (void) q_; (void) p; (void) shared_ids_; (void) d_shared_n_; (void) steps_; (void) n_kv_heads;
    (void) page_size; (void) scale; (void) part_acc_; (void) part_m_; (void) part_l_;
    (void) n_chunks; (void) n_q; (void) scratch_stride;
    __trap();
#endif
}
#endif
