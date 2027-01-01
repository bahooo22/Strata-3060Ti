// qsa: qsa_prompt_attn_v3_k8v4_smem3k8v4.cuh - smem3k8v4

#pragma once

#if !defined(__HIPCC__)
// PR 3.1 (STRATA_QSA_K8V4_TC): hybrid k8v4 prompt attention using m16n8k32 INT8 Tensor Core QK^T (cp.async pipelined)
// + register-unpacked 4-bit Q4_0 V with pre-scaled hi+lo FP16 m16n8k16 PV.
struct Smem3K8V4 {
    int8_t k[4][CH2][64];        // warp, cell, 64 dims XOR-swizzled by cell (8 KiB)
    __half vh[4][CH2][64 + 8];   // warp, cell, 64 pre-scaled FP16 V dims + 8 pad (18 KiB)
    float sc[4][CH2];            // warp, K scale per cell
    float part[4][G][CH2 + 1];   // q.k partials per dim group
    float p[G][CH2 + 1];         // softmax weights
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

__device__ __forceinline__ void cp_async_wait0() {
#if STRATA_PA_SM80
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__global__ void __launch_bounds__(THREADS, 2)
prompt_attn_i8v3_k8v4_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                             const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                             float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3K8V4& S = *reinterpret_cast<Smem3K8V4*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    // Q quantized into 3 8-bit parts per (row, 64-dim group) for exact m16n8k32 IMMA QK^T
    uint32_t qa[3][2][4];
    float qinv[2];
    {
        float x[2][2][2][4];
        float mx[2] = {0.0f, 0.0f};
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int row = gid + rh * 8;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (row < G) v = *reinterpret_cast<const float4*>(q + (size_t) row * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[rh][ks][kh][0] = v.x; x[rh][ks][kh][1] = v.y; x[rh][ks][kh][2] = v.z; x[rh][ks][kh][3] = v.w;
                    mx[rh] = fmaxf(mx[rh], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
        }
        float up[2];
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
            qinv[rh] = mx[rh] * (1.0f / 127.0f);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int rh = r & 1, kh = r >> 1;
                int hh[4], ll[4], mm[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) split3(x[rh][ks][kh][e] * up[rh], hh[e], ll[e], mm[e]);
                qa[0][ks][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                qa[1][ks][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                qa[2][ks][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
            }
    }

    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    auto issue_k = [&](long long r) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
            cp_async16(&S.k[warp][0][0] + swz(cell, pc * 16), p.k_q + off, ok);
        }
        S.sc[warp][lane] = r >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
    };

    constexpr int Q4_BLKS = HD / QK4_0;
    constexpr int Q4_ROW_BYTES = Q4_BLKS * (int) sizeof(block_q4_0);
    auto unpack_v_q4 = [&](long long r) {
        __half* dst = &S.vh[warp][lane][0];
        if (r < 0) {
            uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int i = 0; i < 8; ++i) reinterpret_cast<uint4*>(dst)[i] = z;
            return;
        }
        // 2 consecutive block_q4_0 = 36 bytes = 9 x uint32_t (4-byte aligned since Q4_ROW_BYTES=144, warp*36 % 4 == 0).
        // Cuts 18 x 16-bit global loads to 9 x 32-bit loads and writes 16 packed __half2 SMEM stores (bit-exact RN-FP16).
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(p.v_q4 + (size_t) r * Q4_ROW_BYTES + (size_t) warp * 36);
        uint32_t raw[9];
#pragma unroll
        for (int k = 0; k < 9; ++k) raw[k] = __ldg(w32 + k);
        const float d0 = __half2float(__ushort_as_half((uint16_t) (raw[0] & 0xFFFFu)));
        const float d1 = __half2float(__ushort_as_half((uint16_t) (raw[4] >> 16)));
        __half2* out2 = reinterpret_cast<__half2*>(dst);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q0 = __byte_perm(raw[j], raw[j + 1], 0x5432u);
            const uint8_t b0 = (uint8_t) (q0 & 0xFFu), b1 = (uint8_t) ((q0 >> 8) & 0xFFu);
            const uint8_t b2 = (uint8_t) ((q0 >> 16) & 0xFFu), b3 = (uint8_t) (q0 >> 24);
            out2[2 * j]         = __float22half2_rn(make_float2((float) ((int) (b0 & 0x0Fu) - 8) * d0, (float) ((int) (b1 & 0x0Fu) - 8) * d0));
            out2[2 * j + 1]     = __float22half2_rn(make_float2((float) ((int) (b2 & 0x0Fu) - 8) * d0, (float) ((int) (b3 & 0x0Fu) - 8) * d0));
            out2[2 * j + 8]     = __float22half2_rn(make_float2((float) ((int) (b0 >> 4) - 8) * d0, (float) ((int) (b1 >> 4) - 8) * d0));
            out2[2 * j + 8 + 1] = __float22half2_rn(make_float2((float) ((int) (b2 >> 4) - 8) * d0, (float) ((int) (b3 >> 4) - 8) * d0));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q1 = raw[5 + j];
            const uint8_t b0 = (uint8_t) (q1 & 0xFFu), b1 = (uint8_t) ((q1 >> 8) & 0xFFu);
            const uint8_t b2 = (uint8_t) ((q1 >> 16) & 0xFFu), b3 = (uint8_t) (q1 >> 24);
            out2[16 + 2 * j]         = __float22half2_rn(make_float2((float) ((int) (b0 & 0x0Fu) - 8) * d1, (float) ((int) (b1 & 0x0Fu) - 8) * d1));
            out2[16 + 2 * j + 1]     = __float22half2_rn(make_float2((float) ((int) (b2 & 0x0Fu) - 8) * d1, (float) ((int) (b3 & 0x0Fu) - 8) * d1));
            out2[16 + 2 * j + 8]     = __float22half2_rn(make_float2((float) ((int) (b0 >> 4) - 8) * d1, (float) ((int) (b1 >> 4) - 8) * d1));
            out2[16 + 2 * j + 8 + 1] = __float22half2_rn(make_float2((float) ((int) (b2 >> 4) - 8) * d1, (float) ((int) (b3 >> 4) - 8) * d1));
        }
    };

    long long r_cur = row_of(cell_of(lane));
    long long r_nxt = row_of(cell_of(CH2 + lane));
    int cell_nn = cell_of(2 * CH2 + lane);
    if (n_chunks > 0) {
        issue_k(r_cur);
        cp_async_commit();
    }
    __syncthreads();

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    const int8_t* K = &S.k[warp][0][0];

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * CH2;
        const bool more = ci + 1 < n_chunks;
        cp_async_wait0();
        __syncwarp();
        // 1. INT8 m16n8k32 IMMA QK^T
#pragma unroll
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
            const int cell = nt * 8 + gid;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + tig * 4));
                b[1] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + 16 + tig * 4));
                imma16832(ch, qa[0][ks], b);
                imma16832(cl, qa[1][ks], b);
                imma16832_us(cm, qa[2][ks], b);
            }
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[warp][c], s1 = S.sc[warp][c + 1];
            S.part[warp][gid][c] = join3(ch[0], cl[0], cm[0]) * qinv[0] * s0;
            S.part[warp][gid][c + 1] = join3(ch[1], cl[1], cm[1]) * qinv[0] * s1;
            if (gid + 8 < G) {
                S.part[warp][gid + 8][c] = join3(ch[2], cl[2], cm[2]) * qinv[1] * s0;
                S.part[warp][gid + 8][c + 1] = join3(ch[3], cl[3], cm[3]) * qinv[1] * s1;
            }
        }
        __syncwarp();
        if (more) {
            issue_k(r_nxt);
            cp_async_commit();
        }
        __syncthreads();
        // 2. Online softmax over the 4 dim groups
        if (t < G * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = c0 + c < n ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * scale_log2
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        // Unpack V(ci) in parallel with next-chunk K cp.async (separate SMEM buffer S.vh)
        unpack_v_q4(r_cur);
        __syncthreads();

        // 3. Pre-scaled FP16 PV via hi+lo m16n8k16 MMA
        uint32_t pah[2][4], pal[2][4];
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k0 = ks * 16 + 2 * tig;
            const int k1 = k0 + 8;
            auto pack_hl = [&](int row, int kc, uint32_t& hi_out, uint32_t& lo_out) {
                const float v0 = row < G ? S.p[row][kc] : 0.0f;
                const float v1 = row < G ? S.p[row][kc + 1] : 0.0f;
                const __half h0 = __float2half_rn(v0), h1 = __float2half_rn(v1);
                const __half l0 = __float2half_rn(v0 - __half2float(h0));
                const __half l1 = __float2half_rn(v1 - __half2float(h1));
                const __half2 h2 = __halves2half2(h0, h1);
                const __half2 l2 = __halves2half2(l0, l1);
                hi_out = *reinterpret_cast<const uint32_t*>(&h2);
                lo_out = *reinterpret_cast<const uint32_t*>(&l2);
            };
            pack_hl(gid,     k0, pah[ks][0], pal[ks][0]);
            pack_hl(gid + 8, k0, pah[ks][1], pal[ks][1]);
            pack_hl(gid,     k1, pah[ks][2], pal[ks][2]);
            pack_hl(gid + 8, k1, pah[ks][3], pal[ks][3]);
        }
        const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int dn = j * 8 + gid;
            float pv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int k0 = ks * 16 + 2 * tig;
                const int k1 = k0 + 8;
                const __half2 b0h = __halves2half2(S.vh[warp][k0][dn], S.vh[warp][k0 + 1][dn]);
                const __half2 b1h = __halves2half2(S.vh[warp][k1][dn], S.vh[warp][k1 + 1][dn]);
                const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(&b0h), *reinterpret_cast<const uint32_t*>(&b1h)};
                mma16816(pv, pah[ks], b);
                mma16816(pv, pal[ks], b);
            }
            acc[j][0] = fmaf(acc[j][0], a0, pv[0]);
            acc[j][1] = fmaf(acc[j][1], a0, pv[1]);
            acc[j][2] = fmaf(acc[j][2], a1, pv[2]);
            acc[j][3] = fmaf(acc[j][3], a1, pv[3]);
        }
        r_cur = r_nxt;
        r_nxt = row_of(cell_nn);
        cell_nn = cell_of((ci + 3) * CH2 + lane);
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = gid + 8 < G ? S.lsum[gid + 8] : 0.0f;
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d0 = dim0 + j * 8 + 2 * tig;
        attn[(size_t) gid * HD + d0]     = acc[j][0] * i0;
        attn[(size_t) gid * HD + d0 + 1] = acc[j][1] * i0;
        if (gid + 8 < G) {
            attn[(size_t) (gid + 8) * HD + d0]     = acc[j][2] * i1;
            attn[(size_t) (gid + 8) * HD + d0 + 1] = acc[j][3] * i1;
        }
    }
}

bool k8v4_tc_enabled() {
    auto flag_on = [](const char* k) -> bool {
        const char* v = std::getenv(k);
        return v && v[0] && v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
    };
    if (flag_on("STRATA_EXACT") || flag_on("STRATA_Q4_ARCH_EXACT") || flag_on("STRATA_QSA_K8V4_TC_EXACT")) return false;
    const char* v = std::getenv("STRATA_QSA_K8V4_TC");
    if (v && v[0]) return flag_on("STRATA_QSA_K8V4_TC");
    return flag_on("STRATA_Q4_ARCH");
}

bool launch_i8v3_k8v4(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                      const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem3K8V4);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_i8v3_k8v4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cudaFuncSetAttribute(prompt_attn_i8v3_k8v4_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8v3_k8v4_kernel<<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (i8v3_k8v4): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#endif

