// qsa: qsa_prompt_attn_v3_k8v4_smem3q4.cuh - smem3q4

#pragma once

#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
// K1 (STRATA_QSA_Q4_I8V3): native m16n8k32 INT8 Tensor Core prompt attention for --kv q4_0 (KV_MODE=4).
// Unpacks 2 consecutive block_q4_0 (36 bytes = 9 x uint32_t coalesced __ldg) straight into exact int8 [-8,+7]
// in XOR-swizzled shared memory (shared K/V buffer -> 17.3 KiB SMEM -> 3+ CTAs/SM), using 16-bit signed split2
// (12 bits finer than 4-bit KV, 33% fewer IMMAs than split3, 0 stack spills) for both QK^T and per-32-scale PV.
struct Smem3Q4 {
    int8_t kv[4][CH2][64];       // warp, cell, 64 dims XOR-swizzled by cell (8 KiB, reused for K then V)
    float sc[4][2][CH2];         // warp, half (0=dims 0..31, 1=dims 32..63), cell (1 KiB, reused K then V)
    float part[4][G][CH2 + 1];   // q.k partials per dim group
    float p[G][CH2 + 1];         // softmax weights
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

__global__ void __launch_bounds__(THREADS, 3)
prompt_attn_i8v3_q4_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                           const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                           float* __restrict__ attn, int cap) {
#if STRATA_PA_SM80
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3Q4& S = *reinterpret_cast<Smem3Q4*>(smem_raw);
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

    // Q quantized into 2 signed 8-bit parts (16-bit exact split2) per (row, 64-dim group)
    uint32_t qa[2][2][4];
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
                int hh[4], ll[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) split2(x[rh][ks][kh][e] * up[rh], hh[e], ll[e]);
                qa[0][ks][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                qa[1][ks][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
            }
    }

    constexpr int Q4_BLKS = HD / QK4_0;
    constexpr int Q4_ROW_BYTES = Q4_BLKS * (int) sizeof(block_q4_0);
    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    auto unpack_q4_i8 = [&](const uint8_t* pool, long long r) {
        int8_t* dst = &S.kv[warp][0][0];
        if (r < 0) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst + swz(lane, 0))  = z;
            *reinterpret_cast<uint4*>(dst + swz(lane, 16)) = z;
            *reinterpret_cast<uint4*>(dst + swz(lane, 32)) = z;
            *reinterpret_cast<uint4*>(dst + swz(lane, 48)) = z;
            S.sc[warp][0][lane] = 0.0f;
            S.sc[warp][1][lane] = 0.0f;
            return;
        }
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(pool + (size_t) r * Q4_ROW_BYTES + (size_t) warp * 36);
        uint32_t raw[9];
#pragma unroll
        for (int k = 0; k < 9; ++k) raw[k] = __ldg(w32 + k);
        S.sc[warp][0][lane] = __half2float(__ushort_as_half((uint16_t) (raw[0] & 0xFFFFu)));
        S.sc[warp][1][lane] = __half2float(__ushort_as_half((uint16_t) (raw[4] >> 16)));
        uint32_t q0[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) q0[j] = __byte_perm(raw[j], raw[j + 1], 0x5432u);
        const uint4 lo0 = make_uint4(
            __vsub4(q0[0] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(q0[1] & 0x0F0F0F0Fu, 0x08080808u),
            __vsub4(q0[2] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(q0[3] & 0x0F0F0F0Fu, 0x08080808u));
        const uint4 hi0 = make_uint4(
            __vsub4((q0[0] >> 4) & 0x0F0F0F0Fu, 0x08080808u), __vsub4((q0[1] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
            __vsub4((q0[2] >> 4) & 0x0F0F0F0Fu, 0x08080808u), __vsub4((q0[3] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
        const uint4 lo1 = make_uint4(
            __vsub4(raw[5] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(raw[6] & 0x0F0F0F0Fu, 0x08080808u),
            __vsub4(raw[7] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(raw[8] & 0x0F0F0F0Fu, 0x08080808u));
        const uint4 hi1 = make_uint4(
            __vsub4((raw[5] >> 4) & 0x0F0F0F0Fu, 0x08080808u), __vsub4((raw[6] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
            __vsub4((raw[7] >> 4) & 0x0F0F0F0Fu, 0x08080808u), __vsub4((raw[8] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
        *reinterpret_cast<uint4*>(dst + swz(lane, 0))  = lo0;
        *reinterpret_cast<uint4*>(dst + swz(lane, 16)) = hi0;
        *reinterpret_cast<uint4*>(dst + swz(lane, 32)) = lo1;
        *reinterpret_cast<uint4*>(dst + swz(lane, 48)) = hi1;
    };

    long long r_cur = row_of(cell_of(lane));
    long long r_nxt = row_of(cell_of(CH2 + lane));
    int cell_nn = cell_of(2 * CH2 + lane);
    __syncthreads();

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    const int8_t* KV = &S.kv[warp][0][0];

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * CH2;
        // 1. Unpack K(ci) into warp's shared buffer and compute QK^T via INT8 m16n8k32 IMMA
        unpack_q4_i8(p.k_q4, r_cur);
        __syncwarp();
#pragma unroll
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            int ch0[4] = {0, 0, 0, 0}, cl0[4] = {0, 0, 0, 0};
            int ch1[4] = {0, 0, 0, 0}, cl1[4] = {0, 0, 0, 0};
            const int cell = nt * 8 + gid;
            {
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(KV + swz(cell, tig * 4));
                b[1] = *reinterpret_cast<const uint32_t*>(KV + swz(cell, 16 + tig * 4));
                imma16832(ch0, qa[0][0], b);
                imma16832(cl0, qa[1][0], b);
            }
            {
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(KV + swz(cell, 32 + tig * 4));
                b[1] = *reinterpret_cast<const uint32_t*>(KV + swz(cell, 48 + tig * 4));
                imma16832(ch1, qa[0][1], b);
                imma16832(cl1, qa[1][1], b);
            }
            const int c = nt * 8 + 2 * tig;
            const float s0a = S.sc[warp][0][c], s0b = S.sc[warp][1][c];
            const float s1a = S.sc[warp][0][c + 1], s1b = S.sc[warp][1][c + 1];
            S.part[warp][gid][c]     = (join2(ch0[0], cl0[0]) * s0a + join2(ch1[0], cl1[0]) * s0b) * qinv[0];
            S.part[warp][gid][c + 1] = (join2(ch0[1], cl0[1]) * s1a + join2(ch1[1], cl1[1]) * s1b) * qinv[0];
            if (gid + 8 < G) {
                S.part[warp][gid + 8][c]     = (join2(ch0[2], cl0[2]) * s0a + join2(ch1[2], cl1[2]) * s0b) * qinv[1];
                S.part[warp][gid + 8][c + 1] = (join2(ch0[3], cl0[3]) * s1a + join2(ch1[3], cl1[3]) * s1b) * qinv[1];
            }
        }
        __syncthreads();

        // 2. Online softmax over the 4 dim groups + unpack V(ci) into S.kv[warp]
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
        unpack_q4_i8(p.v_q4, r_cur);
        __syncthreads();

        // 3. INT8 m16n8k32 IMMA PV in two 32-dim scale halves (exact per-32 q4_0 V scales)
        const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t pa[2][4];
            float pinv[2];
            {
                float a[4][4], mx[2] = {0.0f, 0.0f};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int row = gid + (r & 1) * 8, cb = (r >> 1) * 16 + tig * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float val = row < G ? S.p[row][cb + e] * S.sc[warp][half][cb + e] : 0.0f;
                        a[r][e] = val;
                        mx[r & 1] = fmaxf(mx[r & 1], fabsf(val));
                    }
                }
                float up[2];
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
                    up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
                    pinv[rh] = mx[rh] * (1.0f / 127.0f);
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    int hh[4], ll[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split2(a[r][e] * up[r & 1], hh[e], ll[e]);
                    pa[0][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    pa[1][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                }
            }
            uint32_t bv[2][4];
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t w[4];
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    w[e] = *reinterpret_cast<const uint32_t*>(KV + swz(kh * 16 + tig * 4 + e, half * 32 + gid * 4));
                tr4x4(w[0], w[1], w[2], w[3], &bv[kh][0]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0};
                const uint32_t b[2] = {bv[0][j], bv[1][j]};
                imma16832(ch, pa[0], b);
                imma16832(cl, pa[1], b);
                const int idx = half * 4 + j;
                acc[idx][0] = fmaf(acc[idx][0], a0, join2(ch[0], cl[0]) * pinv[0]);
                acc[idx][1] = fmaf(acc[idx][1], a0, join2(ch[1], cl[1]) * pinv[0]);
                acc[idx][2] = fmaf(acc[idx][2], a1, join2(ch[2], cl[2]) * pinv[1]);
                acc[idx][3] = fmaf(acc[idx][3], a1, join2(ch[3], cl[3]) * pinv[1]);
            }
        }
        __syncwarp();
        r_cur = r_nxt;
        r_nxt = row_of(cell_nn);
        cell_nn = cell_of((ci + 3) * CH2 + lane);
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = gid + 8 < G ? S.lsum[gid + 8] : 0.0f;
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d0 = dim0 + half * 32 + 8 * tig + j;
            const int d1 = d0 + 4;
            const int idx = half * 4 + j;
            attn[(size_t) gid * HD + d0] = acc[idx][0] * i0;
            attn[(size_t) gid * HD + d1] = acc[idx][1] * i0;
            if (gid + 8 < G) {
                attn[(size_t) (gid + 8) * HD + d0] = acc[idx][2] * i1;
                attn[(size_t) (gid + 8) * HD + d1] = acc[idx][3] * i1;
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2; (void) attn; (void) cap;
    __trap();
#endif
}

bool q4_i8v3_enabled() {
    auto flag_on = [](const char* k) -> bool {
        const char* v = std::getenv(k);
        return v && v[0] && v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
    };
    if (flag_on("STRATA_EXACT")) return false;
    const char* v = std::getenv("STRATA_QSA_Q4_I8V3");
    if (v && v[0]) return flag_on("STRATA_QSA_Q4_I8V3");
    return false;   // opt-in: an unmeasured perf path must leave the default launch<4> untouched
}

bool launch_i8v3_q4(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                    const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem3Q4);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        cudaFuncAttributes fa = {};
        if (cudaFuncGetAttributes(&fa, prompt_attn_i8v3_q4_kernel) != cudaSuccess || fa.binaryVersion < 80) {
            cudaGetLastError();
            return false;   // no sm_80+ SASS in this build: fall back to the FP16 mode-4 kernel
        }
        if (cudaFuncSetAttribute(prompt_attn_i8v3_q4_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cudaFuncSetAttribute(prompt_attn_i8v3_q4_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8v3_q4_kernel<<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (i8v3_q4): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#endif


