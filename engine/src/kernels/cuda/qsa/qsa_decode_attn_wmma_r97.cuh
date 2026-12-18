// qsa: qsa_decode_attn - the __HIPCC__ && !gfx906 guard block: attn_chunk_wmma_r97_kernel and its gfx1200 inner block.

#pragma once

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// gfx1201 Wave32 16x16x16 FP16->FP32 WMMA QSA decode attention chunk kernel (4 waves = 128 threads, 23 KB LDS, 0 spills).
// 100% coalesced 32-lane-per-cell K & V staging + 4-wave K-parallel Q@K^T WMMA + transposed uint4 P@V WMMA.
template <int KV_MODE>
__global__ void __launch_bounds__(128) attn_chunk_wmma_r97_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_chunks, int cap = 0, long long scratch_stride = 0) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
    using f32x8_t = float __attribute__((ext_vector_type(8)));

    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;

    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int slot = kvh * n_chunks + chunk;
    const int c0_blk = chunk * CHUNK;
    const int tid = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    if (c0_blk >= n_ids) {
        if (tid < G) { part_m[slot * G + tid] = -FLT_MAX; part_l[slot * G + tid] = 0.0f; }
        for (int i = tid; i < G * HD; i += 128) part_acc[(size_t) slot * G * HD + i] = 0.0f;
        return;
    }
    const int n_here = min(CHUNK, n_ids - c0_blk);

    union SmemWmmaR97 {
        struct {
            _Float16 q[16][HD + 8];      // 8,448 B
            _Float16 kv[16][HD + 8];     // 8,448 B
            float part[4][G][16];        // 3,072 B
        } qk;                            // 19,968 B
        struct {
            _Float16 vt[HD][24];         // 12,288 B (stride 24 -> 0 bank conflicts on uint4 reads)
            _Float16 p[16][CHUNK + 8];   // 2,304 B
        } pv;                            // 14,592 B
    };
    __shared__ __align__(16) SmemWmmaR97 sm;
    __shared__ float sp[G][CHUNK];       // 3,072 B
    __shared__ long long srow[CHUNK];    // 512 B

    // 1. Load Q[0..G-1][0..HD-1] -> sm.qk.q[16][HD+8] (zero-pad rows G..15) and resolve srow[0..CHUNK-1].
    const float* qkvh = q + (size_t) (kvh * G) * HD;
    for (int i = tid; i < G * (HD / 4); i += 128) {
        const int hr = i / (HD / 4);
        const int d4 = (i % (HD / 4)) * 4;
        const float4 qv = *reinterpret_cast<const float4*>(qkvh + (size_t) hr * HD + d4);
        sm.qk.q[hr][d4 + 0] = (_Float16) qv.x;
        sm.qk.q[hr][d4 + 1] = (_Float16) qv.y;
        sm.qk.q[hr][d4 + 2] = (_Float16) qv.z;
        sm.qk.q[hr][d4 + 3] = (_Float16) qv.w;
    }
    for (int i = tid; i < (16 - G) * (HD / 8); i += 128) {
        const int hr = G + i / (HD / 8);
        const int d8 = (i % (HD / 8)) * 8;
        *reinterpret_cast<uint4*>(&sm.qk.q[hr][d8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < CHUNK) {
        long long r = -1;
        if (tid < n_here) {
            const int cell = ids[c0_blk + tid];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[tid] = r;
    }
    __syncthreads();

    // 2. Scores S[G, CHUNK] = Q[G, HD] @ K[CHUNK, HD]^T via 100% coalesced K staging + 4-wave K-parallel WMMA.
    for (int c0 = 0; c0 < CHUNK; c0 += 16) {
        if (c0 >= n_here) {
            for (int idx = tid; idx < G * 16; idx += 128) {
                const int h = idx >> 4;
                const int lc = idx & 15;
                sp[h][c0 + lc] = -FLT_MAX;
            }
            continue;
        }
        // Coalesced burst load of 16 cells x 256 dims of K (32 lanes per cell across d8 = 0..248)
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            const int lc = idx >> 5;
            const int d8 = (idx & 31) * 8;
            const int c = c0 + lc;
            const long long r = (c < n_here) ? srow[c] : -1LL;
            if (r >= 0) {
                float k8[8];
                load8<KV_MODE>(p, false, r, d8, k8);
#pragma unroll
                for (int j = 0; j < 8; ++j) sm.qk.kv[lc][d8 + j] = (_Float16) k8[j];
            } else {
                *reinterpret_cast<uint4*>(&sm.qk.kv[lc][d8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // Each wave owns 64 dims (4 WMMAs): d0 = wave*64 + dt*16
        f32x8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d0 = wave * 64 + dt * 16;
            const uint4 qa_u = *reinterpret_cast<const uint4*>(&sm.qk.q[l16][d0 + hi * 8]);
            const uint4 kb_u = *reinterpret_cast<const uint4*>(&sm.qk.kv[l16][d0 + hi * 8]);
            const uint32_t qa_w[4] = {qa_u.x, qa_u.y, qa_u.z, qa_u.w};
            const uint32_t kb_w[4] = {kb_u.x, kb_u.y, kb_u.z, kb_u.w};
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                __builtin_bit_cast(f16x8_t, qa_w), __builtin_bit_cast(f16x8_t, kb_w), acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = hi * 8 + i;
            if (h < G) sm.qk.part[wave][h][l16] = acc[i];
        }
        __syncthreads();

        for (int idx = tid; idx < G * 16; idx += 128) {
            const int h = idx >> 4;
            const int lc = idx & 15;
            const int c = c0 + lc;
            const bool ok = (c < n_here && srow[c] >= 0);
            const float sum = (sm.qk.part[0][h][lc] + sm.qk.part[1][h][lc]) +
                              (sm.qk.part[2][h][lc] + sm.qk.part[3][h][lc]);
            sp[h][c] = ok ? (sum * scale) : -FLT_MAX;
        }
        __syncthreads();
    }

    // 3. Exact FP32 softmax -> sm.pv.p[16][CHUNK+8] (sm.qk is now dead!)
    for (int h = wave; h < G; h += 4) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x<true>(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sm.pv.p[h][lane] = (_Float16) ea;
        sm.pv.p[h][lane + 32] = (_Float16) eb;
        const float l = warp_sum_x<true>(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    for (int i = tid; i < (16 - G) * (CHUNK / 8); i += 128) {
        const int hr = G + i / (CHUNK / 8);
        const int c8 = (i % (CHUNK / 8)) * 8;
        *reinterpret_cast<uint4*>(&sm.pv.p[hr][c8]) = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    // 4. Value sum O[G, HD] = P[G, CHUNK] @ V[CHUNK, HD] via coalesced V staging + transposed uint4 WMMA.
    f32x8_t o_acc[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) o_acc[dt] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int c0 = 0; c0 < n_here; c0 += 16) {
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            const int lc = idx >> 5;
            const int d8 = (idx & 31) * 8;
            const int c = c0 + lc;
            const long long r = (c < n_here) ? srow[c] : -1LL;
            if (r >= 0) {
                float v8[8];
                load8<KV_MODE>(p, true, r, d8, v8);
#pragma unroll
                for (int j = 0; j < 8; ++j) sm.pv.vt[d8 + j][lc] = (_Float16) v8[j];
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) sm.pv.vt[d8 + j][lc] = (_Float16) 0;
            }
        }
        __syncthreads();

        const uint4 pa_u = *reinterpret_cast<const uint4*>(&sm.pv.p[l16][c0 + hi * 8]);
        const uint32_t pa_w[4] = {pa_u.x, pa_u.y, pa_u.z, pa_u.w};
        const f16x8_t ap = __builtin_bit_cast(f16x8_t, pa_w);

#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d_col = wave * 64 + dt * 16 + l16;
            const uint4 vb_u = *reinterpret_cast<const uint4*>(&sm.pv.vt[d_col][hi * 8]);
            const uint32_t vb_w[4] = {vb_u.x, vb_u.y, vb_u.z, vb_u.w};
            o_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(ap, __builtin_bit_cast(f16x8_t, vb_w), o_acc[dt]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int d_col = wave * 64 + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = hi * 8 + i;
            if (h < G) part_acc[((size_t) slot * G + h) * HD + d_col] = o_acc[dt][i];
        }
    }
#else
    (void)q; (void)p; (void)ids; (void)step; (void)n_kv_heads; (void)page_size; (void)scale;
    (void)part_acc; (void)part_m; (void)part_l; (void)n_chunks; (void)cap; (void)scratch_stride;
#endif
}
#endif
