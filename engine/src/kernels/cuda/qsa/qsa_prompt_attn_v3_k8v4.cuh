// qsa: v3 k8v4 (STRATA_QSA_K8V4_TC) - Smem3K8V4, the hybrid m16n8k32 INT8 TC + 4-bit Q4_0 V prompt attention kernel, k8v4_tc_enabled and launch_i8v3_k8v4, inside their own !__HIPCC__ guard.

#pragma once

#if !defined(__HIPCC__) && defined(STRATA_Q4_OPT)
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

template<bool Gated>
__global__ void __launch_bounds__(THREADS, 3) staged_attention(const float* __restrict__ q, QsaAttnPools p,
                                                                      const int32_t* __restrict__ ids,
                                                                      const int32_t* __restrict__ steps, int,
                                                                      int, float scale_log2,
                                                                      float* __restrict__ attn, int cap, const float* __restrict__ qf, uint16_t* __restrict__ o16, int ld) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    constexpr int page_size=4,n_kv_heads=2;
    static_assert(G==8);
    Stripe& S = *reinterpret_cast<Stripe*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if constexpr(!Gated) attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;
    static_assert(G==8 && CH2==32);
    float run_max=-INFINITY, run_sum=0.0f;

    // q: rows gid / gid + 8 (heads; 12..15 are pad), this warp's 64 dims as the A fragments of two k-steps of 32,
    // three 8-bit parts with a scale per (row, 64-dim group)
    constexpr bool HALF_G = (G <= 8);
    // When G <= 8, rows 8..15 of m16n8k32 are unused; pack h (rows 0..7) + l (rows 8..15) into qa[0]
    // and m (rows 0..7) into qa[1], cutting 1/3 of all IMMAs and eliminating stack spills (0-ULP bit-exact).
    uint32_t qa[HALF_G ? 2 : 3][2][4];
    float qinv[HALF_G ? 1 : 2];
    {
        float x[HALF_G ? 1 : 2][2][2][4];
        float mx[HALF_G ? 1 : 2];
#pragma unroll
        for (int rh = 0; rh < (HALF_G ? 1 : 2); ++rh) {
            mx[rh] = 0.0f;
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
        float up[HALF_G ? 1 : 2];
#pragma unroll
        for (int rh = 0; rh < (HALF_G ? 1 : 2); ++rh) {
            up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
            qinv[rh] = mx[rh] * (1.0f / 127.0f);
        }
        if constexpr (HALF_G) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(x[0][ks][kh][e] * up[0], hh[e], ll[e], mm[e]);
                    qa[0][ks][kh * 2 + 0] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    qa[0][ks][kh * 2 + 1] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    qa[1][ks][kh * 2 + 0] = pack4(mm[0], mm[1], mm[2], mm[3]);
                    qa[1][ks][kh * 2 + 1] = 0u;
                }
            }
        } else {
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
    }

    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> int {
        if (cell < 0) return -1;
        const int page = (int) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    // this warp's 64-dim slice of K (kv = 0) or V (1) of the chunk whose rows the lanes hold, and the cells' scales
    auto issue = [&](int r, int kv) {
        const int8_t* pool = kv == 0 ? p.k_q : p.v_q;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const int rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
            cp_async16(&S.kv[warp][kv][0][0] + swz(cell, pc * 16), pool + off, ok);
        }
        const uint16_t* sc = kv == 0 ? p.k_scale : p.v_scale;
        S.sc[warp][kv][lane] = r >= 0 ? __half2float(__ushort_as_half(__ldg(sc + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
    };
    int r_nxt = row_of(cell_of(lane));   // chunk 0
    issue(r_nxt, 0);
    cp_async_commit();
    issue(r_nxt, 1);
    cp_async_commit();
    r_nxt = row_of(cell_of(CH2 + lane));       // chunk 1
    int cell_nn = cell_of(2 * CH2 + lane);     // chunk 2
    __syncthreads();

    float acc[8][HALF_G ? 2 : 4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f;
        if constexpr (!HALF_G) { acc[j][2] = 0.0f; acc[j][3] = 0.0f; }
    }
    const int8_t* K = &S.kv[warp][0][0][0];
    const int8_t* V = &S.kv[warp][1][0][0];

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * CH2;
        const bool more = ci + 1 < n_chunks;
        cp_async_wait1();   // K(ci) is in (pending: V(ci))
        __syncwarp();
        // q.k over this warp's 64 dims: n-tile nt holds cells nt * 8 .. + 7 (column n = cell nt * 8 + n)
#pragma unroll 1
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            const int cell = nt * 8 + gid;
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[warp][0][c], s1 = S.sc[warp][0][c + 1];
            if constexpr (HALF_G) {
                int chl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + tig * 4));
                    b[1] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + 16 + tig * 4));
                    imma16832(chl, qa[0][ks], b);
                    imma16832_us(cm, qa[1][ks], b);
                }
                const float x0=join3(chl[0], chl[2], cm[0]) * qinv[0] * s0;
                const float x1=join3(chl[1], chl[3], cm[1]) * qinv[0] * s1;
                *reinterpret_cast<float2*>(&S.part[warp][gid][c ^ ((gid & 3)<<3)])=make_float2(x0,x1);
            } else {
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + tig * 4));
                    b[1] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + 16 + tig * 4));
                    imma16832(ch, qa[0][ks], b);
                    imma16832(cl, qa[1][ks], b);
                    imma16832_us(cm, qa[2][ks], b);
                }
                S.part[warp][gid][c] = join3(ch[0], cl[0], cm[0]) * qinv[0] * s0;
                S.part[warp][gid][c + 1] = join3(ch[1], cl[1], cm[1]) * qinv[0] * s1;
                if (gid + 8 < G) {
                    S.part[warp][gid + 8][c] = join3(ch[2], cl[2], cm[2]) * qinv[1] * s0;
                    S.part[warp][gid + 8][c + 1] = join3(ch[3], cl[3], cm[3]) * qinv[1] * s1;
                }
            }
        }
        __syncwarp();   // every lane has read K(ci) and its scales
        if (more) issue(r_nxt, 0);
        cp_async_commit();
        __syncthreads();
        if (t < 64) {
            const int r=t>>3, sub=t&7;
            const int where=(sub^((r&3)<<1))*4;
            float4 u[4];
#pragma unroll
            for (int k=0;k<4;k++) u[k]=*reinterpret_cast<const float4*>(&S.part[k][r][where]);
            float x[4]={
                (((u[0].x+u[1].x)+u[2].x)+u[3].x)*scale_log2,
                (((u[0].y+u[1].y)+u[2].y)+u[3].y)*scale_log2,
                (((u[0].z+u[1].z)+u[2].z)+u[3].z)*scale_log2,
                (((u[0].w+u[1].w)+u[2].w)+u[3].w)*scale_log2};
            float mx=-INFINITY;
#pragma unroll
            for(int j=0;j<4;j++){
                if(c0+sub*4+j>=n)x[j]=-INFINITY;
                mx=fmaxf(mx,x[j]);
            }
#pragma unroll
            for(int o=1;o<8;o<<=1)mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,o));
            const float m_new=fmaxf(run_max,mx);
            float sum=0.0f,pr[4];
#pragma unroll
            for(int j=0;j<4;j++){
                pr[j]=x[j]==-INFINITY?0.0f:exp2f(x[j]-m_new);
                sum+=pr[j];
            }
            *reinterpret_cast<float4*>(&S.p[r][(sub^((r&1)<<2))*4])=make_float4(pr[0],pr[1],pr[2],pr[3]);
#pragma unroll
            for(int o=1;o<8;o<<=1)sum+=__shfl_xor_sync(0xffffffffu,sum,o);
            if(sub==0){
                const float a=run_max==-INFINITY?0.0f:exp2f(run_max-m_new);
                S.alpha[r]=a;
                run_sum=fmaf(run_sum,a,sum);
            }
            run_max=m_new;
        }
        __syncthreads();
        cp_async_wait1();   // V(ci) is in (pending: K(ci + 1))
        __syncwarp();
        // p.v over this warp's 64 dims: A = p * v_scale (rows gid / gid + 8, k = the chunk's 32 cells) in three parts
        // scaled per row; B = V (k = cells, n-tile j column n = dim n * 8 + j)
        {
            uint32_t pa[HALF_G ? 2 : 3][4];
            float pinv[HALF_G ? 1 : 2];
            if constexpr (HALF_G) {
                float a[2][4], mx = 0.0f;
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int cb=kh*16+tig*4;
                    const float4 p4=*reinterpret_cast<float4*>(&S.p[gid][cb ^ ((gid&1)<<4)]);
                    const float4 v4=*reinterpret_cast<float4*>(&S.sc[warp][1][cb]);
                    a[kh][0]=p4.x*v4.x;a[kh][1]=p4.y*v4.y;
                    a[kh][2]=p4.z*v4.z;a[kh][3]=p4.w*v4.w;
#pragma unroll
                    for(int j=0;j<4;j++)mx=fmaxf(mx,a[kh][j]);
                }
#pragma unroll
                for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float up = mx > 0.0f ? 127.0f / mx : 0.0f;
                pinv[0] = mx * (1.0f / 127.0f);
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(a[kh][e] * up, hh[e], ll[e], mm[e]);
                    pa[0][kh * 2 + 0] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    pa[0][kh * 2 + 1] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    pa[1][kh * 2 + 0] = pack4(mm[0], mm[1], mm[2], mm[3]);
                    pa[1][kh * 2 + 1] = 0u;
                }
            } else {
                float a[4][4], mx[2] = {0.0f, 0.0f};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int row = gid + (r & 1) * 8, cb = (r >> 1) * 16 + tig * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        a[r][e] = row < G ? S.p[row][cb + e] * S.sc[warp][1][cb + e] : 0.0f;
                        mx[r & 1] = fmaxf(mx[r & 1], a[r][e]);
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
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(a[r][e] * up[r & 1], hh[e], ll[e], mm[e]);
                    pa[0][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    pa[1][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    pa[2][r] = pack4(mm[0], mm[1], mm[2], mm[3]);
                }
            }
            uint32_t bv[2][8];
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t lo[4], hi[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const uint2 w = *reinterpret_cast<const uint2*>(V + swz(kh * 16 + tig * 4 + e, gid * 8));
                    lo[e] = w.x;
                    hi[e] = w.y;
                }
                tr4x4(lo[0], lo[1], lo[2], lo[3], &bv[kh][0]);
                tr4x4(hi[0], hi[1], hi[2], hi[3], &bv[kh][4]);
            }
            __syncwarp();
            if (more) issue(r_nxt, 1);
            cp_async_commit();
            const float a0 = S.alpha[gid];
            if constexpr (HALF_G) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int chl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                    const uint32_t b[2] = {bv[0][j], bv[1][j]};
                    imma16832(chl, pa[0], b);
                    imma16832_us(cm, pa[1], b);
                    acc[j][0] = fmaf(acc[j][0], a0, join3(chl[0], chl[2], cm[0]) * pinv[0]);
                    acc[j][1] = fmaf(acc[j][1], a0, join3(chl[1], chl[3], cm[1]) * pinv[0]);
                }
            } else {
                const float a1 = S.alpha[gid + 8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                    const uint32_t b[2] = {bv[0][j], bv[1][j]};
                    imma16832(ch, pa[0], b);
                    imma16832(cl, pa[1], b);
                    imma16832_us(cm, pa[2], b);
                    acc[j][0] = fmaf(acc[j][0], a0, join3(ch[0], cl[0], cm[0]) * pinv[0]);
                    acc[j][1] = fmaf(acc[j][1], a0, join3(ch[1], cl[1], cm[1]) * pinv[0]);
                    acc[j][2] = fmaf(acc[j][2], a1, join3(ch[2], cl[2], cm[2]) * pinv[1]);
                    acc[j][3] = fmaf(acc[j][3], a1, join3(ch[3], cl[3], cm[3]) * pinv[1]);
                }
            }
        }
        r_nxt = row_of(cell_nn);
        cell_nn = cell_of((ci + 3) * CH2 + lane);
    }
    if(t<64 && !(t&7))S.lsum[t>>3]=run_sum;
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = gid + 8 < G ? S.lsum[gid + 8] : 0.0f;
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {   // column 2 * tig is dim 16 * tig + j, column 2 * tig + 1 dim 16 * tig + 8 + j
        const int d0 = dim0 + 16 * tig + j, d1 = d0 + 8;
        const float r0=acc[j][0]*i0, r1=acc[j][1]*i0;
        if constexpr(Gated){
            const int h=kvh*G+gid;
            const float *gates=qf+((size_t)qi*n_head+h)*2*HD+HD;
            uint16_t *out=o16+(size_t)qi*ld+h*HD;
            out[d0]=__half_as_ushort(__float2half_rn(r0*(1.0f/(1.0f+expf(-gates[d0])))));
            out[d1]=__half_as_ushort(__float2half_rn(r1*(1.0f/(1.0f+expf(-gates[d1])))));
        } else {
            attn[(size_t)gid*HD+d0]=r0;
            attn[(size_t)gid*HD+d1]=r1;
        }
    }
}




#endif
bool launch_i8v3(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem3);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_i8v3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        // the shared-memory side of the L1 split as large as it goes, so three blocks fit an SM
        cudaFuncSetAttribute(prompt_attn_i8v3_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8v3_kernel<<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (v3): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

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


#if !defined(__HIPCC__)
// R36 (P4, STRATA_PA_I8_TR=1..4, G == 8, sm_80+): transposed native mma.m16n8k32 (129.6 TOPS vs 64.8 TOPS m8n8k16)
// single-query 24-bit INT8 KV prompt attention.
//   - K * Q^T: A = K[16,32] (2 m-tiles) x B = Q[8,32] (all G=8 heads) -> 12 native m16n8k32 instead of 48 m8n8k16.
//   - V^T * P^T: A = V^T[16,32] (4 m-tiles covering 64 dims) x B = P^T[8,32] -> 12 native m16n8k32 instead of 48 m8n8k16.
//   - Unsigned 24-bit split3_u on non-negative P * v_scale (2x finer resolution, half the ALU, s8*u8 MMA).
//   - Non-blocking k_scale / v_scale prefetch into registers overlapped with cp.async + compute.
//   - Power-of-two page_size shift/mask, 32-bit row shuffles, 0-bank-conflict float4 S.part[36] / S.p[48] (4 CTAs/SM).
//   - Mode 1: cp.async.cg no-swz | Mode 2: cp.async.ca + 4-CTA/SM swizzle | Mode 3: cp.async.ca no-swz | Mode 4: cg + swz.
template <bool USE_CA>
__device__ __forceinline__ void cp_async16_tr(void* smem, const void* gmem, bool valid) {
#if !STRATA_PA_SM80
    (void) smem; (void) gmem; (void) valid;
    __trap();
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    if constexpr (USE_CA) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
    }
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
[[maybe_unused]] __device__ __forceinline__ uint32_t swz_p2t(int row, int c16) {
    return (uint32_t) ((row << 6) | (((c16 ^ ((row >> 1) & 3) ^ ((row >> 3) & 1)) & 3) << 4));
}
__device__ __forceinline__ float pa_rcp_exact(float d) {
#if STRATA_PA_SM80
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    r = fmaf(r, fmaf(-d, r, 1.0f), r);
    return fmaf(r, fmaf(-d, r, 1.0f), r);
#else
    return 1.0f / d;
#endif
}
__device__ __forceinline__ void split3_u(float x_u24, uint32_t& h, uint32_t& l, uint32_t& m) {
    const uint32_t X = min(__float2uint_rn(x_u24), 0x00ffffffu);
    h = X >> 16;
    l = (X >> 8) & 255u;
    m = X & 255u;
}
__device__ __forceinline__ uint32_t pack4_u(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return a | (b << 8) | (c << 16) | (d << 24);
}
struct Smem3Tr {
    int8_t kv[4][2][CH2][64];   // 16,384 B
    float part[4][8][36];       //  4,608 B (0-bank-conflict STS.32 & float4 LDS.128)
    float p[8][48];             //  1,536 B (0-bank-conflict float4 STS.128 & LDS.128)
    float alpha[8];             //     32 B
    float lsum[8];              //     32 B
    float mrow[8];              //     32 B
};

template <bool GATED = false, bool USE_CA = false>
__global__ void __launch_bounds__(THREADS, 4) prompt_attn_i8v3_tr_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
    int n_kv_heads, int page_size, float scale_log2, float* __restrict__ attn, int cap, int nb, int swz_wave, int n_sms,
    const float* __restrict__ gate_qf = nullptr, uint16_t* __restrict__ gate_o16 = nullptr, int gate_ld = 0,
    const float* __restrict__ gate_ws = nullptr, const float* __restrict__ gate_xs = nullptr) {
#if STRATA_PA_SM80
    if constexpr (G != 8) {
        return;
    } else {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        Smem3Tr& S = *reinterpret_cast<Smem3Tr*>(smem_raw);
        int qi = (int) blockIdx.x;
        if (swz_wave > 0) {
            const int full_end = (nb / swz_wave) * swz_wave;
            if (qi < full_end) {
                const int wave = qi / swz_wave;
                const int rem = qi - wave * swz_wave;
                const int sm = rem % n_sms;
                const int slot = rem / n_sms;
                qi = wave * swz_wave + sm * 4 + slot;
            }
        }
        const int kvh = (int) blockIdx.y;
        const int n_head = n_kv_heads * G;
        q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        if constexpr (!GATED) attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        ids += (size_t) qi * cap;
        const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int gid = lane >> 2, tig = lane & 3;
        const int dim0 = warp * 64;
        if (t < 8) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

        // Q: head gid, warp's 64 dims -> B fragments of m16n8k32 for 2 k-steps (3 parts: s8, s8, u8)
        uint32_t qa[3][2][2];
        float qinv;
        {
            float x[2][2][4];
            float mx = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const float4 v = *reinterpret_cast<const float4*>(q + (size_t) gid * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[ks][kh][0] = v.x; x[ks][kh][1] = v.y; x[ks][kh][2] = v.z; x[ks][kh][3] = v.w;
                    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float up = mx > 1e-30f ? 127.0f * pa_rcp_exact(mx) : 0.0f;
            qinv = mx * (1.0f / 127.0f);
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(x[ks][kh][e] * up, hh[e], ll[e], mm[e]);
                    qa[0][ks][kh] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    qa[1][ks][kh] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    qa[2][ks][kh] = pack4(mm[0], mm[1], mm[2], mm[3]);
                }
        }
        const float qinv_0 = __shfl_sync(0xffffffffu, qinv, (2 * tig) * 4);
        const float qinv_1 = __shfl_sync(0xffffffffu, qinv, (2 * tig + 1) * 4);

        const int n_chunks = (n + CH2 - 1) / CH2;
        const bool pow2_pg = (page_size & (page_size - 1)) == 0;
        const int pg_shift = __ffs(page_size) - 1;
        const int pg_mask = page_size - 1;
        auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
        auto row_of = [&](int cell) -> int32_t {
            if (cell < 0) return -1;
            const int pg_idx = pow2_pg ? (cell >> pg_shift) : (int) ((unsigned) cell / (unsigned) page_size);
            const int pg_off = pow2_pg ? (cell & pg_mask) : (int) ((unsigned) cell % (unsigned) page_size);
            const int page = __ldg(p.page_table + pg_idx);
            return page >= 0 ? (int32_t) ((page * n_kv_heads + kvh) * page_size + pg_off) : -1;
        };
        const uint32_t k_base = (uint32_t) __cvta_generic_to_shared(&S.kv[warp][0][0][0]);
        const int matrix = lane >> 3, mrow = lane & 7;
        auto issue_kv = [&](int32_t r, int kv, uint16_t& sc_pend) {
            const int8_t* pool = kv == 0 ? p.k_q : p.v_q;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
                const int32_t rr = __shfl_sync(0xffffffffu, r, cell);
                const bool ok = rr >= 0;
                const size_t off = ok ? (size_t) (uint32_t) rr * HD + dim0 + pc * 16 : 0;
                const uint32_t swz_off = kv == 0 ? swz_p2t(cell, pc) : (uint32_t) swz(cell, pc * 16);
                cp_async16_tr<USE_CA>(&S.kv[warp][kv][0][0] + swz_off, pool + off, ok);
            }
            const uint16_t* sc = kv == 0 ? p.k_scale : p.v_scale;
            sc_pend = r >= 0 ? __ldg(sc + (size_t) (uint32_t) r * (HD / KV_Q8_GROUP) + warp) : (uint16_t) 0;
        };

        uint16_t ksc_pend = 0, vsc_pend = 0;
        int32_t r_nxt = row_of(cell_of(lane));   // chunk 0
        issue_kv(r_nxt, 0, ksc_pend);
        cp_async_commit();
        issue_kv(r_nxt, 1, vsc_pend);
        cp_async_commit();
        r_nxt = row_of(cell_of(CH2 + lane));     // chunk 1
        int cell_nn = cell_of(2 * CH2 + lane);   // chunk 2
        __syncthreads();

        float acc[4][4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
        const int8_t* V = &S.kv[warp][1][0][0];

        for (int ci = 0; ci < n_chunks; ++ci) {
            const int c0 = ci * CH2;
            const bool more = ci + 1 < n_chunks;
            cp_async_wait1();   // K(ci) is in (pending: V(ci))
            const float ksc_f = __half2float(__ushort_as_half(ksc_pend));
            __syncwarp();
            // Transposed K * Q^T: A = K[16,32] (2 m-tiles) x B = Q[8,32] -> 12 native m16n8k32
#pragma unroll
            for (int mt = 0; mt < CH2 / 16; ++mt) {
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                const int c0_m = mt * 16 + gid;
                const int c1_m = c0_m + 8;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t a[4];
                    const int k_row = mt * 16 + (matrix & 1) * 8 + mrow;
                    const int k_c16 = ks * 2 + (matrix >> 1);
                    ldmatrix_x4_v3(a, k_base + swz_p2t(k_row, k_c16));
                    imma16832(ch, a, qa[0][ks]);
                    imma16832(cl, a, qa[1][ks]);
                    imma16832_su(cm, a, qa[2][ks]);
                }
                const float sc0 = __shfl_sync(0xffffffffu, ksc_f, c0_m);
                const float sc1 = __shfl_sync(0xffffffffu, ksc_f, c1_m);
                const int h0 = 2 * tig, h1 = h0 + 1;
                S.part[warp][h0][c0_m] = join3(ch[0], cl[0], cm[0]) * qinv_0 * sc0;
                S.part[warp][h1][c0_m] = join3(ch[1], cl[1], cm[1]) * qinv_1 * sc0;
                S.part[warp][h0][c1_m] = join3(ch[2], cl[2], cm[2]) * qinv_0 * sc1;
                S.part[warp][h1][c1_m] = join3(ch[3], cl[3], cm[3]) * qinv_1 * sc1;
            }
            __syncwarp();   // every lane has read K(ci)
            if (more) issue_kv(r_nxt, 0, ksc_pend);
            cp_async_commit();
            __syncthreads();
            // Online softmax over the four groups' sum (fixed order): rows 0..7, 8 threads/row, float4 LDS/STS
            if (t < 64) {
                const int r = t >> 3, sub = t & 7, cb = sub * 4;
                const float4 p0 = *reinterpret_cast<const float4*>(&S.part[0][r][cb]);
                const float4 p1 = *reinterpret_cast<const float4*>(&S.part[1][r][cb]);
                const float4 p2 = *reinterpret_cast<const float4*>(&S.part[2][r][cb]);
                const float4 p3 = *reinterpret_cast<const float4*>(&S.part[3][r][cb]);
                float x[4];
                x[0] = c0 + cb + 0 < n ? (((p0.x + p1.x) + p2.x) + p3.x) * scale_log2 : -INFINITY;
                x[1] = c0 + cb + 1 < n ? (((p0.y + p1.y) + p2.y) + p3.y) * scale_log2 : -INFINITY;
                x[2] = c0 + cb + 2 < n ? (((p0.z + p1.z) + p2.z) + p3.z) * scale_log2 : -INFINITY;
                x[3] = c0 + cb + 3 < n ? (((p0.w + p1.w) + p2.w) + p3.w) * scale_log2 : -INFINITY;
                float mx = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = S.mrow[r];
                const float m_new = fmaxf(m_old, mx);
                const float e0 = x[0] == -INFINITY ? 0.0f : exp2f(x[0] - m_new);
                const float e1 = x[1] == -INFINITY ? 0.0f : exp2f(x[1] - m_new);
                const float e2 = x[2] == -INFINITY ? 0.0f : exp2f(x[2] - m_new);
                const float e3 = x[3] == -INFINITY ? 0.0f : exp2f(x[3] - m_new);
                *reinterpret_cast<float4*>(&S.p[r][cb]) = make_float4(e0, e1, e2, e3);
                float sum = ((e0 + e1) + e2) + e3;
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                if (sub == 0) {
                    const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = fmaf(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
            __syncthreads();
            cp_async_wait1();   // V(ci) is in (pending: K(ci + 1))
            const float vsc_f = __half2float(__ushort_as_half(vsc_pend));
            __syncwarp();
            // Transposed V^T * P^T: A = V^T[16,32] (4 m-tiles covering 64 dims) x B = P^T[8,32] (u8 24-bit)
            {
                uint32_t pa[3][2];
                float pinv;
                {
                    float a[2][4];
                    float mx = 0.0f;
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        const int cb = kh * 16 + tig * 4;
                        const float4 pv = *reinterpret_cast<const float4*>(&S.p[gid][cb]);
                        const float sv0 = __shfl_sync(0xffffffffu, vsc_f, cb + 0);
                        const float sv1 = __shfl_sync(0xffffffffu, vsc_f, cb + 1);
                        const float sv2 = __shfl_sync(0xffffffffu, vsc_f, cb + 2);
                        const float sv3 = __shfl_sync(0xffffffffu, vsc_f, cb + 3);
                        a[kh][0] = pv.x * sv0;
                        a[kh][1] = pv.y * sv1;
                        a[kh][2] = pv.z * sv2;
                        a[kh][3] = pv.w * sv3;
                        mx = fmaxf(mx, fmaxf(fmaxf(a[kh][0], a[kh][1]), fmaxf(a[kh][2], a[kh][3])));
                    }
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    const float up_u24 = mx > 1e-30f ? (255.0f * 65536.0f) * pa_rcp_exact(mx) : 0.0f;
                    pinv = mx * (1.0f / 255.0f);
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        uint32_t hh[4], ll[4], mm[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) split3_u(a[kh][e] * up_u24, hh[e], ll[e], mm[e]);
                        pa[0][kh] = pack4_u(hh[0], hh[1], hh[2], hh[3]);
                        pa[1][kh] = pack4_u(ll[0], ll[1], ll[2], ll[3]);
                        pa[2][kh] = pack4_u(mm[0], mm[1], mm[2], mm[3]);
                    }
                }
                uint32_t bv[2][8];
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    uint32_t lo[4], hi[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint2 w = *reinterpret_cast<const uint2*>(V + swz(kh * 16 + tig * 4 + e, gid * 8));
                        lo[e] = w.x;
                        hi[e] = w.y;
                    }
                    tr4x4(lo[0], lo[1], lo[2], lo[3], &bv[kh][0]);
                    tr4x4(hi[0], hi[1], hi[2], hi[3], &bv[kh][4]);
                }
                __syncwarp();   // every lane has read V(ci) and its scales
                if (more) issue_kv(r_nxt, 1, vsc_pend);
                cp_async_commit();
                const float pinv_0 = __shfl_sync(0xffffffffu, pinv, (2 * tig) * 4);
                const float pinv_1 = __shfl_sync(0xffffffffu, pinv, (2 * tig + 1) * 4);
                const float a0 = S.alpha[2 * tig];
                const float a1 = S.alpha[2 * tig + 1];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                    const uint32_t va[4] = {bv[0][2 * mt], bv[0][2 * mt + 1], bv[1][2 * mt], bv[1][2 * mt + 1]};
                    imma16832_su(ch, va, pa[0]);
                    imma16832_su(cl, va, pa[1]);
                    imma16832_su(cm, va, pa[2]);
                    acc[mt][0] = fmaf(acc[mt][0], a0, join3(ch[0], cl[0], cm[0]) * pinv_0);
                    acc[mt][1] = fmaf(acc[mt][1], a1, join3(ch[1], cl[1], cm[1]) * pinv_1);
                    acc[mt][2] = fmaf(acc[mt][2], a0, join3(ch[2], cl[2], cm[2]) * pinv_0);
                    acc[mt][3] = fmaf(acc[mt][3], a1, join3(ch[3], cl[3], cm[3]) * pinv_1);
                }
            }
            r_nxt = row_of(cell_nn);
            cell_nn = cell_of((ci + 3) * CH2 + lane);
        }
        cp_async_wait0();
        __syncthreads();
        const int h0 = 2 * tig, h1 = h0 + 1;
        const float l0 = S.lsum[h0], l1 = S.lsum[h1];
        const float i0 = l0 > 0.0f ? pa_rcp_exact(l0) : 0.0f;
        const float i1 = l1 > 0.0f ? pa_rcp_exact(l1) : 0.0f;
        if constexpr (GATED) {
            // Stage [8 heads][64 dims] through S.kv[warp][0..1] (2,176 B <= 4,096 B), then iterate h = 0..G-1
            // with #pragma unroll 1 and coalesced float2 gate/store ops to match gate_attn_kernel bit-for-bit.
            float (*ep)[68] = reinterpret_cast<float (*)[68]>(&S.kv[warp][0][0][0]);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int d0_local = gid * 8 + 2 * mt;
                *reinterpret_cast<float2*>(&ep[h0][d0_local]) = make_float2(acc[mt][0] * i0, acc[mt][2] * i0);
                *reinterpret_cast<float2*>(&ep[h1][d0_local]) = make_float2(acc[mt][1] * i1, acc[mt][3] * i1);
            }
            __syncwarp();
            const int d_abs = dim0 + 2 * lane;
            const size_t qf_base = ((size_t) qi * (n_kv_heads * G) + (size_t) kvh * G) * (size_t) (2 * HD);
            const size_t col_base = (size_t) kvh * G * (size_t) (2 * HD);
            const size_t o_base = (size_t) qi * (size_t) gate_ld + (size_t) kvh * (G * HD);
            const float g_xs = gate_xs ? gate_xs[qi] : 1.0f;
#pragma unroll 1
            for (int h = 0; h < G; ++h) {
                const float2 av = *reinterpret_cast<const float2*>(&ep[h][2 * lane]);
                const size_t g_off = (size_t) h * (2 * HD) + HD + d_abs;
                float2 g2;
                if (gate_ws) {
                    const int2 q2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(gate_qf) + qf_base + g_off);
                    const float2 ws2 = *reinterpret_cast<const float2*>(gate_ws + col_base + g_off);
                    g2 = make_float2((float) q2.x * ws2.x * g_xs, (float) q2.y * ws2.y * g_xs);
                } else {
                    g2 = *reinterpret_cast<const float2*>(gate_qf + qf_base + g_off);
                }
                const float sig0 = 1.0f / (1.0f + expf(-g2.x));
                const float sig1 = 1.0f / (1.0f + expf(-g2.y));
                const uint32_t out32 = (uint32_t) __half_as_ushort(__float2half_rn(av.x * sig0)) |
                                       ((uint32_t) __half_as_ushort(__float2half_rn(av.y * sig1)) << 16);
                *reinterpret_cast<uint32_t*>(gate_o16 + o_base + (size_t) h * HD + d_abs) = out32;
            }
        } else {
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int d0 = dim0 + gid * 8 + 2 * mt;
                *reinterpret_cast<float2*>(attn + (size_t) h0 * HD + d0) = make_float2(acc[mt][0] * i0, acc[mt][2] * i0);
                *reinterpret_cast<float2*>(attn + (size_t) h1 * HD + d0) = make_float2(acc[mt][1] * i1, acc[mt][3] * i1);
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) nb; (void) swz_wave; (void) n_sms;
    (void) gate_qf; (void) gate_o16; (void) gate_ld; (void) gate_ws; (void) gate_xs;
    __trap();
#endif
}

template <bool GATED, bool USE_CA>
bool launch_i8v3_tr_impl(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                         const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, bool use_swz,
                         const float* gate_qf, uint16_t* gate_o16, int64_t gate_ld,
                         const float* gate_ws, const float* gate_xs) {
    static bool attr[64] = {};
    static int sms[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem3Tr);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_i8v3_tr_kernel<GATED, USE_CA>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cudaFuncSetAttribute(prompt_attn_i8v3_tr_kernel<GATED, USE_CA>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
        attr[dev] = true;
    }
    const int n_sms = sms[dev] > 0 ? sms[dev] : 1;
    const int swz_wave = use_swz ? (n_sms * 4) : 0;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8v3_tr_kernel<GATED, USE_CA><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATED ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
            swz_wave, n_sms,
            GATED ? (gate_qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
            GATED ? (gate_o16 + (size_t) q0 * gate_ld) : nullptr, (int) gate_ld,
            GATED ? gate_ws : nullptr,
            (GATED && gate_xs != nullptr) ? (gate_xs + q0) : nullptr);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (v3 tr): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#endif



