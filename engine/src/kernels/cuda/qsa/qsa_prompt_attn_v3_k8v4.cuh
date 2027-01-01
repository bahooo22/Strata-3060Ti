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

#include "qsa_prompt_attn_v3_k8v4_smem3k8v4.cuh"
#include "qsa_prompt_attn_v3_k8v4_smem3q4.cuh"
#include "qsa_prompt_attn_v3_k8v4_smem3tr.cuh"



