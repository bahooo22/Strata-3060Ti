// dflash2: verify_kernels_deferred
// dflash2 verify: the experimental deferred recurrence (gdn_deferred_kernel, gdn_deferred_flush_kernel) inside their own !__HIPCC__ guard.

#pragma once

#if !defined(__HIPCC__)
// Deferred recurrence is an experimental rank-one expansion: it preserves FP32 storage but changes rounding.
// Each CTA owns one (slot, head), including its counter. No host-side phase decision enters graph capture.
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 13 && !defined(STRATA_EXPERIMENTAL_SM60)
__global__ __maxnreg__(96)
#else
__global__ __launch_bounds__(S * RG)
#endif
void gdn_deferred_kernel(GdnDeferredGroups grp, const float* h, int C,
        const float* gate, const float* beta, const float* z, const float* gamma, float eps, float* y, int hk, int hv) {
#if defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ >= 13 && !defined(STRATA_EXPERIMENTAL_SM60)
    asm volatile (".pragma \"enable_smem_spilling\";");
#endif
    __shared__ float pk[kGdnDeferredR - 1][S], pd[kGdnDeferredR - 1][S], pg[kGdnDeferredR - 1];
    __shared__ float curk[S], curq[S], dotk[kGdnDeferredR - 1], dotq[kGdnDeferredR - 1];
    __shared__ float suffix[kGdnDeferredR - 1], product_shared;
    __shared__ float rk[RG][S], ro[RG][S], wk[4], wq[4], wsum[4];
    const int col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int gi = blockIdx.y, head = blockIdx.x, row = grp.first[gi], qk = S * hk;
    GdnDeferredHead* d = grp.deferred[gi] + head;
    const int cnt = d->count;
    if (cnt < 0 || cnt >= kGdnDeferredR) return;
    const float* ht = h + (size_t) row * C;
    const int qh = STRATA_GDN_QH(head, hk, hv);
    if (rg == 0) { curq[col] = ht[qh * S + col]; curk[col] = ht[qk + qh * S + col]; }
    for (int idx = tid; idx < cnt * S; idx += S * RG) {
        const int j = idx / S, c = idx % S;
        pk[j][c] = d->k[j][c]; pd[j][c] = d->delta[j][c];
    }
    if (tid < cnt) pg[tid] = d->g[tid];
    __syncthreads();
    for (int j = 0; j < cnt; ++j) {
        if (rg == 0) {
            float a = pk[j][col] * curk[col], b = pk[j][col] * curq[col];
            for (int o = 16; o; o >>= 1) { a += __shfl_xor_sync(0xffffffffu, a, o); b += __shfl_xor_sync(0xffffffffu, b, o); }
            if ((col & 31) == 0) { wk[col >> 5] = a; wq[col >> 5] = b; }
        }
        __syncthreads();
        if (tid == 0) { dotk[j] = ((wk[0] + wk[1]) + wk[2]) + wk[3]; dotq[j] = ((wq[0] + wq[1]) + wq[2]) + wq[3]; }
        __syncthreads();
    }
    float s[RPG], kv0 = 0.0f, o0 = 0.0f;
    float* base = grp.state[gi] + ((size_t)(rg * RPG) * hv + head) * S + col;
    const size_t stride = (size_t)hv * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] = __ldg(&base[r * stride]);
        kv0 = fmaf(s[r], curk[rg * RPG + r], kv0);
        o0 = fmaf(s[r], curq[rg * RPG + r], o0);
    }
    rk[rg][col] = kv0; ro[rg][col] = o0;
    __syncthreads();
    if (tid == 0) {
        float p = 1.0f;
        for (int j = cnt - 1; j >= 0; --j) { suffix[j] = p; p *= pg[j]; }
        product_shared = p;
    }
    __syncthreads();
    const float product = product_shared;
    float kv = product * (((rk[0][col] + rk[1][col]) + rk[2][col]) + rk[3][col]);
    float out = product * (((ro[0][col] + ro[1][col]) + ro[2][col]) + ro[3][col]);
    for (int j = 0; j < cnt; ++j) { kv = fmaf(suffix[j] * dotk[j], pd[j][col], kv); out = fmaf(suffix[j] * dotq[j], pd[j][col], out); }
    const float g = __expf(gate[(size_t)row * hv + head]);
    const float delta = (ht[2 * qk + head * S + col] - g * kv) * beta[(size_t)row * hv + head];
    if (rg == 0) {
        float kq = curk[col] * curq[col];
        for (int o = 16; o; o >>= 1) kq += __shfl_xor_sync(0xffffffffu, kq, o);
        if ((col & 31) == 0) wk[col >> 5] = kq;
    }
    __syncthreads();
    const float kq = ((wk[0] + wk[1]) + wk[2]) + wk[3];
    float oc = fmaf(kq, delta, g * out) * rsqrtf((float)S);
    float ss = rg == 0 ? oc * oc : 0.0f;
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = ss;
    __syncthreads();
    if (rg == 0) {
        const float scale = rsqrtf((wsum[0] + wsum[1] + wsum[2] + wsum[3]) / (float)S + eps);
        const float zz = z[(size_t)row * S * hv + head * S + col];
        y[(size_t)row * S * hv + head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    }
    if (cnt + 1 < kGdnDeferredR) {
        if (rg == 0) { d->k[cnt][col] = curk[col]; d->delta[cnt][col] = delta; if (col == 0) d->g[cnt] = g; }
        __syncthreads();
        if (tid == 0) d->count = cnt + 1;
    } else {
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            float v = g * product * s[r];
            for (int j = 0; j < cnt; ++j) v = fmaf((g * suffix[j]) * pk[j][rg * RPG + r], pd[j][col], v);
            base[r * stride] = fmaf(curk[rg * RPG + r], delta, v);
        }
        __syncthreads();
        if (tid == 0) d->count = 0;
    }
}

__global__ void __launch_bounds__(S * RG) gdn_deferred_flush_kernel(float* state, GdnDeferredHead* records, int hv) {
    __shared__ float pk[kGdnDeferredR - 1][S], pd[kGdnDeferredR - 1][S], pg[kGdnDeferredR - 1];
    const int col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col, head = blockIdx.x;
    GdnDeferredHead* d = records + head;
    const int cnt = d->count;
    if (cnt <= 0 || cnt >= kGdnDeferredR) return;
    for (int i = tid; i < cnt * S; i += S * RG) { pk[i / S][i % S] = d->k[i / S][i % S]; pd[i / S][i % S] = d->delta[i / S][i % S]; }
    if (tid < cnt) pg[tid] = d->g[tid];
    __syncthreads();
    float* base = state + ((size_t)(rg * RPG) * hv + head) * S + col;
    const size_t stride = (size_t)hv * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        float v = base[r * stride];
        for (int j = 0; j < cnt; ++j) v = fmaf(pg[j], v, pk[j][rg * RPG + r] * pd[j][col]);
        base[r * stride] = v;
    }
    __syncthreads();
    if (tid == 0) d->count = 0;
}
#endif  // !__HIPCC__
