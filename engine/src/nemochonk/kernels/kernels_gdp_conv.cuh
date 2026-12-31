// kernels: kernels_gdp_conv.cuh - part 05 of the kernels split. gdp conv1d silu kernels and recurrence
// ============================================================================
__global__ void k_gdp_conv1d_silu(const __nv_bfloat16* __restrict__ in,
                                  __nv_bfloat16* __restrict__ out,
                                  __nv_bfloat16* __restrict__ conv_state,
                                  const __nv_bfloat16* __restrict__ conv_w,
                                  int T, int C,
                                  __nv_bfloat16* __restrict__ conv_hist) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist) {
    k_gdp_conv1d_silu<<<(C + 255) / 256, 256, 0, stream>>>(in, out, conv_state, conv_w, T, C, conv_hist);
}
__global__ void k_gdp_conv1d_silu_qkv(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv,
    int T, __nv_bfloat16* __restrict__ q_hist, __nv_bfloat16* __restrict__ k_hist, __nv_bfloat16* __restrict__ v_hist) {
    ncpdl::trigger();
    ncpdl::wait();
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    const __nv_bfloat16* in;
    __nv_bfloat16* out;
    __nv_bfloat16* conv_state;
    const __nv_bfloat16* conv_w;
    __nv_bfloat16* conv_hist;
    int c, C;
    if (g < dq) {
        in = q_in; out = q_out; conv_state = q_st; conv_w = q_w; conv_hist = q_hist; c = g; C = dq;
    } else if (g < dq + dk) {
        in = k_in; out = k_out; conv_state = k_st; conv_w = k_w; conv_hist = k_hist; c = g - dq; C = dk;
    } else if (g < dq + dk + dv) {
        in = v_in; out = v_out; conv_state = v_st; conv_w = v_w; conv_hist = v_hist; c = g - dq - dk; C = dv;
    } else {
        return;
    }

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1; s1 = s2; s2 = x;
        if (conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist, __nv_bfloat16* k_hist, __nv_bfloat16* v_hist) {
    int tot = dq + dk + dv;
    ncpdl::launch(k_gdp_conv1d_silu_qkv, dim3((tot + 255) / 256), dim3(256), 0, stream,
        q_in, q_out, q_st, q_w, dq,
        k_in, k_out, k_st, k_w, dk,
        v_in, v_out, v_st, v_w, dv,
        T, q_hist, k_hist, v_hist);
}


// High-occupancy register-resident GDP recurrence (dv_tile=8 -> 192 blocks Nano / 320 Flash, 2x SM wave balance, ~36 regs, 0 spills!)
__global__ void k_gdp_recurrence_128x8(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, n_hh, 64]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, n_hh]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, 64, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, 64]
    int T, int H, int n_hh, float decay_lower_bound,
    float* __restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer, NcGdpGate gate) {

    const int h       = blockIdx.x;
    const int dv_base = blockIdx.y * 8;
    const int dk      = threadIdx.x; // 0..127
    const int lane    = dk & 31;
    const int wid     = dk >> 5;     // 0..3

    __shared__ float s_red[8][4];
    __shared__ float s_norm[4];
    __shared__ float s_v[8];

    float* head_state = ssm_state + (int64_t)h * 64 * 128;
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = head_state[(int64_t)(dv_base + r) * 128 + dk];
    }

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        float decay_f = expf(g_log);
        #pragma unroll
        for (int r = 0; r < 8; ++r) s[r] *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            float kv_val = nc_bf16_to_f32_dev(k[kh_idx * 128 + dk]);
            float ksq = warp_reduce_sum(kv_val * kv_val);
            if (lane == 0) s_norm[wid] = ksq;
            if (dk < 8) {
                s_v[dk] = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv_base + dk]);
            }
            __syncthreads();
            float k_hat = kv_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f);

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float p = warp_reduce_sum(s[r] * k_hat);
                if (lane == 0) s_red[r][wid] = p;
            }
            __syncthreads();

            float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float kv_mem = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3];
                float delta  = (s_v[r] - kv_mem) * beta_f;
                s[r] = fmaf(delta, k_hat, s[r]);
            }
            __syncthreads();
        }

        float q_val = nc_bf16_to_f32_dev(q[((int64_t)t * H + h) * 128 + dk]);
        float qsq = warp_reduce_sum(q_val * q_val);
        if (lane == 0) s_norm[wid] = qsq;
        __syncthreads();
        float q_hat = q_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * q_scale;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float p = warp_reduce_sum(s[r] * q_hat);
            if (lane == 0) s_red[r][wid] = p;
        }
        __syncthreads();
        if (dk < 8) {
            float o_val = s_red[dk][0] + s_red[dk][1] + s_red[dk][2] + s_red[dk][3];
            out[((int64_t)t * H + h) * 64 + dv_base + dk] = nc_f32_to_bf16_dev(o_val);
        }
        // Last of eight independent row tiles owns the gated epilogue.
        // Each producer publishes its stores before the CTA votes. Separate
        // token counters avoid waiting for a CTA that has not been scheduled.
        if(gate.counters){
            __shared__ int last;
            __shared__ float squares[2];
            if(dk<8)__threadfence();
            __syncthreads();
            if(!dk)last=atomicInc(gate.counters+t*H+h,7)==7;
            __syncthreads();
            if(last && dk<64){
                int i=(t*H+h)*64+dk;
                unsigned short raw;
                asm volatile("ld.global.cg.u16 %0, [%1];":"=h"(raw):"l"(out+i):"memory");
                float z=__uint_as_float(unsigned(raw)<<16)*d_silu(nc_bf16_to_f32_dev(gate.gate[i]));
                float sq=warp_reduce_sum(z*z);
                if(!lane)squares[wid]=sq;
                asm volatile("bar.sync 1, 64;":::"memory");
                float inv=rsqrtf((squares[0]+squares[1])/64.f+gate.eps);
                gate.dst[i]=nc_f32_to_bf16_dev(z*inv*nc_bf16_to_f32_dev(gate.norm[h*64+dk]));
            }
            __syncthreads();
        }
        if (ssm_hist != nullptr) {
            float* hist_h = ssm_hist + ((int64_t)t * H + h) * 64 * 128;
            #pragma unroll
            for (int r = 0; r < 8; ++r) hist_h[(int64_t)(dv_base + r) * 128 + dk] = s[r];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        head_state[(int64_t)(dv_base + r) * 128 + dk] = s[r];
    }
}

// Zero-barrier, zero-shared-mem, float4/uint2 vectorized 1-warp-per-2-dv-rows GDP recurrence
// (same 192/320-block grid as k_gdp_recurrence_128x8, eliminates 12 __syncthreads()/token).
__global__ void k_gdp_recurrence_warp128x8(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128] or [T, n_hh, H, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, n_hh, dv] or [T, n_hh, H, dv]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, n_hh] or [T, n_hh, H]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, dv, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, dv]
    int T, int H, int dv, int n_hh, float decay_lower_bound,
    float* __restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer, NcGdpGate gate) {

    const int h    = blockIdx.x;
    const int wid  = threadIdx.x >> 5;   // 0..3: 4 warps/block x 2 dv rows = 8 dv rows/block
    ncpdl::trigger();
    ncpdl::wait();
    const int lane = threadIdx.x & 31;   // 0..31: each lane owns 4 consecutive dk elems
    const int dv0  = blockIdx.y * 8 + wid * 2;

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (int64_t)h * dv * 128);
    float4 s0 = head_state4[(int64_t)dv0 * 32 + lane];
    float4 s1 = head_state4[(int64_t)(dv0 + 1) * 32 + lane];

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
        s0.x *= decay_f; s0.y *= decay_f; s0.z *= decay_f; s0.w *= decay_f;
        s1.x *= decay_f; s1.y *= decay_f; s1.z *= decay_f; s1.w *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            const uint2 kb = reinterpret_cast<const uint2*>(k + kh_idx * 128)[lane];
            const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
            const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
            const float ksq = warp_reduce_sum(fmaf(k23.y, k23.y, fmaf(k23.x, k23.x, fmaf(k01.y, k01.y, k01.x * k01.x))));
            const float kinv = rsqrtf(ksq + 1e-6f);
            const float kx = k01.x * kinv, ky = k01.y * kinv, kz = k23.x * kinv, kw = k23.y * kinv;

            const float kv0 = warp_reduce_sum(fmaf(s0.w, kw, fmaf(s0.z, kz, fmaf(s0.y, ky, s0.x * kx))));
            const float kv1 = warp_reduce_sum(fmaf(s1.w, kw, fmaf(s1.z, kz, fmaf(s1.y, ky, s1.x * kx))));
            const float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            const float2 vf = nc_bf162_to_f32x2_dev(*reinterpret_cast<const uint32_t*>(v + kh_idx * dv + dv0));
            const float d0 = (vf.x - kv0) * beta_f;
            const float d1 = (vf.y - kv1) * beta_f;

            s0.x = fmaf(d0, kx, s0.x); s0.y = fmaf(d0, ky, s0.y); s0.z = fmaf(d0, kz, s0.z); s0.w = fmaf(d0, kw, s0.w);
            s1.x = fmaf(d1, kx, s1.x); s1.y = fmaf(d1, ky, s1.y); s1.z = fmaf(d1, kz, s1.z); s1.w = fmaf(d1, kw, s1.w);
        }

        const uint2 qb = reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128)[lane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float qsq = warp_reduce_sum(fmaf(q23.y, q23.y, fmaf(q23.x, q23.x, fmaf(q01.y, q01.y, q01.x * q01.x))));
        const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
        const float qx = q01.x * qinv, qy = q01.y * qinv, qz = q23.x * qinv, qw = q23.y * qinv;

        const float o0 = warp_reduce_sum(fmaf(s0.w, qw, fmaf(s0.z, qz, fmaf(s0.y, qy, s0.x * qx))));
        const float o1 = warp_reduce_sum(fmaf(s1.w, qw, fmaf(s1.z, qz, fmaf(s1.y, qy, s1.x * qx))));
        if (lane == 0) {
            *reinterpret_cast<uint32_t*>(out + ((int64_t)t * H + h) * dv + dv0) = nc_f32x2_to_bf162_bits(o0, o1);
        }
        if (gate.counters) {
            // Last of eight independent row tiles owns the gated epilogue (same contract as k_gdp_recurrence_128x8).
            __shared__ int last;
            __shared__ float squares[2];
            if (lane == 0) __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) last = atomicInc(gate.counters + t * H + h, 7) == 7;
            __syncthreads();
            if (last && threadIdx.x < 64) {
                int i = (t * H + h) * dv + threadIdx.x;
                unsigned short raw;
                asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(raw) : "l"(out + i) : "memory");
                float z = __uint_as_float(unsigned(raw) << 16) * d_silu(nc_bf16_to_f32_dev(gate.gate[i]));
                float sq = warp_reduce_sum(z * z);
                if (!lane) squares[wid] = sq;
                asm volatile("bar.sync 1, 64;" ::: "memory");
                float inv = rsqrtf((squares[0] + squares[1]) / 64.f + gate.eps);
                gate.dst[i] = nc_f32_to_bf16_dev(z * inv * nc_bf16_to_f32_dev(gate.norm[h * dv + threadIdx.x]));
            }
            __syncthreads();
        }
        if (ssm_hist != nullptr) {
            float4* hist4 = reinterpret_cast<float4*>(ssm_hist + ((int64_t)t * H + h) * dv * 128);
            hist4[(int64_t)dv0 * 32 + lane] = s0;
            hist4[(int64_t)(dv0 + 1) * 32 + lane] = s1;
        }
    }

    head_state4[(int64_t)dv0 * 32 + lane] = s0;
    head_state4[(int64_t)(dv0 + 1) * 32 + lane] = s1;
}

// Cleanroom 8-token blocked Gram-coupled GDP recurrence (#11642):
// Exact algebraic identity for B=8 tokens (M=24 Householder-3 steps), sharing normalized k_hat, q_hat,
// and the 24x24 / 8x24 Gram matrices in shared memory across all 8 dv rows in the block, eliminating
// 100% of inner-loop warp reductions and serial state dependencies within each 8-token block.
// Grid: dim3(n_heads, dv / 8), Block: 128 threads (4 warps x 2 dv rows = 8 dv rows/block, 32 lanes x 4 dk = 128).
__global__ void __launch_bounds__(128, 2) k_gdp_recurrence_block(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, 3, 128] or [T, 3, H, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, 3, dv]  or [T, 3, H, dv]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, 3]      or [T, 3, H]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, dv, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, dv]
    int T, int H, int dv, float decay_lower_bound,
    bool neg_exp_a_prebaked, bool hh_outer) {

    constexpr int B = 8;
    constexpr int M = B * 3;  // 24 Householder steps per 8-token block

    const int h    = blockIdx.x;
    const int dv_b = blockIdx.y * 8;
    const int tid  = threadIdx.x;        // 0..127
    const int wid  = tid >> 5;           // 0..3
    const int lane = tid & 31;           // 0..31 (4 consecutive dk elems/lane)
    const int dv0  = dv_b + wid * 2;

    __shared__ float4 s_k[M][32];        // 24 * 128 * 4 = 12,288 B
    __shared__ float4 s_q[B][32];        //  8 * 128 * 4 =  4,096 B
    __shared__ float  s_v[M][8];         // 24 *   8 * 4 =    768 B
    __shared__ float  s_beta[M];         //                   96 B
    __shared__ float  s_gsum[B + 1];     // cumulative log-decay [0..bt]
    __shared__ float  s_gkk[M][M];       // strictly lower-triangular key-key Gram (2,304 B)
    __shared__ float  s_gqk[B][M];       // causal query-key Gram (768 B)

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (int64_t)h * dv * 128);
    float4 s0 = head_state4[(int64_t)dv0 * 32 + lane];
    float4 s1 = head_state4[(int64_t)(dv0 + 1) * 32 + lane];

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    for (int t0 = 0; t0 < T; t0 += B) {
        const int bt = (t0 + B <= T) ? B : (T - t0);
        const int m  = bt * 3;

        // 1) Cumulative log-decays (thread 0..bt-1)
        if (tid == 0) {
            float acc = 0.0f;
            s_gsum[0] = 0.0f;
            for (int u = 0; u < bt; ++u) {
                const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)(t0 + u) * H + h]) + bias_h;
                const float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
                acc += g_log;
                s_gsum[u + 1] = acc;
            }
        }

        // 2) Cooperatively normalize all m <= 24 keys across the 4 warps (6 keys/warp max)
        for (int j = wid; j < m; j += 4) {
            const int u  = j / 3;
            const int hh = j - u * 3;
            const int64_t kh_idx = hh_outer
                ? (((int64_t)(t0 + u) * 3 + hh) * H + h)
                : ((((int64_t)(t0 + u) * H + h) * 3) + hh);
            const uint2 kb = reinterpret_cast<const uint2*>(k + kh_idx * 128)[lane];
            const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
            const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
            const float ksq = warp_reduce_sum(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
            const float kinv = rsqrtf(ksq + 1e-6f);
            s_k[j][lane] = make_float4(k01.x * kinv, k01.y * kinv, k23.x * kinv, k23.y * kinv);
            if (lane == 0) s_beta[j] = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            if (lane < 8)  s_v[j][lane] = nc_bf16_to_f32_dev(v[kh_idx * dv + dv_b + lane]);
        }

        // 3) Cooperatively normalize all bt <= 8 queries across the 4 warps (2 queries/warp max)
        for (int u = wid; u < bt; u += 4) {
            const uint2 qb = reinterpret_cast<const uint2*>(q + ((int64_t)(t0 + u) * H + h) * 128)[lane];
            const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
            const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
            const float qsq = warp_reduce_sum(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
            const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
            s_q[u][lane] = make_float4(q01.x * qinv, q01.y * qinv, q23.x * qinv, q23.y * qinv);
        }
        __syncthreads();

        // 4) Cooperatively compute decay-weighted Gram matrices G_kk[j][i] (i < j) and G_qk[u][i] (i < (u+1)*3)
        //    Each warp takes rows j = wid, wid+4, ...; inside each row, all 32 lanes dot 128 dims in 1 warp_reduce_sum!
        for (int j = wid; j < m; j += 4) {
            const int uj = j / 3;
            const float4 kj = s_k[j][lane];
            for (int i = 0; i < j; ++i) {
                const int ui = i / 3;
                const float4 ki = s_k[i][lane];
                const float dot = warp_reduce_sum(kj.x * ki.x + kj.y * ki.y + kj.z * ki.z + kj.w * ki.w);
                if (lane == 0) {
                    const float d_rel = (ui == uj) ? 1.0f : expf(s_gsum[uj + 1] - s_gsum[ui + 1]);
                    s_gkk[j][i] = dot * d_rel;
                }
            }
        }
        for (int u = wid; u < bt; u += 4) {
            const float4 qu = s_q[u][lane];
            const int lim = (u + 1) * 3;
            for (int i = 0; i < lim; ++i) {
                const int ui = i / 3;
                const float4 ki = s_k[i][lane];
                const float dot = warp_reduce_sum(qu.x * ki.x + qu.y * ki.y + qu.z * ki.z + qu.w * ki.w);
                if (lane == 0) {
                    const float d_rel = (ui == u) ? 1.0f : expf(s_gsum[u + 1] - s_gsum[ui + 1]);
                    s_gqk[u][i] = dot * d_rel;
                }
            }
        }
        __syncthreads();

        // 5) Batched initial state matvec: all m <= 24 key projections and bt <= 8 query projections against S_start
        //    No data dependency between j = 0..m-1 -> full FMA pipeline utilization!
        float kv0_a[M], kv0_b[M];
        float qo0_a[B], qo0_b[B];
        for (int j = 0; j < m; ++j) {
            const float4 kj = s_k[j][lane];
            kv0_a[j] = warp_reduce_sum(s0.x * kj.x + s0.y * kj.y + s0.z * kj.z + s0.w * kj.w);
            kv0_b[j] = warp_reduce_sum(s1.x * kj.x + s1.y * kj.y + s1.z * kj.z + s1.w * kj.w);
        }
        for (int u = 0; u < bt; ++u) {
            const float4 qu = s_q[u][lane];
            qo0_a[u] = warp_reduce_sum(s0.x * qu.x + s0.y * qu.y + s0.z * qu.z + s0.w * qu.w);
            qo0_b[u] = warp_reduce_sum(s1.x * qu.x + s1.y * qu.y + s1.z * qu.z + s1.w * qu.w);
        }

        // 6) Scalar triangular WY solve in registers (ZERO warp shuffles, ZERO barriers!)
        float d_start[B], d_end[B];
        const float g_tot = s_gsum[bt];
        for (int u = 0; u < bt; ++u) {
            d_start[u] = expf(s_gsum[u + 1]);
            d_end[u]   = (u + 1 == bt) ? 1.0f : expf(g_tot - s_gsum[u + 1]);
        }

        const int r0 = wid * 2;
        const int r1 = wid * 2 + 1;
        float del0[M], del1[M];
        for (int j = 0; j < m; ++j) {
            const int u = j / 3;
            float mem0 = d_start[u] * kv0_a[j];
            float mem1 = d_start[u] * kv0_b[j];
            for (int i = 0; i < j; ++i) {
                const float gji = s_gkk[j][i];
                mem0 = fmaf(del0[i], gji, mem0);
                mem1 = fmaf(del1[i], gji, mem1);
            }
            const float bf = s_beta[j];
            del0[j] = (s_v[j][r0] - mem0) * bf;
            del1[j] = (s_v[j][r1] - mem1) * bf;
        }

        // 7) Emit all bt outputs (lane 0 per warp writes bf162)
        if (lane == 0) {
            for (int u = 0; u < bt; ++u) {
                float o0 = d_start[u] * qo0_a[u];
                float o1 = d_start[u] * qo0_b[u];
                const int lim = (u + 1) * 3;
                for (int i = 0; i < lim; ++i) {
                    const float gui = s_gqk[u][i];
                    o0 = fmaf(del0[i], gui, o0);
                    o1 = fmaf(del1[i], gui, o1);
                }
                *reinterpret_cast<uint32_t*>(out + ((int64_t)(t0 + u) * H + h) * dv + dv0) = nc_f32x2_to_bf162_bits(o0, o1);
            }
        }

        // 8) Batched rank-m state update ONCE per 8-token block (1 decay multiply + m independent FMAs)
        const float d_blk = expf(g_tot);
        s0.x *= d_blk; s0.y *= d_blk; s0.z *= d_blk; s0.w *= d_blk;
        s1.x *= d_blk; s1.y *= d_blk; s1.z *= d_blk; s1.w *= d_blk;
        for (int i = 0; i < m; ++i) {
            const float de = d_end[i / 3];
            const float a0 = del0[i] * de;
            const float a1 = del1[i] * de;
            const float4 ki = s_k[i][lane];
            s0.x = fmaf(a0, ki.x, s0.x); s0.y = fmaf(a0, ki.y, s0.y); s0.z = fmaf(a0, ki.z, s0.z); s0.w = fmaf(a0, ki.w, s0.w);
            s1.x = fmaf(a1, ki.x, s1.x); s1.y = fmaf(a1, ki.y, s1.y); s1.z = fmaf(a1, ki.z, s1.z); s1.w = fmaf(a1, ki.w, s1.w);
        }
        __syncthreads();
    }

    head_state4[(int64_t)dv0 * 32 + lane] = s0;
    head_state4[(int64_t)(dv0 + 1) * 32 + lane] = s1;
}

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist, bool neg_exp_a_prebaked, bool hh_outer, NcGdpGate gate) {
    (void)dk;
    dim3 grid(n_heads, dv / 8);
    const bool aligned =
        ((((uintptr_t)ssm_state | (ssm_hist ? (uintptr_t)ssm_hist : 0u)) & 15u) == 0u) &&
        ((((uintptr_t)q | (uintptr_t)k) & 7u) == 0u) &&
        ((((uintptr_t)v | (uintptr_t)out) & 3u) == 0u);
    static const bool block_on = !std::getenv("NC_GDP_BLOCK") || std::atoi(std::getenv("NC_GDP_BLOCK")) != 0;
    if (block_on && T >= 8 && ssm_hist == nullptr && dk == 128 && (dv & 7) == 0 && n_hh == 3 && aligned) {
        k_gdp_recurrence_block<<<grid, 128, 0, stream>>>(
            q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, dv,
            decay_lower_bound, neg_exp_a_prebaked, hh_outer);
        return;
    }
    if (dk == 128 && (dv & 7) == 0 && aligned) {
        ncpdl::launch(k_gdp_recurrence_warp128x8, grid, dim3(128), 0, stream,
            q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, dv, n_hh,
            decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer, gate);
        return;
    }
    k_gdp_recurrence_128x8<<<grid, 128, 0, stream>>>(
        q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, n_hh,
        decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer, gate);
}

// ============================================================================
// Exact FP32 WY Chunked Prefill for Householder-3 Gated Delta Product (C=32)
// Exact algebraic identity in FP32 across all SMs (sm_75..sm_120a), zero divergence.
