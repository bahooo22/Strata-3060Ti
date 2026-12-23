// kernels: kernels_fp8.cuh - part 04 of the kernels split. fp8 block-32 gemv/dequant, q8_1 pack, dot16/q8 dp4a
// ============================================================================
__device__ __forceinline__ float d_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t e = (b >> 3) & 0x0Fu;
    uint32_t m = b & 0x07u;
    if (e == 0u) {
        float v = (float)m * (1.0f / 512.0f);
        return (b & 0x80u) ? -v : v;
    }
    uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
    return __uint_as_float(bits);
}

template <typename OutT>
__global__ void k_fp8_block32_gemv_m1(const __nv_bfloat16* __restrict__ A,
                                      const uint8_t* __restrict__ W_fp8,
                                      const uint8_t* __restrict__ W_e8m0,
                                      OutT* __restrict__ C,
                                      int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int j = lane; j < K16; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float sc = d_e8m0_to_f32(__ldg(s_row + (j >> 1)));
        uint4 av0 = __ldg(a_row + (j << 1) + 0);
        uint4 av1 = __ldg(a_row + (j << 1) + 1);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
        const uint32_t* a32_0 = reinterpret_cast<const uint32_t*>(&av0);
        const uint32_t* a32_1 = reinterpret_cast<const uint32_t*>(&av1);

        float bacc = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 1]);
            bacc = fmaf(d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu), a23.x,
                   fmaf(d_fp8_e4m3_to_f32(wp >> 24), a23.y, bacc))));
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[2 + u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 1]);
            bacc = fmaf(d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu), a23.x,
                   fmaf(d_fp8_e4m3_to_f32(wp >> 24), a23.y, bacc))));
        }
        acc = fmaf(bacc, sc, acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

template <typename OutT>
__global__ void k_fp8_block32_gemv_vec(const __nv_bfloat16* __restrict__ A,
                                       const uint8_t* __restrict__ W_fp8,
                                       const uint8_t* __restrict__ W_e8m0,
                                       OutT* __restrict__ C,
                                       int M, int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);

    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = lane; j < K16; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float sc = d_e8m0_to_f32(__ldg(s_row + (j >> 1)));
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        float wf[16];
        #pragma unroll
        for (int u = 0; u < 16; ++u) wf[u] = d_fp8_e4m3_to_f32(wb[u]);

        const int kbase = j << 4;
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m >= M) break;
            const uint4* a_ptr = reinterpret_cast<const uint4*>(A + (int64_t)m * K + kbase);
            uint4 av0 = __ldg(a_ptr + 0);
            uint4 av1 = __ldg(a_ptr + 1);
            float dot=0;
            const uint32_t* a0 = reinterpret_cast<const uint32_t*>(&av0);
            const uint32_t* a1 = reinterpret_cast<const uint32_t*>(&av1);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = nc_bf162_to_f32x2_dev(a0[u]);
                dot = fmaf(wf[2 * u], af.x, fmaf(wf[2 * u + 1], af.y, dot));
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = nc_bf162_to_f32x2_dev(a1[u]);
                dot = fmaf(wf[8 + 2 * u], af.x, fmaf(wf[8 + 2 * u + 1], af.y, dot));
            }
            acc[m]=fmaf(dot,sc,acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m >= M) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

__global__ void k_fp8_block32_dequant_bf16(const uint8_t* __restrict__ W_fp8,
                                           const uint8_t* __restrict__ W_e8m0,
                                           __nv_bfloat16* __restrict__ W_bf16,
                                           int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_bf16[idx] = nc_f32_to_bf16_dev(v);
}

__global__ void k_fp8_block32_dequant_f16(const uint8_t* __restrict__ W_fp8,
                                          const uint8_t* __restrict__ W_e8m0,
                                          __half* __restrict__ W_f16,
                                          int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_f16[idx] = __float2half(v);
}

// Symmetric Q8_1. The zero point is zero, so no row-sum correction is needed.
__global__ void k_q8_1_pack(const __nv_bfloat16* x,int8_t* out,float* scale,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float v=__bfloat162float(x[i]),a=fabsf(v);
    #pragma unroll
    for(int k=16;k;k/=2)a=fmaxf(a,__shfl_xor_sync(~0u,a,k));
    float d=a*(1.f/127.f);
    if(!(i&31))scale[i/32]=d;
    out[i]=d>0?max(-127,min(127,__float2int_rn(v/d))):0;
}

__device__ __forceinline__ int dot16(uint4 a,uint4 b,int s){
    s=__dp4a(int(a.x),int(b.x),s);
    s=__dp4a(int(a.y),int(b.y),s);
    s=__dp4a(int(a.z),int(b.z),s);
    return __dp4a(int(a.w),int(b.w),s);
}

template<int M,int FixedBlocks,class O>
__global__ void k_q8_dp4a(const uint4* __restrict__ x,const float* __restrict__ dx,
                           const uint4* __restrict__ w,const __half* __restrict__ dw,
                           O* __restrict__ y,int N,int shape,float relu) {
    const int blocks=FixedBlocks?FixedBlocks:shape;
    constexpr int lanes=FixedBlocks==12 ? 16 : 32;
    int row=(blockIdx.x*128+threadIdx.x)/lanes,lane=threadIdx.x%lanes;
    if(row>=N)return;
    float acc[M]={};
    for(int b=lane;b<blocks;b+=lanes){
        int p=row*blocks+b;
        uint4 a=w[2*p],c=w[2*p+1];
        float d=__half2float(dw[p]);
        #pragma unroll
        for(int m=0;m<M;m++){
            int i=m*blocks+b;
            int s=dot16(c,x[2*i+1],dot16(a,x[2*i],0));
            acc[m]=fmaf(float(s),d*dx[i],acc[m]);
        }
    }
    #pragma unroll
    for(int m=0;m<M;m++){
        float v=acc[m];
        #pragma unroll
        for(int off=lanes/2;off;off>>=1)v+=__shfl_xor_sync(__activemask(),v,off,lanes);
        if(!lane){
            if constexpr(std::is_same_v<O,__nv_bfloat16>)
                if(relu>0)v=d_clamped_relu2(d_bf16_round(v),relu,1.f/relu);
            y[m*N+row]=v;
        }
    }
}

// Eight warps produce one complete block of 32 activated channels.
// Preserve the DP4A accumulation order and both BF16 rounding points.
template<int M>
__global__ void k_q8_w1_pack(const uint4* __restrict__ x,const float* __restrict__ dx,
                              const uint4* __restrict__ w,const __half* __restrict__ dw,
                              __nv_bfloat16* y,int8_t* next,int N,float relu) {
    __shared__ __nv_bfloat16 result[M][32];
    int wid=threadIdx.x>>5, lane=threadIdx.x&31, base=blockIdx.x*32;
    #pragma unroll 1
    for(int r=wid;r<32;r+=8){
        float acc[M]={};
        #pragma unroll
        for(int b=lane;b<96;b+=32){
            int p=(base+r)*96+b;
            uint4 a=w[2*p],c=w[2*p+1];
            float d=__half2float(dw[p]);
            #pragma unroll
            for(int m=0;m<M;m++){
                int i=m*96+b;
                int z=dot16(c,x[2*i+1],dot16(a,x[2*i],0));
                acc[m]=fmaf(float(z),d*dx[i],acc[m]);
            }
        }
        #pragma unroll
        for(int m=0;m<M;m++){
            float v=warp_reduce_sum(acc[m]);
            if(!lane)result[m][r]=__float2bfloat16(d_clamped_relu2(d_bf16_round(v),relu,1.f/relu));
        }
    }
    __syncthreads();
    if(wid<M){
        int i=wid*N+base+lane;
        y[i]=result[wid][lane];
        pack32::one(next,i,M*N,result[wid][lane]);
    }
}

template<class O>
static void q8_small(const __nv_bfloat16* a,const NcLinearWeight& w,O* y,int M,cudaStream_t stream){
    int n=M*w.K;
    float* dx=reinterpret_cast<float*>(w.act+n);
    if(!w.prepacked)k_q8_1_pack<<<(n+255)/256,256,0,stream>>>(a,w.act,dx,n);
    if constexpr(std::is_same_v<O,__nv_bfloat16>){
        if(w.pack_relu){
            #define W1(R) k_q8_w1_pack<R><<<w.N/32,256,0,stream>>>( \
                reinterpret_cast<uint4*>(w.act),dx,reinterpret_cast<uint4*>(w.q8),w.scale,y,w.pack_relu,w.N,w.relu_scale)
            switch(M){
                case 1:W1(1);break;
                case 2:W1(2);break;
                case 3:W1(3);break;
                case 4:W1(4);break;
            }
            #undef W1
            return;
        }
    }
    // Unroll the bandwidth-limited single-iteration shapes and 4-row
    // shared down. Leave the 64K-row LM head on the generic path.
    #define Q8_TILE(R,NB) k_q8_dp4a<R,NB><<<(NB==12?(w.N+7)/8:(w.N+3)/4),128,0,stream>>>( \
        reinterpret_cast<uint4*>(w.act),dx,reinterpret_cast<uint4*>(w.q8),w.scale,y,w.N,w.K/32,w.relu_scale)
    if(M==1 && w.K==384){Q8_TILE(1,12);return;}
    if(M==1 && w.K==768){Q8_TILE(1,24);return;}
    if(M==4 && w.K==384){Q8_TILE(4,12);return;}
    if(M==4 && w.K==768){Q8_TILE(4,24);return;}
    if(M==4 && w.K==4096){Q8_TILE(4,128);return;}
    switch(M){
        case 1:Q8_TILE(1,0);break;
        case 2:Q8_TILE(2,0);break;
        case 3:Q8_TILE(3,0);break;
        case 4:Q8_TILE(4,0);break;
    }
    #undef Q8_TILE
}

template<class O>
__global__ void k_q8_gemv(const __nv_bfloat16* a, const int8_t* w, const __half* d,
                          O* out, int M,int N,int K) {
    int row=blockIdx.x*4+threadIdx.x/32;
    if(row>=N) return;
    int lane=threadIdx.x&31;
    float acc[4]={};
    for(int j=lane;j<K/8;j+=32) {
        int p=row*K+j*8;
        uint2 x=__ldg(reinterpret_cast<const uint2*>(w+p));
        float sc=__half2float(d[p/32]);
        #pragma unroll
        for(int m=0;m<4;++m) {
            if (m>=M) break;
            uint4 v=__ldg(reinterpret_cast<const uint4*>(a+m*K)+j);
            const uint32_t words[]={v.x,v.y,v.z,v.w};
            #pragma unroll
            for(int z=3;z>=0;--z){
                unsigned u=(z>=2?x.y:x.x)>>((z&1)*16);
                float2 f=nc_bf162_to_f32x2_dev(words[z]);
                acc[m]=fmaf(float(int8_t(u))*sc,f.x,fmaf(float(int8_t(u>>8))*sc,f.y,acc[m]));
            }
        }
    }
    #pragma unroll
    for(int m=0;m<4;++m) {
        if(m>=M)break;
        float v=warp_reduce_sum(acc[m]);
        if(!lane)out[m*N+row]=v;
    }
}
// Route Q6 before all legacy Q8 dispatch. Long batches
// expand into the existing BF16 scratch used by cuBLAS.
template<class O>
static void packed_linear(cublasHandle_t handle,const __nv_bfloat16* x,const NcLinearWeight& w,
                          O* y,int rows,__nv_bfloat16* scratch,cudaStream_t stream) {
    const int n=w.N*w.K;
    auto weight=sm86::Q6_B32::from(w.q8,w.scale,n);
    if(rows<=4 && sm86::nc_dense_lowbit_sm86(x,weight,w.act,y,w.N,w.K,rows,stream,
                                              w.relu_scale,w.prepacked))return;
    sm86::nc_dense_expand_sm86(weight,scratch,n,stream);
    if constexpr(std::is_same_v<O,float>){
        nc_bf16_linear_f32(handle,x,scratch,y,rows,w.N,w.K,stream,nullptr);
    }else{
        nc_bf16_linear(handle,x,scratch,y,rows,w.N,w.K,stream,nullptr);
        if(w.relu_scale>0)nc_clamped_relu2_inplace(y,rows*w.N,w.relu_scale,stream);
    }
}
__global__ void k_fp8_block32_dequant_f32(const uint8_t* __restrict__ W_fp8,
                                          const uint8_t* __restrict__ W_e8m0,
                                          float* __restrict__ W_f32,
                                          int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    W_f32[idx] = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
}

void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream,
               const uint8_t* A_act_img, uint8_t* act_scratch,
               size_t scratch_elems) {
    if (W.q8) {
        // A 5/6-row verify must use decode arithmetic, including the head.
        if (W.tp && M > 4 && M <= 6) {
            nc_linear(handle, A, W, C, 4, scratch, stream, A_act_img, act_scratch, scratch_elems);
            nc_linear(handle, A + 4 * W.K, W, C + 4 * W.N, M - 4, scratch, stream, A_act_img, act_scratch, scratch_elems);
            return;
        }
        if (W.bits == 6) { packed_linear(handle, A, W, C, M, scratch, stream); return; }
        if (M <= 4 && W.act && sm86::nc_q8_smallk_sm86(A, W, C, M, stream)) return;
        if (M <= 4 && W.act) q8_small(A, W, C, M, stream);
        else if (M <= 4) k_q8_gemv<<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.q8, W.scale, C, M, W.N, W.K);
        else {
            int n = W.N * W.K;
            sm86::nc_q8_expand_fast_sm86(W.q8, W.scale, scratch, n, stream);
            nc_bf16_linear(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
        }
        return;
    }
    if (M > 6 && W.bf16 != nullptr) {
        nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (W.qtype != NcQuantType::BF16 && W.qtype != NcQuantType::FP8_B32) {
        nc_kquant_linear(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream, scratch_elems);
        return;
    }
    if (!W.is_fp8 && W.qtype == NcQuantType::BF16) {
        if (W.relu_scale > 0 && M <= 4) {
            launch_bf16_gemv_small<__nv_bfloat16>(A, W.bf16, C, M, W.N, W.K, stream, W.relu_scale);
            return;
        }
        nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (!W.paired_fp8 && M == 1 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_m1<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        return;
    }
    if (M <= 6 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    const int64_t total = (int64_t)W.N * W.K;
    const int sm = current_device_sm();
    const bool has_bf16_tc = (sm >= 80);
    const bool fp32_pf = (sm < 70);
    const size_t need = has_bf16_tc
        ? (size_t)total
        : (fp32_pf ? (size_t)2 * ((size_t)total + (size_t)M * (size_t)W.K + (size_t)M * (size_t)W.N)
                   : ((size_t)total + (size_t)M * (size_t)W.K + (size_t)M * (size_t)W.N));
    if (scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if ((W.K & 15) == 0) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_fp8_block32_gemv_vec<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * W.K, W.fp8, W.e8m0, C + (int64_t)m * W.N, mc, W.N, W.K);
            }
            return;
        }
        std::fprintf(stderr, "[nc] ERROR: nc_linear FP8 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)scratch);
        return;
    }
    if (has_bf16_tc) {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, scratch, W.N, W.K);
        nc_bf16_linear(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else if (fp32_pf) {
        float* w_f32 = reinterpret_cast<float*>(scratch);
        float* a_f32 = w_f32 + total;
        float* c_f32 = a_f32 + (int64_t)M * W.K;
        k_fp8_block32_dequant_f32<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f32, W.N, W.K);
        int64_t na = (int64_t)M * W.K, nc = (int64_t)M * W.N;
        k_bf16_to_f32_cvt<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f32, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f32, CUDA_R_32F, W.K, a_f32, CUDA_R_32F, W.K, &beta,
                     c_f32, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_linear fp8 f32");
        k_f32_to_bf16_cvt<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f32, C, nc);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        __half* c_f16 = a_f16 + (int64_t)M * W.K;
        k_fp8_block32_dequant_f16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f16, W.N, W.K);
        int64_t na = (int64_t)M * W.K, nc = (int64_t)M * W.N;
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                     c_f16, CUDA_R_16F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "nc_linear fp8 f16");
        k_f16_to_bf16<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f16, C, nc);
    }
}

bool nc_can_cache_linear_bf16(const NcLinearWeight& W) {
    if (W.bf16 != nullptr || W.N <= 0 || W.K <= 0) return false;
    if (W.qtype == NcQuantType::FP8_B32 || W.is_fp8) return W.fp8 != nullptr && W.e8m0 != nullptr;
    return W.raw != nullptr && (
        W.qtype == NcQuantType::Q4_K || W.qtype == NcQuantType::Q6_K ||
        W.qtype == NcQuantType::Q5_K || W.qtype == NcQuantType::Q3_K ||
        W.qtype == NcQuantType::Q8_0);
}

void nc_cache_linear_bf16(const NcLinearWeight& W, __nv_bfloat16* dst_bf16, cudaStream_t stream) {
    if (!dst_bf16 || !nc_can_cache_linear_bf16(W)) return;
    const int64_t total = (int64_t)W.N * W.K;
    if (W.qtype == NcQuantType::FP8_B32 || W.is_fp8) {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, dst_bf16, W.N, W.K);
    } else {
        nc_dequant_to_bf16(W.qtype, W.raw, dst_bf16, total, stream);
    }
}

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream,
                   const uint8_t* A_act_img, uint8_t* act_scratch,
                   size_t scratch_elems) {
    if (W.q8) {
        // A 5/6-row verify must use decode arithmetic, including the head.
        if (W.tp && M > 4 && M <= 6) {
            nc_linear_f32(handle, A, W, C, 4, scratch, stream, A_act_img, act_scratch, scratch_elems);
            nc_linear_f32(handle, A + 4 * W.K, W, C + 4 * W.N, M - 4, scratch, stream, A_act_img, act_scratch, scratch_elems);
            return;
        }
        if (W.bits == 6) { packed_linear(handle, A, W, C, M, scratch, stream); return; }
        if (M <= 4 && W.act && sm86::nc_q8_smallk_sm86(A, W, C, M, stream)) return;
        if (M <= 4 && W.act) q8_small(A, W, C, M, stream);
        else if (M <= 4) k_q8_gemv<<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.q8, W.scale, C, M, W.N, W.K);
        else {
            int n = W.N * W.K;
            sm86::nc_q8_expand_fast_sm86(W.q8, W.scale, scratch, n, stream);
            nc_bf16_linear_f32(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
        }
        return;
    }
    if (M > 6 && W.bf16 != nullptr) {
        nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (W.qtype != NcQuantType::BF16 && W.qtype != NcQuantType::FP8_B32) {
        nc_kquant_linear_f32(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream, scratch_elems);
        return;
    }
    if (!W.is_fp8 && W.qtype == NcQuantType::BF16) {
        if (W.relu_scale > 0 && M <= 4) {
            launch_bf16_gemv_small<float>(A, W.bf16, C, M, W.N, W.K, stream, W.relu_scale);
            return;
        }
        nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (!W.paired_fp8 && M == 1 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_m1<float><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        return;
    }
    if (M <= 6 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<float><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    const int64_t total = (int64_t)W.N * W.K;
    const int sm = current_device_sm();
    const bool has_bf16_tc = (sm >= 80);
    const bool fp32_pf = (sm < 70);
    const size_t need = has_bf16_tc
        ? (size_t)total
        : (fp32_pf ? (size_t)2 * ((size_t)total + (size_t)M * (size_t)W.K)
                   : ((size_t)total + (size_t)M * (size_t)W.K));
    if (scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if ((W.K & 15) == 0) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_fp8_block32_gemv_vec<float><<<(W.N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * W.K, W.fp8, W.e8m0, C + (int64_t)m * W.N, mc, W.N, W.K);
            }
            return;
        }
        std::fprintf(stderr, "[nc] ERROR: nc_linear_f32 FP8 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)scratch);
        return;
    }
    if (has_bf16_tc) {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, scratch, W.N, W.K);
        nc_bf16_linear_f32(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else if (fp32_pf) {
        float* w_f32 = reinterpret_cast<float*>(scratch);
        float* a_f32 = w_f32 + total;
        k_fp8_block32_dequant_f32<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f32, W.N, W.K);
        int64_t na = (int64_t)M * W.K;
        k_bf16_to_f32_cvt<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f32, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f32, CUDA_R_32F, W.K, a_f32, CUDA_R_32F, W.K, &beta,
                     C, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_linear_f32 fp8 f32");
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        k_fp8_block32_dequant_f16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f16, W.N, W.K);
        int64_t na = (int64_t)M * W.K;
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                     C, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "nc_linear_f32 fp8 f16");
    }
}

// ============================================================================
// 4. GDP (Gated Delta Product, Householder-3, 192-block high-occupancy 128x8)
