// kernels: kernels_gdp_wy.cuh - part 06 of the kernels split. gdp WY prepare/factor/store/invert helpers
// ============================================================================
struct alignas(128) GdpWyBlock {
    float qk[128][128];
    float gram[128][96];
    float rhs[96][192];
    float wu[128][192];
    float r[160][96];
    float y[160][64];
    float beta[96];
    float g[32];
    float total;
};

__device__ __forceinline__ float4 d_gdp_wy_norm4(const __nv_bfloat16* x, int lane) {
    const __nv_bfloat16* p = x + lane * 4;
    float4 a = make_float4(nc_bf16_to_f32_dev(p[0]), nc_bf16_to_f32_dev(p[1]),
                           nc_bf16_to_f32_dev(p[2]), nc_bf16_to_f32_dev(p[3]));
    float sq = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    sq = warp_reduce_sum(sq);
    float inv = rsqrtf(sq + 1e-6f);
    return make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
}

__global__ void k_gdp_wy_prepare(const __nv_bfloat16* __restrict__ q,
                                 const __nv_bfloat16* __restrict__ k,
                                 const __nv_bfloat16* __restrict__ v,
                                 const __nv_bfloat16* __restrict__ decay_raw,
                                 const __nv_bfloat16* __restrict__ beta_raw,
                                 const float* __restrict__ A_log,
                                 const float* __restrict__ dt_bias,
                                 GdpWyBlock* __restrict__ blocks,
                                 int T, int H, float decay_lower_bound,
                                 bool neg_exp_a_prebaked, bool hh_outer) {
    const int b = blockIdx.y;
    const int h = b % H;
    const int t0 = (b / H) * 32;
    const int i = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int l = threadIdx.x & 31;
    const int t = t0 + (i < 96 ? (i / 3) : (i - 96));
    const int th = t * H + h;
    GdpWyBlock& z = blocks[b];

    float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < T) {
        if (i < 96) {
            const int u = i % 3;
            const int64_t kh_idx = hh_outer ? (((int64_t)t * 3 + u) * H + h)
                                            : ((((int64_t)t * H + h) * 3) + u);
            x = d_gdp_wy_norm4(k + kh_idx * 128, l);
        } else {
            float4 qn = d_gdp_wy_norm4(q + (int64_t)th * 128, l);
            const float qs = rsqrtf(128.0f);
            x = make_float4(qn.x * qs, qn.y * qs, qn.z * qs, qn.w * qs);
        }
    }
    reinterpret_cast<float4*>(z.qk[i])[l] = x;

    if (i < 96) {
        const int u = i % 3;
        const int64_t kh_idx = hh_outer ? (((int64_t)t * 3 + u) * H + h)
                                        : ((((int64_t)t * H + h) * 3) + u);
        if (l == 0) {
            z.beta[i] = (t < T) ? d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx])) : 0.0f;
            if (u == 0) {
                if (t < T) {
                    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
                    const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + dt_bias[h];
                    z.g[i / 3] = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
                } else {
                    z.g[i / 3] = 1.0f;
                }
            }
        }
        for (int d = l; d < 64; d += 32) {
            z.rhs[i][128 + d] = (t < T) ? nc_bf16_to_f32_dev(v[kh_idx * 64 + d]) : 0.0f;
        }
    }
}

template <int M>
__device__ __forceinline__ void d_gdp_wy_invert(float (&L)[96][97]) {
    constexpr int bottom = (M == 64) ? 32 : M;
    constexpr int items = ((96 + 2 * M - 1) / (2 * M)) * M * bottom;
    constexpr int count = (items + 255) / 256;
    float v[count];
    #pragma unroll
    for (int phase = 0; phase < 2; ++phase) {
        #pragma unroll
        for (int j = 0; j < count; ++j) {
            const int id = j * 256 + threadIdx.x;
            const int base = (id / (M * bottom)) * (2 * M);
            const int row = base + M + (id / M) % bottom;
            const int col = base + (id % M);
            float x = 0.0f;
            if (row < 96) {
                #pragma unroll 4
                for (int kk = 0; kk < (phase ? bottom : M); ++kk) {
                    const int p = base + (phase ? M : 0) + kk;
                    x = fmaf(L[row][p], L[p][col], x);
                }
            }
            v[j] = phase ? -x : x;
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < count; ++j) {
            const int id = j * 256 + threadIdx.x;
            const int base = (id / (M * bottom)) * (2 * M);
            const int row = base + M + (id / M) % bottom;
            const int col = base + (id % M);
            if (row < 96) L[row][col] = v[j];
        }
        __syncthreads();
    }
}

__global__ void k_gdp_wy_factor(GdpWyBlock* __restrict__ blocks) {
    GdpWyBlock& z = blocks[blockIdx.x];
    __shared__ float L[96][97];
    __shared__ float g[32][33];
    const int id = threadIdx.x;
    if (id < 32) {
        float f = 1.0f;
        for (int j = id; j >= 0; --j) {
            g[id][j + 1] = f;
            f *= z.g[j];
        }
        g[id][0] = f;
    }
    __syncthreads();
    for (int p = id; p < 96 * 96; p += 256) {
        const int i = p / 96, j = p % 96;
        L[i][j] = (j == i) ? 1.0f : ((j < i) ? (z.beta[i] * z.gram[i][j] * g[i / 3][j / 3 + 1]) : 0.0f);
    }
    __syncthreads();
    d_gdp_wy_invert<1>(L);
    d_gdp_wy_invert<2>(L);
    d_gdp_wy_invert<4>(L);
    d_gdp_wy_invert<8>(L);
    d_gdp_wy_invert<16>(L);
    d_gdp_wy_invert<32>(L);
    d_gdp_wy_invert<64>(L);
    for (int p = id; p < 96 * 96; p += 256) {
        const int i = p / 96, j = p % 96;
        z.gram[i][j] = L[i][j] * z.beta[j];
    }
    for (int p = id; p < 128 * 96; p += 256) {
        const int i = p / 128, j = p % 128;
        const float kk = z.qk[i][j];
        z.rhs[i][j] = -g[i / 3][0] * kk;
        z.r[32 + j][i] = g[31][i / 3 + 1] * kk;
    }
    for (int p = id; p < 32 * 96; p += 256) {
        const int i = p / 96, j = p % 96;
        z.r[i][j] = ((j / 3) <= i) ? (g[i][j / 3 + 1] * z.gram[96 + i][j]) : 0.0f;
    }
    if (id == 0) z.total = g[31][0];
    for (int p = id; p < 32 * 192; p += 256) {
        const int i = p / 192, j = p % 192;
        z.wu[96 + i][j] = (j < 128) ? (g[i][0] * z.qk[96 + i][j]) : 0.0f;
    }
}

__global__ void k_gdp_wy_store(float* __restrict__ ssm_state,
                               __nv_bfloat16* __restrict__ out,
                               const GdpWyBlock* __restrict__ blocks,
                               int T, int H, int start) {
    const int h = blockIdx.y;
    const GdpWyBlock& z = blocks[h];
    for (int p = blockIdx.x * 256 + threadIdx.x; p < 160 * 64; p += gridDim.x * 256) {
        const int i = p / 64, j = p % 64;
        const float y = z.y[i][j];
        if (i < 32) {
            if (start + i < T) {
                out[((int64_t)(start + i) * H + h) * 64 + j] = nc_f32_to_bf16_dev(y + z.wu[96 + i][128 + j]);
            }
        } else {
            const int64_t idx = ((int64_t)h * 64 + j) * 128 + (i - 32);
            ssm_state[idx] = fmaf(z.total, ssm_state[idx], y);
        }
    }
}

// sp-pp-trunk: the sequential part of the WY prefill for all chunks of a call in ONE kernel (it was 2 batched cuBLAS SGEMMs + k_gdp_wy_store per 32-token chunk:
// 3 launches x 64 chunks per layer, 2.3 of 3.8 ms per GDP layer on a 4090). The value columns j of one head are independent in both products, so a block
// owns JW of the 64 columns of one head and keeps its state slice S[JW][128] in shared memory for the whole call. Per chunk (same algebra as the GEMM pair):
//   U[m][j] = wu[m][128 + j] + sum_i wu[m][i] * S[j][i]                (m < 128; rows >= 96 start from 0: the query rows' old-state part)
//   y[i][j] = sum_{k<96} r[i][k] * U[k][j]                             (i < 160)
//   out[start + i][h][j] = bf16(y[i][j] + U[96 + i][j])   (i < 32);    S[j][i - 32] = total * S[j][i - 32] + y[i][j]   (i >= 32)
// FP32 throughout; only the order of the sums differs from the cuBLAS path.
__device__ __forceinline__ void wy_reduce8(float (&v)[8], int lane) {
    // 8 values per lane, summed over the 32 lanes; afterwards lane l (any l with the same bits 4..2) holds value index ((l>>4)&1)*4 + ((l>>3)&1)*2 + ((l>>2)&1)
    const bool b4 = (lane & 16) != 0, b3 = (lane & 8) != 0, b2 = (lane & 4) != 0;
    float w[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = (b4 ? v[k + 4] : v[k]) + __shfl_xor_sync(0xffffffffu, b4 ? v[k] : v[k + 4], 16);
    float x[2];
    #pragma unroll
    for (int k = 0; k < 2; ++k) x[k] = (b3 ? w[k + 2] : w[k]) + __shfl_xor_sync(0xffffffffu, b3 ? w[k] : w[k + 2], 8);
    float y = (b2 ? x[1] : x[0]) + __shfl_xor_sync(0xffffffffu, b2 ? x[0] : x[1], 4);
    y += __shfl_xor_sync(0xffffffffu, y, 2);
    y += __shfl_xor_sync(0xffffffffu, y, 1);
    v[0] = y;
}

template <int JW, int NW>
__global__ void __launch_bounds__(NW * 32) k_gdp_wy_seq(float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
                                                        const GdpWyBlock* __restrict__ blocks, int nchunks, int T, int H) {
    static_assert(JW % 8 == 0, "JW");
    constexpr int NG = JW / 8, NT = NW * 32, RA = 128 / NW, RB = 160 / NW, BTA = RA < 8 ? RA : 8, BTB = 5;
    static_assert(RA % BTA == 0 && RB % BTB == 0, "batch");
    __shared__ __align__(16) float S_s[JW][128];
    __shared__ __align__(16) float U_s[JW][128];
    const int h = blockIdx.y, jb = blockIdx.x * JW;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int jj_l = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);  // the value index this lane holds after wy_reduce8
    const bool writer = (lane & 3) == 0;
    for (int p = threadIdx.x; p < JW * 128; p += NT) S_s[p / 128][p % 128] = ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)];
    __syncthreads();
    for (int c = 0; c < nchunks; ++c) {
        const GdpWyBlock& z = blocks[(int64_t)c * H + h];
        // ---- U ---- (rows in batches so the row loads are in flight together)
        #pragma unroll 1
        for (int mb = 0; mb < RA / BTA; ++mb) {
            float4 wv[BTA];
            float base[BTA][NG];
            #pragma unroll
            for (int u = 0; u < BTA; ++u) {
                const int m = warp + NW * (mb * BTA + u);
                wv[u] = *reinterpret_cast<const float4*>(&z.wu[m][lane * 4]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) base[u][g] = z.wu[m][128 + jb + g * 8 + jj_l];
            }
            #pragma unroll
            for (int u = 0; u < BTA; ++u) {
                const int m = warp + NW * (mb * BTA + u);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    float a[8];
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float4 s4 = *reinterpret_cast<const float4*>(&S_s[g * 8 + q][lane * 4]);
                        a[q] = fmaf(wv[u].w, s4.w, fmaf(wv[u].z, s4.z, fmaf(wv[u].y, s4.y, wv[u].x * s4.x)));
                    }
                    wy_reduce8(a, lane);
                    if (writer) U_s[g * 8 + jj_l][m] = a[0] + base[u][g];
                }
            }
        }
        __syncthreads();
        // ---- y, outputs, state ----
        const float total = z.total;
        #pragma unroll 1
        for (int ib = 0; ib < RB / BTB; ++ib) {
            float rr[BTB][3];
            #pragma unroll
            for (int u = 0; u < BTB; ++u) {
                const int i = warp + NW * (ib * BTB + u);
                rr[u][0] = z.r[i][lane];
                rr[u][1] = z.r[i][lane + 32];
                rr[u][2] = z.r[i][lane + 64];
            }
            #pragma unroll
            for (int u = 0; u < BTB; ++u) {
                const int i = warp + NW * (ib * BTB + u);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    float a[8];
                    #pragma unroll
                    for (int q = 0; q < 8; ++q)
                        a[q] = fmaf(rr[u][2], U_s[g * 8 + q][lane + 64], fmaf(rr[u][1], U_s[g * 8 + q][lane + 32], rr[u][0] * U_s[g * 8 + q][lane]));
                    wy_reduce8(a, lane);
                    if (writer) {
                        const int jl = g * 8 + jj_l;
                        if (i < 32) {
                            const int t = c * 32 + i;
                            if (t < T) out[((int64_t)t * H + h) * 64 + jb + jl] = nc_f32_to_bf16_dev(a[0] + U_s[jl][96 + i]);
                        } else {
                            S_s[jl][i - 32] = fmaf(total, S_s[jl][i - 32], a[0]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    for (int p = threadIdx.x; p < JW * 128; p += NT) ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)] = S_s[p / 128][p % 128];
}

// v2 of the above: no cross-lane reductions. A thread owns (row, 4 columns j) and walks the K dimension with float4 loads of the row (the 4 state / U
// vectors come from shared memory): 16 FMA per 1 global + 4 shared float4 loads, no shuffles. 8 columns per block, 320 threads.
__global__ void __launch_bounds__(320) k_gdp_wy_seq2(float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
                                                     const GdpWyBlock* __restrict__ blocks, int nchunks, int T, int H) {
    constexpr int JW = 8, LD = 132;
    __shared__ __align__(16) float S_s[JW][LD];
    __shared__ __align__(16) float U_s[JW][LD];
    const int h = blockIdx.y, jb = blockIdx.x * JW;
    const int tid = threadIdx.x;
    const int row = tid >> 1, jg = tid & 1;
    for (int p = tid; p < JW * 128; p += 320) S_s[p / 128][p % 128] = ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)];
    __syncthreads();
    for (int c = 0; c < nchunks; ++c) {
        const GdpWyBlock& z = blocks[(int64_t)c * H + h];
        if (tid < 256) {  // U[m][4jg..4jg+3], m = row
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            const float4* wr = reinterpret_cast<const float4*>(&z.wu[row][0]);
            #pragma unroll 8
            for (int i4 = 0; i4 < 32; ++i4) {
                const float4 w = wr[i4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 s4 = *reinterpret_cast<const float4*>(&S_s[4 * jg + q][i4 * 4]);
                    acc[q] = fmaf(w.w, s4.w, fmaf(w.z, s4.z, fmaf(w.y, s4.y, fmaf(w.x, s4.x, acc[q]))));
                }
            }
            const float4 bs = *reinterpret_cast<const float4*>(&z.wu[row][128 + jb + 4 * jg]);
            U_s[4 * jg + 0][row] = acc[0] + bs.x;
            U_s[4 * jg + 1][row] = acc[1] + bs.y;
            U_s[4 * jg + 2][row] = acc[2] + bs.z;
            U_s[4 * jg + 3][row] = acc[3] + bs.w;
        }
        __syncthreads();
        {  // y[row][4jg..4jg+3], row < 160
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            const float4* rr = reinterpret_cast<const float4*>(&z.r[row][0]);
            #pragma unroll 8
            for (int k4 = 0; k4 < 24; ++k4) {
                const float4 r = rr[k4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 u4 = *reinterpret_cast<const float4*>(&U_s[4 * jg + q][k4 * 4]);
                    acc[q] = fmaf(r.w, u4.w, fmaf(r.z, u4.z, fmaf(r.y, u4.y, fmaf(r.x, u4.x, acc[q]))));
                }
            }
            if (row < 32) {
                const int t = c * 32 + row;
                if (t < T) {
                    __nv_bfloat16* op = out + ((int64_t)t * H + h) * 64 + jb + 4 * jg;
                    __nv_bfloat162 o0, o1;
                    o0.x = nc_f32_to_bf16_dev(acc[0] + U_s[4 * jg + 0][96 + row]);
                    o0.y = nc_f32_to_bf16_dev(acc[1] + U_s[4 * jg + 1][96 + row]);
                    o1.x = nc_f32_to_bf16_dev(acc[2] + U_s[4 * jg + 2][96 + row]);
                    o1.y = nc_f32_to_bf16_dev(acc[3] + U_s[4 * jg + 3][96 + row]);
                    reinterpret_cast<__nv_bfloat162*>(op)[0] = o0;
                    reinterpret_cast<__nv_bfloat162*>(op)[1] = o1;
                }
            } else {
                const float total = z.total;
                #pragma unroll
                for (int q = 0; q < 4; ++q) S_s[4 * jg + q][row - 32] = fmaf(total, S_s[4 * jg + q][row - 32], acc[q]);
            }
        }
        __syncthreads();
    }
    for (int p = tid; p < JW * 128; p += 320) ssm_state[((int64_t)h * 64 + jb + p / 128) * 128 + (p % 128)] = S_s[p / 128][p % 128];
}

size_t nc_gdp_wy_workspace_bytes(int max_sub_T, int n_heads) {
    const int chunks = (max_sub_T + 31) / 32;
    return (size_t)chunks * (size_t)n_heads * sizeof(GdpWyBlock);
}

bool nc_gdp_wy_prefill(cublasHandle_t cublas, void* workspace, size_t workspace_bytes,
                       const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, float decay_lower_bound, cudaStream_t stream,
                       bool neg_exp_a_prebaked, bool hh_outer) {
    if (!cublas || !workspace || T <= 0 || n_heads <= 0) return false;
    const size_t per_chunk_bytes = (size_t)n_heads * sizeof(GdpWyBlock);
    const int max_chunks = (int)(workspace_bytes / per_chunk_bytes);
    if (max_chunks < 1) return false;
    const int max_sub_T = max_chunks * 32;

    cublasSetStream(cublas, stream);
    constexpr long long stride = (long long)(sizeof(GdpWyBlock) / sizeof(float));
    const float one = 1.0f, zero = 0.0f;
    auto mm = [&](int M, int N, int K, const float* A, int lda, const float* Bp, int ldb,
                  float* C, int ldc, int batch, bool tr, bool add, bool state) -> cublasStatus_t {
        return cublasSgemmStridedBatched(
            cublas, tr ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, K, &one,
            Bp, ldb, state ? 8192LL : stride,
            A, lda, stride,
            add ? &one : &zero,
            C, ldc, stride, batch);
    };

    GdpWyBlock* blocks = static_cast<GdpWyBlock*>(workspace);
    for (int t_off = 0; t_off < T; t_off += max_sub_T) {
        const int sub_T = (T - t_off < max_sub_T) ? (T - t_off) : max_sub_T;
        const int count = ((sub_T + 31) / 32) * n_heads;
        const __nv_bfloat16* q_sub = q + (int64_t)t_off * n_heads * 128;
        const __nv_bfloat16* k_sub = k + (int64_t)t_off * 3 * n_heads * 128;
        const __nv_bfloat16* v_sub = v + (int64_t)t_off * 3 * n_heads * 64;
        const __nv_bfloat16* d_sub = decay_raw + (int64_t)t_off * n_heads;
        const __nv_bfloat16* b_sub = beta_raw + (int64_t)t_off * 3 * n_heads;
        __nv_bfloat16* o_sub = out + (int64_t)t_off * n_heads * 64;

        static const bool wyprof = std::getenv("NCX_WY_PROF") != nullptr;
        static cudaEvent_t pe[6];
        static double pacc[5] = {0, 0, 0, 0, 0};
        static int pcalls = 0;
        if (wyprof) { if (!pe[0]) for (auto& e : pe) cudaEventCreate(&e); cudaEventRecord(pe[0], stream); }
        k_gdp_wy_prepare<<<dim3(32, count), 128, 0, stream>>>(
            q_sub, k_sub, v_sub, d_sub, b_sub, A_log, dt_bias, blocks,
            sub_T, n_heads, decay_lower_bound, neg_exp_a_prebaked, hh_outer);
        if (wyprof) cudaEventRecord(pe[1], stream);

        GdpWyBlock* z = blocks;
        if (mm(128, 96, 128, &z->qk[0][0], 128, &z->qk[0][0], 128, &z->gram[0][0], 96, count, true, false, false) != CUBLAS_STATUS_SUCCESS)
            return false;
        if (wyprof) cudaEventRecord(pe[2], stream);
        k_gdp_wy_factor<<<count, 256, 0, stream>>>(z);
        if (wyprof) cudaEventRecord(pe[3], stream);
        if (mm(96, 192, 96, &z->gram[0][0], 96, &z->rhs[0][0], 192, &z->wu[0][0], 192, count, false, false, false) != CUBLAS_STATUS_SUCCESS)
            return false;

        if (wyprof) cudaEventRecord(pe[4], stream);
        // sp-pp-trunk: NCX_WY_SEQ=0 = the per-chunk cuBLAS pair + store; default = one persistent kernel (k_gdp_wy_seq). NCX_WY_CHECK=1 runs both and prints the difference.
        static const int seq_mode = std::getenv("NCX_WY_SEQ") ? std::atoi(std::getenv("NCX_WY_SEQ")) : 1;
        static const int seq_jw = std::getenv("NCX_WY_JW") ? std::atoi(std::getenv("NCX_WY_JW")) : 8;
        static const int seq_nw = std::getenv("NCX_WY_NW") ? std::atoi(std::getenv("NCX_WY_NW")) : 16;
        static const int seq_v2 = std::getenv("NCX_WY_V2") ? std::atoi(std::getenv("NCX_WY_V2")) : 1;
        static const bool seq_check = std::getenv("NCX_WY_CHECK") != nullptr;
        const int nch = (sub_T + 31) / 32;
        auto launch_seq = [&](float* st_ptr, __nv_bfloat16* o_ptr) {
            if (seq_v2) { k_gdp_wy_seq2<<<dim3(8, n_heads), 320, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads); return; }
            if (seq_jw == 16) {
                if (seq_nw == 16) k_gdp_wy_seq<16, 16><<<dim3(4, n_heads), 512, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads);
                else k_gdp_wy_seq<16, 8><<<dim3(4, n_heads), 256, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads);
            } else {
                if (seq_nw == 16) k_gdp_wy_seq<8, 16><<<dim3(8, n_heads), 512, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads);
                else k_gdp_wy_seq<8, 8><<<dim3(8, n_heads), 256, 0, stream>>>(st_ptr, o_ptr, blocks, nch, sub_T, n_heads);
            }
        };
        float* chk_state = nullptr;
        __nv_bfloat16* chk_out = nullptr;
        const size_t st_elems = (size_t)n_heads * 64 * 128, out_elems = (size_t)sub_T * n_heads * 64;
        if (seq_check) {
            cudaMalloc(&chk_state, st_elems * 4);
            cudaMalloc(&chk_out, out_elems * 2);
            cudaMemcpyAsync(chk_state, ssm_state, st_elems * 4, cudaMemcpyDeviceToDevice, stream);
            launch_seq(chk_state, chk_out);
        }
        if (seq_mode && !seq_check) {
            launch_seq(ssm_state, o_sub);
        } else
        for (int start = 0; start < sub_T; start += 32, z += n_heads) {
            if (mm(128, 64, 128, &z->wu[0][0], 192, ssm_state, 128, &z->wu[0][0] + 128, 192, n_heads, true, true, true) != CUBLAS_STATUS_SUCCESS)
                return false;
            if (mm(160, 64, 96, &z->r[0][0], 96, &z->wu[0][0] + 128, 192, &z->y[0][0], 64, n_heads, false, false, false) != CUBLAS_STATUS_SUCCESS)
                return false;
            k_gdp_wy_store<<<dim3(40, n_heads), 256, 0, stream>>>(ssm_state, o_sub, z, sub_T, n_heads, start);
        }
        if (seq_check) {
            cudaStreamSynchronize(stream);
            std::vector<float> a(st_elems), b(st_elems);
            std::vector<__nv_bfloat16> oa(out_elems), ob(out_elems);
            cudaMemcpy(a.data(), chk_state, st_elems * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), ssm_state, st_elems * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(oa.data(), chk_out, out_elems * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(ob.data(), o_sub, out_elems * 2, cudaMemcpyDeviceToHost);
            double ds = 0, ss = 0, d_o = 0, so = 0;
            for (size_t i = 0; i < st_elems; ++i) { ds = std::max(ds, (double)std::fabs(a[i] - b[i])); ss = std::max(ss, (double)std::fabs(b[i])); }
            for (size_t i = 0; i < out_elems; ++i) {
                const float x = __bfloat162float(oa[i]), y2 = __bfloat162float(ob[i]);
                d_o = std::max(d_o, (double)std::fabs(x - y2));
                so = std::max(so, (double)std::fabs(y2));
            }
            static int ncheck = 0;
            if (ncheck++ < 40) std::fprintf(stderr, "[wycheck] T=%d state maxdiff %.3e (max|S| %.3e) out maxdiff %.3e (max|o| %.3e)\n", sub_T, ds, ss, d_o, so);
            cudaFree(chk_state);
            cudaFree(chk_out);
        }
        if (wyprof) {
            cudaEventRecord(pe[5], stream);
            cudaEventSynchronize(pe[5]);
            float t[5];
            cudaEventElapsedTime(&t[0], pe[0], pe[1]);   // prepare
            cudaEventElapsedTime(&t[1], pe[1], pe[2]);   // gram gemm
            cudaEventElapsedTime(&t[2], pe[2], pe[3]);   // factor
            cudaEventElapsedTime(&t[3], pe[3], pe[4]);   // wu gemm
            cudaEventElapsedTime(&t[4], pe[4], pe[5]);   // sequential loop
            for (int i = 0; i < 5; ++i) pacc[i] += t[i];
            if (++pcalls % 28 == 0) {
                std::fprintf(stderr, "[wyprof] T=%d calls=%d ms/call: prepare %.3f gram %.3f factor %.3f wu %.3f loop %.3f\n", sub_T, pcalls, pacc[0] / 28, pacc[1] / 28, pacc[2] / 28, pacc[3] / 28, pacc[4] / 28);
                for (double& x : pacc) x = 0;
            }
        }
    }
    return true;
}

__global__ void k_gdp_o_norm_gated(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ z,
                                   const __nv_bfloat16* __restrict__ w,
                                   __nv_bfloat16* __restrict__ out,
                                   int n_heads, int dv, float eps,
                                   uint8_t* __restrict__ out_act_q8, int K_tot, size_t cs, size_t dsz,
                                   int8_t* pack) {
    ncpdl::trigger();
    ncpdl::wait();
    int th  = blockIdx.x;
    int t   = th / n_heads;
    int h   = th % n_heads;
    int tid = threadIdx.x; // 0..63

    __shared__ float s_w[2];
    int64_t idx = (int64_t)th * dv + tid;
    float g = nc_bf16_to_f32_dev(x[idx]) * d_silu(nc_bf16_to_f32_dev(z[idx]));
    float sq = warp_reduce_sum(g * g);
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf(dv == 64 ? fmaf(s_w[0] + s_w[1], 1.0f / 64.0f, eps) : ((s_w[0] + s_w[1]) / (float)dv + eps));
    float wt = nc_bf16_to_f32_dev(w[(int64_t)h * dv + tid]);
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(g * inv_rms * wt);
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        const int col = h * dv + tid;
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), col >> 5, tid & 31,
                              out_act_q8 + (size_t)t * cs, K_tot, dsz);
    }
    if(pack)pack32::one(pack,idx,gridDim.x*dv,ob);
}

// Zero-barrier, zero-shared-mem 4-warps/block bf162 gated RMSNorm for prefill (dv == 64, T >= 16).
__global__ void k_gdp_o_norm_gated_warp64(const __nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ z,
                                          const __nv_bfloat16* __restrict__ w,
                                          __nv_bfloat16* __restrict__ out,
                                          int total_heads, int n_heads, float eps) {
    const int th = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (th >= total_heads) return;
    const int h = th % n_heads;
    const int lane = threadIdx.x & 31;
    const int64_t base = (int64_t)th * 64;
    const int64_t wbase = (int64_t)h * 64;
    const float2 xv = nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(x + base)[lane]);
    const float2 zv = nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(z + base)[lane]);
    const float2 wv = nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(w + wbase)[lane]);
    const float g0 = xv.x * d_silu(zv.x);
    const float g1 = xv.y * d_silu(zv.y);
    const float inv_rms = rsqrtf(warp_reduce_sum(g0 * g0 + g1 * g1) * (1.0f / 64.0f) + eps);
    reinterpret_cast<uint32_t*>(out + base)[lane] = nc_f32x2_to_bf162_bits(g0 * inv_rms * wv.x, g1 * inv_rms * wv.y);
}

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8, int8_t* pack) {
    const int K_tot = n_heads * head_v_dim;
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (head_v_dim & 31) == 0);
    if (!fuse_q8 && !pack && head_v_dim == 64 && T >= 16 &&
        ((((uintptr_t)x | (uintptr_t)z | (uintptr_t)w | (uintptr_t)out) & 3u) == 0u)) {
        const int total_heads = T * n_heads;
        k_gdp_o_norm_gated_warp64<<<(total_heads + 3) / 4, 128, 0, stream>>>(
            x, z, w, out, total_heads, n_heads, eps);
        return;
    }
    ncpdl::launch(k_gdp_o_norm_gated, dim3(T * n_heads), dim3(head_v_dim), 0, stream,
        x, z, w, out, n_heads, head_v_dim, eps,
        fuse_q8 ? out_act_q8 : nullptr, K_tot,
        fuse_q8 ? nc_act_img_col_bytes(K_tot) : 0, fuse_q8 ? nc_act_img_dsz(K_tot) : 0, pack);
}

