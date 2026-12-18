// dflash2: the opt-in STRATA_DF2_KV_FUSE=1 all-layer K-norm + RoPE + KV ring write - kv_ring_all_kernel (own CUDA-only guard).

#pragma once

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
// Opt-in STRATA_DF2_KV_FUSE=1: all-layer K-norm + RoPE + KV ring write in 1 launch (grid: rows x heads x n_layers).
// 0-ULP bitwise identical to per-layer kv_ring_bf16_kernel / kv_ring_kernel; stamps tag[slot] once at l==0, h==0, d==0.
template <bool RING_BF16>
__global__ void __launch_bounds__(128)
kv_ring_all_kernel(const Df2KvLayerDesc* __restrict__ layers, const int32_t* pos_, const float* table_,
                   int slots, int heads, float eps, int64_t* tag_, const int32_t* epoch_ptr_) {
#if STRATA_DF2_TC_SM80
    const int32_t* DF2_PDL_RESTRICT pos = pos_;
    const float* DF2_PDL_RESTRICT table = table_;
    int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT epoch_ptr = epoch_ptr_;
    const int r = blockIdx.x, h = blockIdx.y, l = blockIdx.z, d = threadIdx.x;
    const Df2KvLayerDesc desc = layers[l];
    __shared__ float red[4];
    __shared__ float y[HD];
    const float gval = desc.k_norm[d];
    pdl_wait();
    const float x = desc.kc_scratch[((size_t) r * heads + h) * HD + d];
    float ss = x * x;
    ss = df2_wave_sum(ss);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gval;
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const float c = table[(r * 2 + 0) * 64 + i], sn = table[(r * 2 + 1) * 64 + i];
    const int slot = (int) (pos[r] % slots);
    const size_t at = ((size_t) h * slots + slot) * HD + d;
    const float kval = d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
    const float vval = desc.vc_scratch[((size_t) r * heads + h) * HD + d];
    if constexpr (RING_BF16) {
        const __nv_bfloat16 kb = __float2bfloat16_rn(kval);
        const __nv_bfloat16 vb = __float2bfloat16_rn(vval);
        uint16_t ku, vu;
        memcpy(&ku, &kb, 2);
        memcpy(&vu, &vb, 2);
        pdl_trigger();
        static_cast<uint16_t*>(desc.kring)[at] = ku;
        static_cast<uint16_t*>(desc.vring)[at] = vu;
    } else {
        pdl_trigger();
        static_cast<float*>(desc.kring)[at] = kval;
        static_cast<float*>(desc.vring)[at] = vval;
    }
    if (tag != nullptr && l == 0 && h == 0 && d == 0) tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) pos[r];
#else
    (void) layers; (void) pos_; (void) table_; (void) slots; (void) heads; (void) eps; (void) tag_; (void) epoch_ptr_;
#endif
}
#endif

