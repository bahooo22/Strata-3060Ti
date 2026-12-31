// dflash2: the core public API - df2_tap_gr, df2_conv, the rope/norm-rope/copy launchers, df2_attention (both overloads), df2_attention_bf16, the kv/rope/iota launchers and the bench variant setters.

#pragma once


void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride, float* out, int64_t out_stride,
                int rows, int64_t n_embd, int hc, void* stream) {
    tap_gr_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(R, R_stride, bo, bo_stride, inject, inj_stride, out,
                                                                                                  out_stride, n_embd, hc);
    check("tap_gr");
}

void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H, int group,
              void* stream) {
    const int n = rows * H;
    conv_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, dyn, dyn_stride, base, resid, out, rows, H, group);
    check("conv");
}

void df2_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream) {
    rope_table_kernel<<<rows, 64, 0, (cudaStream_t) stream>>>(pos, rows, theta, table);
    check("rope_table");
}

void df2_norm_rope(const float* in, int in_stride, const float* gamma, const int32_t* pos, const float* rope_table, float* out, int slot_mod,
                   int rows, int heads, float eps, void* stream) {
    norm_rope_kernel<<<dim3(rows, heads), HD, 0, (cudaStream_t) stream>>>(in, in_stride, gamma, pos, rope_table, out, slot_mod, heads, eps);
    check("norm_rope");
}

void df2_copy_rows(const float* in, float* out, const int32_t* pos, int slot_mod, int rows, int cols, void* stream) {
    const int n = rows * cols;
    copy_rows_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(in, out, pos, slot_mod, rows, cols);
    check("copy_rows");
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch, bool causal) {
    df2_attention(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kDf2Kv * kDf2Gqa, kDf2Kv, part, xq, xd, stream, tag, epoch, causal);
}

bool df2_bf16_ring_supported() {
    if (const char* e = std::getenv("STRATA_DF2_BF16_RING"); e && e[0] == '0') return false;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    return df2_attn_tc_env_ok() && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev);
#elif defined(__HIP_PLATFORM_AMD__)
    // FP32 KV ring (~2 MiB across 5 layers) fits 100% in gfx1201's 64 MiB L3 cache and avoids BF16 unpack ALU.
    const char* e = std::getenv("STRATA_DF2_BF16_RING");
    return (e && e[0] == '1') && df2_attn_wmma_g12_enabled();
#else
    return false;
#endif
}

int df2_attn_part_chunks(int kv_heads) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (df2_attn_split_opt_on() && df2_bf16_ring_supported() && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev)) {
        return kv_heads <= 4 ? 65 : 33;
    }
#else
    (void) kv_heads;
#endif
    return kDf2MaxChunks;
}

bool df2_kv_fuse_supported() {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    return df2_kv_fuse_opt_on() && g_gemm_variant == 0 && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev);
#else
    return false;
#endif
}

void df2_record_kv_all(const Df2KvLayerDesc* layers, int n_layers, int heads, const void* xq, const float* xd,
                       const int32_t* pos, const float* table, int slots, int n_in, int ncols, float eps,
                       bool q4, bool ring_bf16, void* stream, int64_t* tag, const int32_t* epoch) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (!df2_current_dev(dev) || !df2_dev_is_sm80_plus(dev))
        throw std::runtime_error("df2_record_kv_all: requires CUDA sm_80+ binary");
    if (n_layers < 1 || heads < 1 || n_in % 512 != 0 || ncols < 1 || ncols > 32)
        throw std::invalid_argument("df2_record_kv_all: unsupported shape");
    const int n_out = heads * HD;
    const int tiles_per_layer = (n_out / 16) * 2;
    const dim3 gemm_grid((unsigned) (n_layers * tiles_per_layer), (unsigned) ((ncols + 7) / 8));
    const dim3 ring_grid((unsigned) ncols, (unsigned) heads, (unsigned) n_layers);
    cudaStream_t st = (cudaStream_t) stream;
    const int8_t* xqp = static_cast<const int8_t*>(xq);
    if (q4) {
        launch_pdl(gemm_kv_all_kernel<true>, gemm_grid, dim3(128), 0, st, layers, n_layers, heads, xqp, xd, n_in, ncols);
        check("gemm4_kv_all");
    } else {
        launch_pdl(gemm_kv_all_kernel<false>, gemm_grid, dim3(128), 0, st, layers, n_layers, heads, xqp, xd, n_in, ncols);
        check("gemm8_kv_all");
    }
    if (ring_bf16) {
        launch_pdl(kv_ring_all_kernel<true>, ring_grid, dim3(HD), 0, st, layers, pos, table, slots, heads, eps, tag, epoch);
        check("kv_ring_all_bf16");
    } else {
        launch_pdl(kv_ring_all_kernel<false>, ring_grid, dim3(HD), 0, st, layers, pos, table, slots, heads, eps, tag, epoch);
        check("kv_ring_all");
    }
#else
    (void) layers; (void) n_layers; (void) heads; (void) xq; (void) xd; (void) pos; (void) table;
    (void) slots; (void) n_in; (void) ncols; (void) eps; (void) q4; (void) ring_bf16; (void) stream; (void) tag; (void) epoch;
    throw std::runtime_error("df2_record_kv_all: unsupported on HIP");
#endif
}

void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch, bool causal) {
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads)
        throw std::invalid_argument("df2_attention: each KV head must serve whole groups of four query heads");
    const int groups_per_kv = groups / kv_heads;
    const dim3 grid(groups, kDf2MaxChunks);
    cudaStream_t st = (cudaStream_t) stream;
#if defined(__HIP_PLATFORM_AMD__)
    if (g_attn_variant == 0 && df2_attn_wmma_g12_enabled()) {
        attn_part_wmma_gfx12_kernel<false><<<grid, 128, 0, st>>>(q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
        check("attn_part_wmma_gfx12");
    } else if (g_attn_variant == 0 && df2_attn_wmma_enabled()) {
        attn_part_wmma_gfx11_kernel<<<grid, 128, 0, st>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
        check("attn_part_wmma_gfx11");
#if !defined(STRATA_HIP_GFX906) && defined(STRATA_Q4_LITE)
    } else if (g_attn_variant == 0 && df2_attn_f16_enabled()) {
        static bool logged_df2_af16 = false;
        if (!logged_df2_af16) {
            logged_df2_af16 = true;
            std::fprintf(stderr, "strata: dflash2: packed-FP16 Wave32 attention active (STRATA_DF2_ATTN_F16=0 turns it off)\n");
        }
        attn_part_f16_kernel<<<grid, 128, 0, st>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
        check("attn_part_f16");
        launch_pdl(attn_merge_kernel<true>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
        check("attn_merge");
        return;
#endif
    } else
#elif !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (df2_attn_tc_env_ok() && df2_current_dev(dev) && df2_dev_is_sm80_plus(dev)) {
        launch_pdl(attn_part_tc_kernel<false>, grid, dim3(128), 0, st, q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
        check("attn_part_tc");
        launch_pdl(attn_merge_kernel<true>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
        check("attn_merge");
        return;
    } else
#endif
    {
        attn_part_kernel<<<grid, 128, 0, st>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
        check("attn_part");
    }
    launch_pdl(attn_merge_kernel<false>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge");
}

void df2_attention_bf16(const float* q, const uint16_t* kring, const uint16_t* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                        int ring_slots, int window, int q_heads, int kv_heads, float* part, void* xq, float* xd, void* stream,
                        const int64_t* tag, const int32_t* epoch, bool causal, int max_chunks) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (!df2_current_dev(dev) || !df2_dev_is_sm80_plus(dev))
        throw std::runtime_error("df2_attention_bf16: requires CUDA sm_80+ binary");
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads)
        throw std::invalid_argument("df2_attention_bf16: each KV head must serve whole groups of four query heads");
    const int groups_per_kv = groups / kv_heads;
    cudaStream_t st = (cudaStream_t) stream;
    if (df2_attn_split_opt_on() && g_attn_variant == 0 && window <= 2048) {
        if (max_chunks >= 65 && kv_heads <= 4) {
            launch_pdl(attn_part_tc_single32_kernel, dim3(groups, 65), dim3(128), 0, st, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
            check("attn_part_tc_single32");
            launch_pdl(attn_merge_fast_kernel<32, 32, 32, 65>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
            check("attn_merge_fast65");
            return;
        }
        if (max_chunks >= 33) {
            launch_pdl(attn_part_tc_split_kernel<32, 32, 64>, dim3(groups, 33), dim3(128), 0, st, q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
            check("attn_part_tc_split33");
            launch_pdl(attn_merge_fast_kernel<32, 32, 64, 33>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
            check("attn_merge_fast33");
            return;
        }
    }
    const dim3 grid(groups, kDf2MaxChunks);
    launch_pdl(attn_part_tc_kernel<true>, grid, dim3(128), 0, st, q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, g_attn_variant, tag, epoch, causal);
    check("attn_part_tc_bf16");
    launch_pdl(attn_merge_kernel<true>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge_bf16");
#elif defined(__HIP_PLATFORM_AMD__)
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads)
        throw std::invalid_argument("df2_attention_bf16: each KV head must serve whole groups of four query heads");
    const int groups_per_kv = groups / kv_heads;
    const dim3 grid(groups, kDf2MaxChunks);
    cudaStream_t st = (cudaStream_t) stream;
    attn_part_wmma_gfx12_kernel<true><<<grid, 128, 0, st>>>(q, static_cast<const void*>(kring), static_cast<const void*>(vring), kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv, part, tag, epoch, causal);
    check("attn_part_wmma_gfx12_bf16");
    launch_pdl(attn_merge_kernel<false>, dim3(groups * 32), dim3(HD), 0, st, part, anchor_pos, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge_bf16");
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) ring_slots; (void) window; (void) q_heads; (void) kv_heads; (void) part;
    (void) xq; (void) xd; (void) stream; (void) tag; (void) epoch; (void) causal; (void) max_chunks;
    throw std::runtime_error("df2_attention_bf16: unsupported on HIP");
#endif
}

void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream, int block_len) {
    if (H > 3 * 1024) throw std::invalid_argument("df2_conv_rms_quant: H too large");
    launch_pdl(conv_rms_quant_kernel, dim3(rows), dim3(1024), 0, (cudaStream_t) stream, x, dyn, dyn_stride, base, h, gamma, xn, H, group, eps, static_cast<int8_t*>(xq), xd, block_len);
    check("conv_rms_quant");
}

void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream) {
    launch_pdl(norm_rope_qk_kernel, dim3(rows, q_heads + k_heads), dim3(HD), 0, (cudaStream_t) stream, q, k, gq, gk, table, qo, ko, q_heads, k_heads, eps);
    check("norm_rope_qk");
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots, int rows,
                 int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    launch_pdl(kv_ring_kernel, dim3(rows, heads), dim3(HD), 0, (cudaStream_t) stream, kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch);
    check("kv_ring");
}

void df2_kv_ring_bf16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, uint16_t* kring, uint16_t* vring, int slots, int rows,
                      int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
#if (!defined(STRATA_USE_HIP) && !defined(__HIPCC__)) || defined(__HIP_PLATFORM_AMD__)
    launch_pdl(kv_ring_bf16_kernel, dim3(rows, heads), dim3(HD), 0, (cudaStream_t) stream, kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch);
    check("kv_ring_bf16");
#else
    (void) kin; (void) vin; (void) gk; (void) pos; (void) table; (void) kring; (void) vring;
    (void) slots; (void) rows; (void) heads; (void) eps; (void) stream; (void) tag; (void) epoch;
    throw std::runtime_error("df2_kv_ring_bf16: unsupported on HIP");
#endif
}

void df2_rope_inv(float theta, double* inv, void* stream) {
    rope_inv_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(theta, inv);
    check("rope_inv");
}

void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* stream) {
    launch_pdl(rope_table_inv_kernel, dim3(rows), dim3(64), 0, (cudaStream_t) stream, pos, rows, inv, table);
    check("rope_table_inv");
}

void df2_iota_pos(int32_t* pos, int32_t pos0, int rows, void* stream) {
    if (rows <= 0) return;
    iota_pos_kernel<<<(rows + 255) / 256, 256, 0, (cudaStream_t) stream>>>(pos, pos0, rows);
    check("iota_pos");
}

void df2_gemm_variant(int v) { g_gemm_variant = v; }
void df2_attention_variant(int v) { g_attn_variant = v; }

