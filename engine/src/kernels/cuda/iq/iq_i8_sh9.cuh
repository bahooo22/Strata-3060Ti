// iq: OWN-I8 launcher and the EXPDEC/SH9 public entry points

#pragma once


bool native_expert_i8_put_record(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return true;
    if (bytes > kI8PutRecordMax || bytes % 4 != 0 || dst == nullptr) return false;
    I8RecArg a{};
    std::memcpy(a.w, src, bytes);
    i8_put_record_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(a, (uint32_t*) dst, (int) (bytes / 4));
    return cudaGetLastError() == cudaSuccess;
}

void native_expert_i8(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                      const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries, const void* x_q8_1,
                      void* scratch, float* out, void* stream) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (!native_expert_i8_supported(L)) {
        std::fprintf(stderr, "native_expert_i8: gate/up type %d, down type %d at %lld x %lld is not covered\n", L.gu_type, L.d_type,
                     (long long) L.n_embd, (long long) L.n_ff);
        std::exit(1);
    }
    if ((size_t) cap_entries * (size_t) (std::max(L.n_embd, L.n_ff) / 32 * 36) >= ((size_t) 1 << 32)) {   // 32-bit byte offsets of the activation rows
        std::fprintf(stderr, "native_expert_i8: %lld entries at %lld x %lld exceed 4 GiB of activation rows\n", (long long) cap_entries,
                     (long long) L.n_embd, (long long) L.n_ff);
        std::exit(1);
    }
    cudaStream_t s = (cudaStream_t) stream;
    // scratch: the H blocks (q8_1, one per 32 features and entry), then the tile table (cap_groups + 1 ints)
    block_q8_1* hq = (block_q8_1*) scratch;
    const size_t hqb = ((size_t) cap_entries * (size_t) (L.n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255;
    int32_t* tile_off = (int32_t*) ((uint8_t*) scratch + hqb);
    int tm = i8_env_int("STRATA_I8_TM", 0);   // research: the tile code (2, 3 or 4 rows of 16 entries per thread -> 32, 48 or 64 entries; 8 = variant B, 128 entries)
    const int64_t avg = cap_entries / cap_groups;
    const bool b_ok = L.n_embd % 128 == 0 && L.n_ff % 64 == 0;
    const bool tm_set = tm > 0;
    if (tm <= 0) tm = (avg >= 96 && b_ok) ? 8 : (int) std::max<int64_t>(2, std::min<int64_t>(4, (avg + 8) / 16));
    const I8Volta vo = i8_volta();
    // tile 5: the Volta tensor-core form (i8h_volta.cuh; bit-identical output), on a compute capability 7.0 card for the formats it covers
#if defined(__HIPCC__)
    const bool h_ok = false;   // (i8h_volta.cuh is CUDA only: i8_volta() is off on HIP)
#else
    const bool h_ok = vo.on && i8h_type(L.gu_type) && i8h_type(L.d_type) && L.n_ff % 32 == 0 && L.n_embd % 64 == 0;
#endif
    if (tm == 5 && !h_ok) tm = 4;
    const bool rdna23_t8 = strata::core::rdna23_active() && b_ok &&
                           i8_smem_bytes(L.gu_type, L.d_type, 8) <= i8_smem_limit();
    if (tm != 5) tm = tm <= 2 ? 2 : tm == 3 ? 3 : tm >= 8 && b_ok && i8_tile8_allowed(L.gu_type, L.d_type, rdna23_t8) ? 8 : 4;
    // Volta (i8_expert_rule.hpp, i8_tile_two_blocks): the big-grid formats read their grid from global memory, and the pick is lowered to the largest tile that keeps two blocks
    // per multiprocessor (a tile set by STRATA_I8_TM is kept; STRATA_I8_SM70=0 turns both off)
    bool gg = vo.on && i8_gg_type(L.gu_type);
    if (vo.on && !tm_set) tm = strata::kernels::i8_tile_two_blocks(tm, i8_smem_bytes(L.gu_type, L.d_type, 2, gg), i8_smem_bytes(L.gu_type, L.d_type, 3, gg),
                                                                  i8_smem_bytes(L.gu_type, L.d_type, 4, gg), vo.smem_sm, vo.reserved);
    if (vo.on && !tm_set) tm = strata::kernels::i8_tile_volta(tm, avg, h_ok);   // the tensor-core form from kI8hMinAvg entries an expert (i8_expert_rule.hpp)
    const size_t smem_limit = i8_smem_limit();   // a tile that does not fit the device's shared memory per block falls to the next smaller one
    const auto fitting_tile = [&](bool global_grid) {
        int t = tm;
        while (t > 2 && i8_smem_bytes(L.gu_type, L.d_type, t, global_grid) > smem_limit)
            t = t == 8 || t == 5 ? 4 : t - 1;
        return t;
    };
    const int stock_tile = fitting_tile(gg);
    if (vo.pascal_grid && i8_gg_type(L.gu_type)) {
        // Keep the shared table unless global lookup lets Pascal launch a larger tile.
        const int global_tile = fitting_tile(true);
        if (global_tile > stock_tile) {
            tm = global_tile;
            gg = true;
        } else {
            tm = stock_tile;
        }
    } else {
        tm = stock_tile;
    }
    const int bm = tm == 8 ? 128 : tm == 5 ? 64 : 16 * tm;
    i8_tiles_kernel<<<1, 256, 0, s>>>(grp_start, n_groups, bm, tile_off);
    I8Args a{grp_ptr, grp_start, n_groups, tile_off, ent_tok, ent_dst, (const block_q8_1*) x_q8_1, hq, out, L,
             cap_entries / bm + cap_groups, i8_env_int("STRATA_I8_BISECT", 0), i8_n8_takes(i8_switch_parse(std::getenv("STRATA_I8_N8")), tm), gg};   // 8-entry slices: tile 2 by default, 2-4 with STRATA_I8_N8=1, none with 0
    switch (L.gu_type) {
        case 16: i8_launch<16, true>(tm, a, s); break;
        case 17: i8_launch<17, true>(tm, a, s); break;
        case 18: i8_launch<18, true>(tm, a, s); break;
        case 21: i8_launch<21, true>(tm, a, s); break;
        case 23: i8_launch<23, true>(tm, a, s); break;
        case 19: i8_launch<19, true>(tm, a, s); break;
        case 29: i8_launch<29, true>(tm, a, s); break;
        case 42: i8_launch<42, true>(tm, a, s); break;
#ifdef STRATA_Q4_OPT
        case 10: i8_launch<10, true>(tm, a, s); break;
        case 11: i8_launch<11, true>(tm, a, s); break;
#endif
        case 12: i8_launch<12, true>(tm, a, s); break;
        case 13: i8_launch<13, true>(tm, a, s); break;
        case 14: i8_launch<14, true>(tm, a, s); break;
        case 8: i8_launch<8, true>(tm, a, s); break;
        default: i8_launch<22, true>(tm, a, s); break;
    }
    check("native_expert_i8/gu");
    if (L.d_type == 20) i8_launch<20, false>(tm, a, s);
    else if (L.d_type == 6) i8_launch<6, false>(tm, a, s);
    else if (L.d_type == 8) i8_launch<8, false>(tm, a, s);
    else if (L.d_type == 7) i8_launch<7, false>(tm, a, s);
#ifdef STRATA_Q4_OPT
    else if (L.d_type == 10) i8_launch<10, false>(tm, a, s);
    else if (L.d_type == 11) i8_launch<11, false>(tm, a, s);
#endif
    else if (L.d_type == 12) i8_launch<12, false>(tm, a, s);   // Q4_K down
    else if (L.d_type == 13) i8_launch<13, false>(tm, a, s);
    else if (L.d_type == 14) i8_launch<14, false>(tm, a, s);
    else if (L.d_type == 16) i8_launch<16, false>(tm, a, s);   // the i-quant downs (mixed-type builds such as IST-DASLab GSQ-RCO, Unsloth UD-IQ3_S)
    else if (L.d_type == 17) i8_launch<17, false>(tm, a, s);
    else if (L.d_type == 18) i8_launch<18, false>(tm, a, s);
    else if (L.d_type == 21) i8_launch<21, false>(tm, a, s);
    else if (L.d_type == 22) i8_launch<22, false>(tm, a, s);
    else if (L.d_type == 23) i8_launch<23, false>(tm, a, s);
    else i8_launch<42, false>(tm, a, s);
    check("native_expert_i8/down");
}

void native_expert_set_expdec(int on) { g_expdec = on < 0 ? -1 : (on ? 1 : 0); }
int native_expert_expdec() { return expdec_mode(); }
void native_expert_set_expdec_params(const NativeExpertExpdecParams& p) {
    if (p.gu_rows_per_lane > 0) g_expdec_r = p.gu_rows_per_lane;
    if (p.down_rows_per_lane > 0) g_expdec_dr = p.down_rows_per_lane;
    if (p.gu_min_blocks_per_sm > 0) g_expdec_minb = p.gu_min_blocks_per_sm;
    if (p.down_iq4_nl >= 0) g_expdec_d20 = p.down_iq4_nl;
    if (p.down >= 0) g_expdec_down = p.down;
    if (p.gu_rows_per_block >= 0) g_expdec_rb = p.gu_rows_per_block;
    if (p.down_rows_per_block >= 0) g_expdec_drb = p.down_rows_per_block;
    if (p.min_blocks > 0) g_expdec_minblk = p.min_blocks;
}
NativeExpertExpdecParams native_expert_expdec_params() {
    NativeExpertExpdecParams p;
    p.gu_rows_per_lane = expdec_r();
    p.down_rows_per_lane = expdec_dr();
    p.gu_min_blocks_per_sm = g_expdec_minb >= 4 ? 4 : 2;
    p.down_iq4_nl = g_expdec_d20 ? 1 : 0;
    p.down = expdec_down_on() ? 1 : 0;
    p.gu_rows_per_block = g_expdec_rb;
    p.down_rows_per_block = g_expdec_drb;
    p.min_blocks = g_expdec_minblk;
    return p;
}
bool native_expert_expdec_takes(const NativeExpertLayout& L, bool& gu, bool& down) {
    gu = expdec_gu_ok(L);
    down = expdec_down_ok(L);
    return gu || down;
}

#if defined(STRATA_Q4_OPT) && STRATA_EXP_LAYOUTS && !defined(__HIPCC__)
static bool sh9_dev_cc_ok() {
    static std::atomic<int> per_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = per_dev[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int maj = 0, mnr = 0;
        cudaFuncAttributes fa{};
        const bool ok =
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            strata::cc_of(maj, mnr) >= 75 &&
            cudaFuncGetAttributes(&fa, native_gu_fused_iq_sh9_kernel<21, true>) == cudaSuccess &&
            fa.ptxVersion >= 75 && fa.binaryVersion >= 75;
        if (!ok) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = ok ? 1 : -1;
        per_dev[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

static bool iq3_sh9_env() {
    const char* v = std::getenv("STRATA_IQ3_SH9");
#ifdef STRATA_RTX30_CUDA
    if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
    return strata::core::rtx30_q4_feature_exact("STRATA_RTX30_Q4_IQ3_SH9", true);
#else  // not STRATA_RTX30_CUDA: the base text
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
#endif  // STRATA_RTX30_CUDA
}

static bool iq3_sh9_nt512_ok(bool iq_en) {
    if (gu_nt512()) return true;
    if (!iq_en) return false;
    const char* nt_env = std::getenv("STRATA_GU_NT512");
    return nt_env == nullptr || nt_env[0] == '\0';
}

static int native_expert_sh9_env_tri() {
    const char* v = std::getenv("STRATA_MOE_SH9");
    if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0 ? 1 : 0;
    return -1;
}

static bool native_expert_sh9_base_enabled(int env_tri) {
    if (env_tri >= 0) return env_tri != 0;
    static std::atomic<int> per_dev[64];   // 0 unknown, 1 off, 2 on
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = per_dev[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        strata::sm120_default(maj, mnr) && !strata::qwen_defaults_026() && strata::nv8211_device(dev);   // a #8211 part: opt-in, strata/core/nv8211.hpp
        (void) cudaGetLastError();
        cur = ok ? 2 : 1;
        per_dev[dev].store(cur, std::memory_order_release);
    }
    return cur == 2;
}
static bool kqp_sh9_active() {
    return strata::core::kqp_cuda_active() && native_expert_sh9_env_tri() != 0 && kqp_sm120_dev() && gu_nt512();
}
#endif

bool native_expert_sh9_enabled() {
#if defined(STRATA_Q4_OPT) && STRATA_EXP_LAYOUTS && !defined(__HIPCC__)
    if (!sh9_dev_cc_ok()) return false;   // kernel bodies are guarded for __CUDA_ARCH__ >= 750 (Pascal/Volta safe)
    const int env_tri = native_expert_sh9_env_tri();
    if (env_tri >= 0) return env_tri != 0;
    return native_expert_sh9_base_enabled(env_tri) || iq3_sh9_env() || kqp_sh9_active() || moe_sh9_nvfp4_enabled();
#else
    return false;
#endif
}

bool native_expert_sh9_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
#if defined(STRATA_Q4_OPT) && STRATA_EXP_LAYOUTS && !defined(__HIPCC__)
    if (!sh9_dev_cc_ok()) return false;   // kernel bodies are guarded for __CUDA_ARCH__ >= 750 (Pascal/Volta safe)
    const bool kqp_en = kqp_sh9_active();
    const bool iq_en = iq3_sh9_env();
    const bool nvfp4_en = moe_sh9_nvfp4_enabled();
    const bool nvfp4_pair = nvfp4_en && gu_type == 40 && d_type == 40;
    const bool gu_base = kqp_en ? moe_sh9_kqp_type_ok(gu_type) : moe_sh9_type_ok(gu_type);
    const bool dn_base = kqp_en ? moe_sh9_kqp_type_ok(d_type) : moe_sh9_type_ok(d_type);
    const bool gu_iq = (iq_en || kqp_en) && moe_sh9_iq_type_ok(gu_type);
    const bool dn_iq = (iq_en || kqp_en) && moe_sh9_iq_type_ok(d_type);
    const bool base_ok = native_expert_sh9_base_enabled(native_expert_sh9_env_tri());
    const bool base_types_ok = kqp_en
        ? ((gu_base || gu_iq) && (dn_base || dn_iq))
        : (iq_en
            ? ((gu_base || gu_iq) && (dn_base || dn_iq) && (base_ok || gu_iq || dn_iq))
            : (gu_base && dn_base && (!nvfp4_en || base_ok)));
    const bool types_ok = nvfp4_pair || base_types_ok;
    return n_embd == 2048 && n_ff == 512 && types_ok &&
           !g_grouped_v1 && exp_mode() == 8 && iq3_sh9_nt512_ok(iq_en || kqp_en || nvfp4_pair) && g_exp_phase == 0;
#else
    (void) gu_type; (void) d_type; (void) n_embd; (void) n_ff;
    return false;
#endif
}

bool native_expert_grouped_sh9(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                               const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                               int64_t cap_groups, int64_t cap_entries, const void* x_q8_1, void* scratch, float* out,
                               const void* sh_gate, const void* sh_up, const void* sh_down, void* sh_hq, float* sh_out,
                               int sh_ntok, void* stream) {
#if defined(STRATA_Q4_OPT) && STRATA_EXP_LAYOUTS && !defined(__HIPCC__)
    const int max_sh_ntok = kqp_sh9_active() ? 16 : 8;
    const bool tail_ok = (L.tail_off == 0) || (L.gu_type == 40 && L.d_type == 40);
    if (!native_expert_sh9_supported(L.gu_type, L.d_type, L.n_embd, L.n_ff) || L.had_block != 0 || !tail_ok ||
        nib_layout(L) || cap_groups <= 0 || cap_entries <= 0 || sh_ntok < 1 || sh_ntok > max_sh_ntok ||
        !sh_gate || !sh_up || !sh_down || !sh_hq || !sh_out)
        return false;
    cudaStream_t s = (cudaStream_t) stream;
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float);
    const size_t fa = (f + 255) & ~(size_t) 255;
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const auto* X = (const block_q8_1*) x_q8_1;
    const uint8_t* sh_g = (const uint8_t*) sh_gate;
    const uint8_t* sh_u = (const uint8_t*) sh_up;
    const uint8_t* sh_d = (const uint8_t*) sh_down;
    block_q8_1* sh_hq_p = (block_q8_1*) sh_hq;
    const bool nvfp4_fast = (L.gu_type == 40 || L.d_type == 40) && iq_nvfp4_fast_unpack_on();

    const dim3 gl_gu((unsigned) (L.n_ff / 32), (unsigned) (cap_groups + 1));
    const size_t sh_gu = (size_t) LDS_NT * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    static const bool fast_env = [] { const char* v = std::getenv("STRATA_EXPERT_FAST"); return v != nullptr && std::atoi(v) != 0; }();
    const bool fast_gu = fast_env && L.gu_type == 23, fast_dn = fast_gu && L.d_type == 23;   // (n_embd 2048, n_ff 512: checked above)
    if (fast_gu) {
        strata::core::sm120_fill::hit(strata::core::sm120_fill::kExpertFast);
        launch_pdl(native_gu_fast23_kernel, gl_gu, dim3(512), 0, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq_p, sh_ntok);
    } else
#endif
    switch (L.gu_type) {
        case 8:  launch_pdl(native_gu_fused_sh9_kernel<8>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq_p, sh_ntok); break;
        case 10: launch_pdl(native_gu_fused_sh9_kernel<10>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq_p, sh_ntok); break;
        case 11: launch_pdl(native_gu_fused_sh9_kernel<11>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq_p, sh_ntok); break;
        case 12: launch_pdl(native_gu_fused_sh9_kernel<12>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq_p, sh_ntok); break;
        case 13: launch_pdl(native_gu_fused_sh9_kernel<13>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq_p, sh_ntok); break;
#ifdef STRATA_Q6K_EXPERTS
        case 14: launch_pdl(native_gu_fused_sh9_kernel<14>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq_p, sh_ntok); break;
#endif
        case 40:
            if (nvfp4_fast)
                launch_pdl(native_gu_fused_sh9_kernel<40, true>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq_p, sh_ntok);
            else
                launch_pdl(native_gu_fused_sh9_kernel<40, false>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq_p, sh_ntok);
            break;
        case 42: launch_pdl(native_gu_fused_sh9_kernel<42>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq_p, sh_ntok); break;
        case 18: launch_pdl(native_gu_fused_iq_sh9_kernel<18, true>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq_p, sh_ntok); break;
        case 21: launch_pdl(native_gu_fused_iq_sh9_kernel<21, true>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq_p, sh_ntok); break;
        case 22: launch_pdl(native_gu_fused_iq_sh9_kernel<22, true>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq_p, sh_ntok); break;
        case 23: launch_pdl(native_gu_fused_iq_sh9_kernel<23, true>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq_p, sh_ntok); break;
        default: return false;
    }
    const dim3 gl_dn((unsigned) ((L.n_embd + LDS_RB - 1) / LDS_RB), (unsigned) (cap_groups + 1));
    const size_t sh_dn = (size_t) LDS_NT * (size_t) (L.n_ff / 32) * sizeof(block_q8_1);
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (fast_dn)
        launch_pdl(native_down_fast23_kernel, gl_dn, dim3(512), 0, s, grp_ptr, grp_start, n_groups, ent_dst, (const block_q8_1*) hq, L, out, sh_d,
                   (const block_q8_1*) sh_hq_p, sh_out, sh_ntok);
    else
#endif
    switch (L.d_type) {
        case 8:  launch_pdl(native_down_lds_sh9_kernel<8>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq_p, sh_out, sh_ntok); break;
        case 10: launch_pdl(native_down_lds_sh9_kernel<10>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq_p, sh_out, sh_ntok); break;
        case 11: launch_pdl(native_down_lds_sh9_kernel<11>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq_p, sh_out, sh_ntok); break;
        case 12: launch_pdl(native_down_lds_sh9_kernel<12>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq_p, sh_out, sh_ntok); break;
        case 13: launch_pdl(native_down_lds_sh9_kernel<13>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq_p, sh_out, sh_ntok); break;
#ifdef STRATA_Q6K_EXPERTS
        case 14: launch_pdl(native_down_lds_sh9_kernel<14>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq_p, sh_out, sh_ntok); break;
#endif
        case 40:
            if (nvfp4_fast)
                launch_pdl(native_down_lds_sh9_kernel<40, true>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq_p, sh_out, sh_ntok);
            else
                launch_pdl(native_down_lds_sh9_kernel<40, false>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq_p, sh_out, sh_ntok);
            break;
        case 42: launch_pdl(native_down_lds_sh9_kernel<42>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq_p, sh_out, sh_ntok); break;
        case 18: launch_pdl(native_down_lds_iq_sh9_kernel<18, true>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq_p, sh_out, sh_ntok); break;
        case 21: launch_pdl(native_down_lds_iq_sh9_kernel<21, true>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq_p, sh_out, sh_ntok); break;
        case 22: launch_pdl(native_down_lds_iq_sh9_kernel<22, true>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq_p, sh_out, sh_ntok); break;
        case 23: launch_pdl(native_down_lds_iq_sh9_kernel<23, true>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq_p, sh_out, sh_ntok); break;
        default: return false;
    }
    strata::dispatch::kernel(strata::dispatch::kExpert, 2, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
    check("native_expert_grouped_sh9");
    return true;
#else
    (void) L; (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_dst; (void) ent_tok;
    (void) cap_groups; (void) cap_entries; (void) x_q8_1; (void) scratch; (void) out;
    (void) sh_gate; (void) sh_up; (void) sh_down; (void) sh_hq; (void) sh_out; (void) sh_ntok; (void) stream;
    return false;
#endif
}

#if defined(STRATA_Q4_OPT) && STRATA_EXP_LAYOUTS && !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
#include "moe_tc_kq_w64.cuh"
#endif

