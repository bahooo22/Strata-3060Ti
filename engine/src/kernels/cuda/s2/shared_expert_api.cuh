// s2: part of the shared_expert monolith: the public API: coop init, the router-shared coop entry, shared_expert_multi, the verify path and the moe combine entry (monolith lines 1787-2198)
// shared_expert_api.cuh - part of the shared_expert monolith: the public API: coop init, the router-shared coop entry, shared_expert_multi, the verify path and the moe combine entry (monolith lines 1787-2198)

#pragma once

void shared_expert_coop_init_r97() {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (!strata::core::r9700_q4_active()) return;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) sh_r97_wmma::rsh_coop_ensure_scratch(dev);
#endif
}

bool router_shared_coop_r97(const RouterSharedCoopArgsR97& a, int n_tok, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (!strata::core::r9700_q4_router_wmma() || !strata::core::r9700_q4_sh_wmma()) return false;
    static const bool on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_COOP_RSH", true);
    if (!on) return false;
    if (n_tok < strata::core::r9700_q4_dense_wmma_min_t() || n_tok > 32 || stream == nullptr) return false;
    if (!a.x || !a.x_q8_1 || !a.w_router || !a.w_sgi || !a.w_sh_gate || !a.w_sh_up || !a.w_sh_down ||
        !a.logits || !a.ids || !a.weights || !a.res_layer || !a.plan || !a.sh_g || !a.sh_gate || !a.sh_up || !a.sh_hq || !a.sh_out)
        return false;
#ifdef STRATA_Q4_LITE
    if (native_q8_0_is_inplace(a.w_sh_gate) || native_q8_0_is_inplace(a.w_sh_up) ||
        native_q8_0_is_inplace(a.w_sh_down)) return false;
#endif
    if ((reinterpret_cast<uintptr_t>(a.x) & 15u) != 0 || (reinterpret_cast<uintptr_t>(a.w_router) & 15u) != 0)
        return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (sh_r97_wmma::g_rsh_coop_scr[dev].router_part == nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cs, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
            sh_r97_wmma::rsh_coop_ensure_scratch(dev);
    }
    auto& scr = sh_r97_wmma::g_rsh_coop_scr[dev];
    if (scr.router_part == nullptr || scr.bar == nullptr) return false;
    static const int vsort_mode = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_MOE_VSORT", 2);
    if (n_tok <= 16)
        sh_r97_wmma::router_shared_coop_r97_kernel<1><<<64u, 256u, 0, cs>>>(a, scr.router_part, scr.bar, n_tok, vsort_mode);
    else
        sh_r97_wmma::router_shared_coop_r97_kernel<2><<<64u, 256u, 0, cs>>>(a, scr.router_part, scr.bar, n_tok, vsort_mode);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) a; (void) n_tok; (void) stream;
    return false;
#endif
}

int shared_expert_w64_tc_min_tok() {
#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
    const int m = sh_w64_tc::mode();
    if (m <= 0) return 0;
    return (m >= 2) ? 9 : 24;
#else
    return 0;
#endif
}

void shared_expert_multi(int n_tok, const float* x, const uint16_t* x_bf16, const NativeSharedWeights& nw,
                         const uint16_t* gate_inp_bf16, float* gate, float* up, float* g, float* out, int64_t n_embd,
#ifdef STRATA_WITH_LOOP
                         int64_t n_ff, void* stream, const void* x_q8_1_ready, int lfuse, int loop_pass,
                         int64_t loop_layer) {
#else
                         int64_t n_ff, void* stream, const void* x_q8_1_ready, int lfuse) {
#endif
    const bool gate_deferred = (lfuse & 1) != 0, pair = (lfuse & 2) != 0;
#ifdef STRATA_WITH_LOOP
    const bool has_sh_lora = loop_pass >= 0 && loop_layer >= 0 && loop_adapter().has_sh_lora(loop_pass, loop_layer);
#endif
    if (n_tok < 1 || n_tok > kVerifyMaxT || !nw.q8_1 || !nw.gate_data || !nw.up_data || !nw.down_data || !stream)
        throw std::invalid_argument("shared_expert_multi: needs 1..8 tokens (16 in a wide build), native weights, scratch and a stream");
    cudaStream_t cs = (cudaStream_t) stream;
    // the activation's q8_1: the caller's (STRATA_VERIFY_QDEDUP, x_q8_1_ready) or the descriptor's, else quantized here
    const void* x_q8_1 = x_q8_1_ready ? x_q8_1_ready : nw.x_q8_1;
    if (!x_q8_1) {
        native_quantize_q8_1(x, nw.q8_1, (int) n_embd, n_tok, stream);
        x_q8_1 = nw.q8_1;
    }
    static const bool batch = [] { const char* v = std::getenv("STRATA_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
    bool w64_tc_gate_done = false;
    const bool want_w64_gate = !gate_deferred && native_bf16 && batch && n_tok > 1;
    bool w64_tc_ran = false;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && (STRATA_VERIFY_MAX_T > 16)
    if (n_tok > 16 && n_tok <= 32 && nw.gate_type == 8 && nw.up_type == 8
#ifdef STRATA_WITH_LOOP
        && !has_sh_lora
#endif
        && native_t32_dense_exact_q8_multi(x_q8_1, (int) n_embd, n_tok,
                                           nw.gate_data, gate, (int) n_ff,
                                           nw.up_data, up, (int) n_ff,
                                           nullptr, nullptr, 0, stream)) {
        const int n_sh = (int) (n_ff * n_tok);
        if (fused_swiglu_q81_enabled()) {
            native_swiglu_quantize_q8_1(gate, up, nw.q8_1, (int) n_ff, n_tok, stream);
        } else {
            native_swiglu_kernel<<<(unsigned) ((n_sh + THREADS - 1) / THREADS), THREADS, 0, cs>>>(gate, up, gate, n_sh);
            native_quantize_q8_1(gate, nw.q8_1, (int) n_ff, n_tok, stream);
        }
        native_mmvq(nw.down_type, nw.down_data, nw.q8_1, out, (int) n_ff, (int) n_embd, n_tok, stream);
        w64_tc_ran = true;
    }
#endif
    if (!w64_tc_ran) {
#ifdef STRATA_WITH_LOOP
        w64_tc_ran = !has_sh_lora &&
                     sh_w64_tc::launch(n_tok, x, nw, x_q8_1, gate_inp_bf16, gate, g, out, n_embd, n_ff,
                                       want_w64_gate, w64_tc_gate_done, cs);
#else
        w64_tc_ran = sh_w64_tc::launch(n_tok, x, nw, x_q8_1, gate_inp_bf16, gate, g, out, n_embd, n_ff,
                                       want_w64_gate, w64_tc_gate_done, cs);
#endif
    }
    if (w64_tc_ran && w64_tc_gate_done) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("shared_expert_multi: ") + cudaGetErrorString(e));
        return;
    }
    if (!w64_tc_ran) {
#endif
    bool gu_w32_done = false;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && (STRATA_VERIFY_MAX_T > 16)
    if (n_tok > 16 && n_tok <= 32 && nw.gate_type == 8 && nw.up_type == 8) {
        gu_w32_done = native_q8_0_tc_exact_w32_multi(
            x_q8_1, (int) n_embd, n_tok,
            nw.gate_data, gate, (int) n_ff,
            nw.up_data, up, (int) n_ff,
            nullptr, nullptr, 0, stream);
    }
#endif
    if (!gu_w32_done) {
    // S26 STRATA_LFUSE (gate_deferred): gate and up in one launch where the pair applies (bitwise the two calls).
    // When interleaved MMVQ covers gate/up (e.g. IQ4_XS / Q4_K / Q5_K / Q6_K) and q8_1_il scratch is provided,
    // use bit-exact native_mmvq_il instead of plain native_mmvq for much higher memory bandwidth.
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
#ifdef STRATA_WITH_LOOP
    const bool r97_sh_ran = !has_sh_lora && sh_r97_wmma::launch(n_tok, nw, x_q8_1, gate, up, out, n_embd, n_ff, cs);
#else
    const bool r97_sh_ran = sh_r97_wmma::launch(n_tok, nw, x_q8_1, gate, up, out, n_embd, n_ff, cs);
#endif
    if (!r97_sh_ran) {
#endif
    const bool use_gu_il = (nw.q8_1_il != nullptr) && (n_tok >= 2) &&
                           (native_mmvq_il_supported(nw.gate_type, n_tok, (int) n_ff) ||
                            native_mmvq_il_supported(nw.up_type, n_tok, (int) n_ff));
    if (use_gu_il) {
        native_q8_1_interleave(x_q8_1, nw.q8_1_il, (int) n_embd, n_tok, stream);
        native_mmvq_il(nw.gate_type, nw.gate_data, x_q8_1, nw.q8_1_il, gate, (int) n_embd, (int) n_ff, n_tok, stream);
        native_mmvq_il(nw.up_type, nw.up_data, x_q8_1, nw.q8_1_il, up, (int) n_embd, (int) n_ff, n_tok, stream);
    } else if (!(nw.gate_type == 8 && nw.up_type == 8 &&
                 (
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && (STRATA_VERIFY_MAX_T > 16)
                  (n_tok > 16 && n_tok <= 32 &&
                   native_t32_dense_exact_q8_multi(x_q8_1, (int) n_embd, n_tok,
                                                   nw.gate_data, gate, (int) n_ff,
                                                   nw.up_data, up, (int) n_ff,
                                                   nullptr, nullptr, 0, stream)) ||
#endif
                  native_q8_0_tc_exact_v2_multi(x_q8_1, (int) n_embd, n_tok,
                                                nw.gate_data, gate, (int) n_ff,
                                                nw.up_data, up, (int) n_ff,
                                                nullptr, nullptr, 0, stream))) &&
               !((pair
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
                  || ((strata::core::r9700_q4_mmvq_lds() || strata::core::kqp_amd_dec()) && n_tok <= 16)
                  || (strata::core::kqp_amd_wmma_dense() && n_tok >= 4 && n_tok <= 128)
#endif
                 ) && nw.gate_type == nw.up_type &&
                 native_mmvq_pair(nw.gate_type, nw.gate_data, nw.up_data, x_q8_1, gate, up, (int) n_embd, (int) n_ff,
                                  n_tok, stream))) {
        native_mmvq(nw.gate_type, nw.gate_data, x_q8_1, gate, (int) n_embd, (int) n_ff, n_tok, stream);
        native_mmvq(nw.up_type, nw.up_data, x_q8_1, up, (int) n_embd, (int) n_ff, n_tok, stream);
    }
    }
#ifdef STRATA_WITH_LOOP
    if (has_sh_lora) {
        loop_lora_add(x, (int) n_embd, gate, (int) n_ff, loop_pass, loop_layer, LoopTarget::kShGate, n_tok, stream);
        loop_lora_add(x, (int) n_embd, up, (int) n_ff, loop_pass, loop_layer, LoopTarget::kShUp, n_tok, stream);
    }
    const bool has_down_lora =
        has_sh_lora && loop_adapter().has_lora(loop_pass, loop_layer, LoopTarget::kShDown);
#endif
    const int n = (int) (n_ff * n_tok);
#ifdef STRATA_WITH_LOOP
    if (fused_swiglu_q81_enabled() && !has_down_lora) {
#else
    if (fused_swiglu_q81_enabled()) {
#endif
        native_swiglu_quantize_q8_1(gate, up, nw.q8_1, (int) n_ff, n_tok, stream);
    } else {
        native_swiglu_kernel<<<(unsigned) ((n + THREADS - 1) / THREADS), THREADS, 0, cs>>>(gate, up, gate, n);
        native_quantize_q8_1(gate, nw.q8_1, (int) n_ff, n_tok, stream);
    }
    if (nw.q8_1_il != nullptr && n_tok >= 2 && native_mmvq_il_supported(nw.down_type, n_tok, (int) n_embd)) {
        native_q8_1_interleave(nw.q8_1, nw.q8_1_il, (int) n_ff, n_tok, stream);
        native_mmvq_il(nw.down_type, nw.down_data, nw.q8_1, nw.q8_1_il, out, (int) n_ff, (int) n_embd, n_tok, stream);
    } else {
        native_mmvq(nw.down_type, nw.down_data, nw.q8_1, out, (int) n_ff, (int) n_embd, n_tok, stream);
    }
#ifdef STRATA_WITH_LOOP
    if (has_down_lora) {
        loop_lora_add(gate, (int) n_ff, out, (int) n_embd, loop_pass, loop_layer, LoopTarget::kShDown, n_tok, stream);
    }
#endif
#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
    }
#endif
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    }
#endif
    if (gate_deferred) {   // the caller computed g (raw) with the router and scales `out` in the combine
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("shared_expert_multi: ") + cudaGetErrorString(e));
        return;
    }
    if (native_bf16 && batch && n_tok > 1) {   // one gemv for all rows (outputs identical), fused sigmoid+scale
        bf16_gemv_fp32_mmvf_multi(x, n_embd, gate_inp_bf16, g, 1, n_embd, 1, n_tok, stream);
        launch_sigmoid_scale_rows(out, g, (int) n_embd, n_tok, cs);
    } else if (native_bf16 && n_tok == 1) {
        bf16_gemv_fp32_mmvf(x, gate_inp_bf16, g, n_embd, 1, stream);
        launch_sigmoid_scale_rows(out, g, (int) n_embd, 1, cs);
    } else {
        for (int t = 0; t < n_tok; ++t) {
            if (native_bf16) {
                bf16_gemv_fp32_mmvf(x + (size_t) t * n_embd, gate_inp_bf16, g + t, n_embd, 1, stream);
                native_scalar_sigmoid_kernel<<<1, 1, 0, cs>>>(g + t);
            } else {
                scalar_gate_kernel<<<1, 256, 0, cs>>>(x_bf16 + (size_t) t * n_embd, gate_inp_bf16, g + t, (int) n_embd);
            }
        }
        scale_rows_kernel<<<dim3((unsigned) ((n_embd + THREADS - 1) / THREADS), (unsigned) n_tok), THREADS, 0, cs>>>(
            out, g, (int) n_embd);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("shared_expert_multi: ") + cudaGetErrorString(e));
}

uint64_t shared_expert_scratch_bytes(int64_t n_ff) {
    // gate (n_ff f32) | up (n_ff f32) | q8_0 (n_ff/32*34) | q8k (n_ff/256*292) | g (1 f32), 16-byte aligned
    const uint64_t a = ((uint64_t) n_ff * 4 + 15) & ~15ull;
    const uint64_t q0 = ((uint64_t) (n_ff / 32) * 34 + 15) & ~15ull;
    const uint64_t qk = ((uint64_t) (n_ff / 256) * 292 + 15) & ~15ull;
    return a * 2 + q0 + qk + 32;
}

void shared_expert(const uint8_t* x_q8_0, const uint8_t* x_q8k, const uint16_t* x_bf16, const SForm& gate_form,
                   const uint8_t* gate_codes, const float* gate_scales, const float* gate_off,
                   const SForm& up_form, const uint8_t* up_codes, const float* up_scales, const float* up_off,
                   const SForm& down_form, const uint8_t* down_codes, const float* down_scales,
                   const float* down_off, const uint16_t* gate_inp_bf16, float* scratch, float* out,
                   int64_t n_embd, int64_t n_ff, int tpr, void* stream, const float* x_f32,
                   const NativeSharedWeights* native) {
    if (n_embd <= 0 || n_ff <= 0) return;
    const bool use_native = native_bf16;
    const bool native_gate = native && native->gate_data && native_mmvq_supported(native->gate_type);
    const bool native_up = native && native->up_data && native_mmvq_supported(native->up_type);
    const bool native_down = native && native->down_data && native_mmvq_supported(native->down_type);
    const bool native_projection = native_gate || native_up || native_down;
    if ((use_native || native_gate || native_up) && !x_f32)
        throw std::invalid_argument("shared_expert native input projection requires unrounded x_f32");
    if (native_projection) {
        if (!native->q8_1 || !stream || n_embd > INT_MAX || n_ff > INT_MAX)
            throw std::invalid_argument("shared_expert native projections require scratch, stream and int32 dimensions");
        // Validate every active shape before any kernel is enqueued.
        if (native_gate) native_mmvq_weight_bytes(native->gate_type, (int) n_embd, (int) n_ff);
        if (native_up) native_mmvq_weight_bytes(native->up_type, (int) n_embd, (int) n_ff);
        if (native_down) native_mmvq_weight_bytes(native->down_type, (int) n_ff, (int) n_embd);
    }
    if (scratch == nullptr) {
        std::fprintf(stderr, "shared_expert: scratch is null; the caller owns it "
                             "(see shared_expert_scratch_bytes)\n");
        std::exit(1);
    }
    // CARVED FROM THE CALLER'S SCRATCH.  This used to be four `cudaMalloc`s and four `cudaFree`s per call, which
    // is illegal during stream capture AND a token-path allocation - P2.T10 forbids both.
    uint8_t* p = (uint8_t*) scratch;
    const uint64_t a = ((uint64_t) n_ff * 4 + 15) & ~15ull;
    const uint64_t q0 = ((uint64_t) (n_ff / 32) * 34 + 15) & ~15ull;
    const uint64_t qk = ((uint64_t) (n_ff / 256) * 292 + 15) & ~15ull;
    float* gate = (float*) p;
    float* up = (float*) (p + a);
    uint8_t* h_q8_0 = (uint8_t*) (p + a * 2);
    uint8_t* h_q8k = (uint8_t*) (p + a * 2 + q0);
    float* g = (float*) (p + a * 2 + q0 + qk);

    // WHICH ACTIVATION THIS PROJECTION WANTS, READ FROM ITS OWN FORM.  See `SForm::act_kind`: the three
    // families cannot be told apart by the other fields, so the kind is carried rather than derived.
    auto gemv = [&](const SForm& f, const uint8_t* codes, const float* scales, const float* off,
                    const uint8_t* act80, const uint8_t* actq8k, float* y, int64_t nin, int64_t nout) {
        if (f.code_bits == 2) {
            s2_gemv_q8(act80, codes, scales, y, nin, nout, tpr, stream);
        } else if (f.act_kind == 1) {
            s_gemv_q8k_split(actq8k, codes, scales, off, y, nin, nout, f, stream);
        } else {
            s_gemv_q8_0_split(act80, codes, scales, off, y, nin, nout, f, stream);
        }
    };

    const unsigned g_ff = (unsigned) ((n_ff + THREADS - 1) / THREADS);
    const unsigned g_embd = (unsigned) ((n_embd + THREADS - 1) / THREADS);

#if defined(STRATA_EXPERIMENTAL_SM60)
        if (strata::kernels::fuse_decode()) {
    // V100 (experimental sm_70 build): gate and up projections, then silu(gate) * up - ONE kernel when both
    // projections are S-family (`s_gemv_pair_silu`: one read of x, SwiGLU in the epilogue, `up` never
    // materialised).  The pair kernel is bit-exact vs the three-kernel sequence (shared row math, shared
    // SwiGLU expression).  The ready-made engine's path below is untouched.
    bool paired = false;
    if (!native_gate && !native_up) {
        paired = s_gemv_pair_silu(x_q8_0, x_q8k, gate_form, gate_codes, gate_scales, gate_off,
                                  up_form, up_codes, up_scales, up_off, gate, n_embd, n_ff, 32,
                                  native_projection ? 2 : 0, stream);
    }
    if (paired) {
        // `gate` already holds the products
    } else {
        const void* x_q8_1 = (native && native->x_q8_1) ? native->x_q8_1 : nullptr;
        if ((native_gate || native_up) && !x_q8_1) {
            native_quantize_q8_1(x_f32, native->q8_1, (int) n_embd, 1, stream);
            x_q8_1 = native->q8_1;
        }
        if (native_gate)
            native_mmvq(native->gate_type, native->gate_data, x_q8_1, gate, (int) n_embd, (int) n_ff, 1, stream);
        else
            gemv(gate_form, gate_codes, gate_scales, gate_off, x_q8_0, x_q8k, gate, n_embd, n_ff);
        if (native_up)
            native_mmvq(native->up_type, native->up_data, x_q8_1, up, (int) n_embd, (int) n_ff, 1, stream);
        else
            gemv(up_form, up_codes, up_scales, up_off, x_q8_0, x_q8k, up, n_embd, n_ff);
    }

    // down: (n_ff) -> (n_embd), and THE INTERMEDIATE IS QUANTIZED TO THE DOWN WEIGHT'S OWN CONTRACT - which is
    // what `ggml_mul_mat` does for every matmul in the model.  It used to be rounded to fp16 with no
    // justification beyond "the kernel takes fp16".
    //
    // When the pair kernel ran, `gate` already holds the products and only the quantizer is left.  Otherwise
    // silu(gate) * up AND the quantization are ONE kernel (was: swiglu pass, then quantize); the products
    // land in `gate` exactly as `swiglu_kernel` left them and the blocks are the same bytes the standalone
    // quantizers produced.  The legacy silu is the double-precision `ref/moe.py` form (`swilu_kind` 0).
    if (paired) {
        if (native_down) {
            native_quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, stream);
        } else if (down_form.act_kind == 1) {
            if (n_ff % 256 != 0) {
                std::fprintf(stderr, "shared_expert: the down weight wants Q8_K but n_ff %lld is not a multiple "
                                     "of 256; Q8_K is structurally impossible here\n", (long long) n_ff);
                std::exit(1);
            }
            quantize_q8_K(gate, h_q8k, n_ff, stream);
        } else {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
        }
    } else if (native_projection) {
        native_swiglu_kernel<<<g_ff, THREADS, 0, (cudaStream_t) stream>>>(gate, up, gate, (int) n_ff);
        if (native_down) {
            native_quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, stream);
        } else if (down_form.act_kind == 1) {
            if (n_ff % 256 != 0) {
                std::fprintf(stderr, "shared_expert: the down weight wants Q8_K but n_ff %lld is not a multiple "
                                     "of 256; Q8_K is structurally impossible here\n", (long long) n_ff);
                std::exit(1);
            }
            quantize_q8_K(gate, h_q8k, n_ff, stream);
        } else {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
        }
    } else if (native_down) {
        // no fused entry for the Q8_1 contract; the swilu pass and the q8_1 quantizer stay separate
        swiglu_kernel<<<g_ff, THREADS, 0, (cudaStream_t) stream>>>(gate, up, gate, (int) n_ff);
        native_quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, stream);
    } else if (down_form.act_kind == 1) {
        if (n_ff % 256 != 0) {
            std::fprintf(stderr, "shared_expert: the down weight wants Q8_K but n_ff %lld is not a multiple "
                                 "of 256; Q8_K is structurally impossible here\n", (long long) n_ff);
            std::exit(1);
        }
        swilu_quantize_q8_K(gate, up, gate, n_ff, 0, h_q8k, stream);
    } else {
        swilu_quantize_q8_0(gate, up, gate, n_ff, 0, h_q8_0, stream);
    }
    if (native_down) {
        native_mmvq(native->down_type, native->down_data, native->q8_1, out, (int) n_ff, (int) n_embd, 1, stream);
    } else {
        gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
    }
        } else
#endif
        {
    // gate and up projections, then silu(gate) * up in place in `gate`
    const void* x_q8_1 = (native && native->x_q8_1) ? native->x_q8_1 : nullptr;
    if ((native_gate || native_up) && !x_q8_1) {
        native_quantize_q8_1(x_f32, native->q8_1, (int) n_embd, 1, stream);
        x_q8_1 = native->q8_1;
    }
    if (native_gate)
        native_mmvq(native->gate_type, native->gate_data, x_q8_1, gate, (int) n_embd, (int) n_ff, 1, stream);
    else
        gemv(gate_form, gate_codes, gate_scales, gate_off, x_q8_0, x_q8k, gate, n_embd, n_ff);
    if (native_up)
        native_mmvq(native->up_type, native->up_data, x_q8_1, up, (int) n_embd, (int) n_ff, 1, stream);
    else
        gemv(up_form, up_codes, up_scales, up_off, x_q8_0, x_q8k, up, n_embd, n_ff);
    if (native_projection && native_down && fused_swiglu_q81_enabled()) {
        native_swiglu_quantize_q8_1(gate, up, native->q8_1, (int) n_ff, 1, stream);
        native_mmvq(native->down_type, native->down_data, native->q8_1, out, (int) n_ff, (int) n_embd, 1, stream);
    } else {
        if (native_projection)
            native_swiglu_kernel<<<g_ff, THREADS, 0, (cudaStream_t) stream>>>(gate, up, gate, (int) n_ff);
        else
            swiglu_kernel<<<g_ff, THREADS, 0, (cudaStream_t) stream>>>(gate, up, gate, (int) n_ff);

        // down: (n_ff) -> (n_embd), and THE INTERMEDIATE IS QUANTIZED TO THE DOWN WEIGHT'S OWN CONTRACT - which is
        // what `ggml_mul_mat` does for every matmul in the model.  It used to be rounded to fp16 with no
        // justification beyond "the kernel takes fp16".
        if (native_down) {
            native_quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, stream);
            native_mmvq(native->down_type, native->down_data, native->q8_1, out, (int) n_ff, (int) n_embd, 1, stream);
        } else if (down_form.act_kind == 1) {
            if (n_ff % 256 != 0) {
                std::fprintf(stderr, "shared_expert: the down weight wants Q8_K but n_ff %lld is not a multiple "
                                     "of 256; Q8_K is structurally impossible here\n", (long long) n_ff);
                std::exit(1);
            }
            quantize_q8_K(gate, h_q8k, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        } else if (down_form.code_bits == 2) {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        } else {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        }
    }
        }

    // the per-token scalar gate, then the multiply.  Note the gate is computed from `x`, the ORIGINAL hidden
    // state, not from anything the expert produced. The historical branch uses BF16-rounded inputs; the
    // native branch uses the pinned CUDA FP32 activation contract.
    // `<<<1, 256>>>`: one block, because the output is ONE scalar and a second block would only add a global
    // round trip.  256 threads is the reduction's width, not the problem's size.
    if (use_native) {
        bf16_gemv_fp32_mmvf(x_f32, gate_inp_bf16, g, n_embd, 1, stream);
        launch_sigmoid_scale_rows(out, g, (int) n_embd, 1, (cudaStream_t) stream);
    } else {
        scalar_gate_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(x_bf16, gate_inp_bf16, g, (int) n_embd);
        scale_kernel<<<g_embd, THREADS, 0, (cudaStream_t) stream>>>(out, g, (int) n_embd);
    }

    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "shared_expert: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

void moe_combine(const float* parts, const float* weights, const float* shared, float* y, int64_t n_embd,
                 int64_t k, void* stream) {
    if (n_embd <= 0 || k <= 0) return;
    // k > 64 is refused rather than truncated: silently summing the first 64 of a longer list would be a
    // wrong answer that looks like a right one, and no geometry in this artifact comes close to it.
    if (k > 64) {
        std::fprintf(stderr, "moe_combine: k = %lld exceeds 64\n", (long long) k);
        std::exit(1);
    }
    const unsigned grid = (unsigned) ((n_embd + THREADS - 1) / THREADS);
    moe_combine_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(parts, weights, shared, y, (int) n_embd,
                                                                   (int) k, shared != nullptr);
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "moe_combine: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}
