// loop: part of the loop_adapter monolith: the safetensors upload path: g_coda_sel, target_suffix, upload_folded_lora, finish_store, upload_dual_parts and upload_to_store (monolith lines 704-1070)
// loop_adapter_upload.cuh - part of the loop_adapter monolith: the safetensors upload path: g_coda_sel, target_suffix, upload_folded_lora, finish_store, upload_dual_parts and upload_to_store (monolith lines 704-1070)

#pragma once

std::string g_coda_sel = "universal";

const char* target_suffix(LoopTarget t) {
    switch (t) {
        case LoopTarget::kGdnQkv: return "linear_attn.in_proj_qkv";
        case LoopTarget::kGdnZ: return "linear_attn.in_proj_z";
        case LoopTarget::kGdnA: return "linear_attn.in_proj_a";
        case LoopTarget::kGdnB: return "linear_attn.in_proj_b";
        case LoopTarget::kGdnOut: return "linear_attn.out_proj";
        case LoopTarget::kQsaQ: return "self_attn.q_proj";
        case LoopTarget::kQsaK: return "self_attn.k_proj";
        case LoopTarget::kQsaV: return "self_attn.v_proj";
        case LoopTarget::kQsaO: return "self_attn.o_proj";
        case LoopTarget::kMoeGate: return "mlp.gate";
        case LoopTarget::kShGate: return "mlp.shared_expert.gate_proj";
        case LoopTarget::kShUp: return "mlp.shared_expert.up_proj";
        case LoopTarget::kShDown: return "mlp.shared_expert.down_proj";
        default: return "";
    }
}

// The adapters were trained on the Hugging Face checkpoint, where a GDN layer's value heads are grouped by key head
// (value head v reads key head v / R, R = HV / HK).  llama.cpp's converter (`_reorder_v_heads` in conversion/qwen.py)
// stores them tiled in the GGUF, and the GDN kernels pair value head t with key head t % HK (docs/GDN_CONTRACT.md):
// GGUF slot t = r * HK + k holds HF head k * R + r.  So the LoRAs that touch value heads are permuted the same way at
// upload: the rows of qkv's V block, of z, a and b, and the input columns of out.  QSA, router and shared-expert
// LoRAs need nothing.  STRATA_LOOP_VHEAD_ORDER=asis keeps the checkpoint's order (for A/B checks only).
bool vhead_tile_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_LOOP_VHEAD_ORDER");
        return !(e != nullptr && std::strcmp(e, "asis") == 0);
    }();
    return on;
}

/// Move value-head blocks of a row-major [rows, cols] matrix from HF to GGUF order: `dv` rows per head starting at
/// row `row0` (by_rows), or `dv` columns per head starting at column 0.
void vhead_reorder(std::vector<float>& m, int64_t rows, int64_t cols, bool by_rows, int64_t row0, int64_t hk,
                   int64_t hv, int64_t dv) {
    if (hk <= 0 || hv <= hk || hv % hk != 0 || dv <= 0) return;
    const int64_t R = hv / hk;
    const std::vector<float> src = m;
    for (int64_t v = 0; v < hv; ++v) {
        const int64_t t = (v % R) * hk + v / R;
        if (by_rows) {
            for (int64_t d = 0; d < dv; ++d)
                std::copy_n(src.begin() + (row0 + v * dv + d) * cols, cols, m.begin() + (row0 + t * dv + d) * cols);
        } else {
            for (int64_t r = 0; r < rows; ++r)
                std::copy_n(src.begin() + r * cols + v * dv, dv, m.begin() + r * cols + t * dv);
        }
    }
}

bool is_gdn_target(LoopTarget t) {
    return t == LoopTarget::kGdnQkv || t == LoopTarget::kGdnZ || t == LoopTarget::kGdnA || t == LoopTarget::kGdnB ||
           t == LoopTarget::kGdnOut;
}

bool upload_folded_lora(LoopAdapterStore& st, const std::map<std::string, HostTensor>& tensors,
                        const std::string& pfx, LoopTarget target, float lora_alpha, int p_idx, int rem_idx,
                        bool per_pass, int max_slot, LoopLoraPair& dst, std::string& err) {
    auto ita = tensors.find(pfx + ".lora_a");
    auto itb = tensors.find(pfx + ".lora_b");
    if (ita == tensors.end() || itb == tensors.end()) return true;  // absent is normal (e.g. GDN vs QSA)
    const HostTensor& ta = ita->second;
    const HostTensor& tb = itb->second;
    if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
        err = "loop_adapter: invalid LoRA shapes for " + pfx;
        return false;
    }
    const int rank = (int) ta.shape[0];
    const int in_dim = (int) ta.shape[1];
    const int out_dim = (int) tb.shape[0];
    if (rank <= 0 || rank > kMaxRank) {
        err = "loop_adapter: unsupported LoRA rank " + std::to_string(rank) + " for " + pfx;
        return false;
    }
    const float scale = (lora_alpha > 0.0f) ? (lora_alpha / (float) rank) : 1.0f;
    std::vector<float> gate((size_t) rank, 1.0f);
    if (per_pass && p_idx >= 0 && rem_idx >= 0) {
        auto itp = tensors.find(pfx + ".pass_delta");
        auto itr = tensors.find(pfx + ".rem_delta");
        if (itp != tensors.end() && itr != tensors.end() && itp->second.shape.size() == 2 &&
            itp->second.shape[1] == rank) {
            const int ns = (int) itp->second.shape[0];
            const int pi = clamp_slot(p_idx, ns, max_slot);
            const int ri = clamp_slot(rem_idx, ns, max_slot);
            for (int r = 0; r < rank; ++r) {
                gate[(size_t) r] += itp->second.data[(size_t) pi * (size_t) rank + (size_t) r] +
                                    itr->second.data[(size_t) ri * (size_t) rank + (size_t) r];
            }
        }
    }
    std::vector<float> b_eff((size_t) out_dim * (size_t) rank);
    for (int o = 0; o < out_dim; ++o) {
        for (int r = 0; r < rank; ++r) {
            b_eff[(size_t) o * (size_t) rank + (size_t) r] =
                tb.data[(size_t) o * (size_t) rank + (size_t) r] * (gate[(size_t) r] * scale);
        }
    }
    std::vector<float> a_ord;  // out's A with its input columns in GGUF value-head order
    if (vhead_tile_on() && is_gdn_target(target)) {
        const core::ModelGeometry& g = core::kCompiledGeometry;
        const int64_t HK = g.ssm_k_heads, HV = g.ssm_v_heads, DV = g.ssm_value_dim / g.ssm_v_heads;
        const int64_t KD = g.ssm_k_heads * g.ssm_state_size;  // q and k blocks of qkv: key heads, untouched
        const int64_t want = target == LoopTarget::kGdnQkv ? 2 * KD + HV * DV
                           : target == LoopTarget::kGdnOut ? HV * DV
                           : target == LoopTarget::kGdnZ   ? HV * DV
                                                           : HV;
        const int64_t got = target == LoopTarget::kGdnOut ? in_dim : out_dim;
        if (got != want) {
            err = "loop_adapter: " + pfx + " has " + std::to_string(got) + " value-head channels, the model has " +
                  std::to_string(want);
            return false;
        }
        switch (target) {
            case LoopTarget::kGdnQkv: vhead_reorder(b_eff, out_dim, rank, true, 2 * KD, HK, HV, DV); break;
            case LoopTarget::kGdnZ: vhead_reorder(b_eff, out_dim, rank, true, 0, HK, HV, DV); break;
            case LoopTarget::kGdnA:
            case LoopTarget::kGdnB: vhead_reorder(b_eff, out_dim, rank, true, 0, HK, HV, 1); break;
            case LoopTarget::kGdnOut:
                a_ord = ta.data;
                vhead_reorder(a_ord, rank, in_dim, false, 0, HK, HV, DV);
                break;
            default: break;
        }
    }
    dst.a = st.upload_f32(a_ord.empty() ? ta.data : a_ord, err);
    if (!dst.a) return false;
    dst.b_eff = st.upload_f32(b_eff, err);
    if (!dst.b_eff) return false;
    dst.in_dim = in_dim;
    dst.out_dim = out_dim;
    dst.rank = rank;
    return true;
}

// Fixed scratch buffers + cuBLAS handle (shared by both adapter formats).
bool finish_store(LoopAdapterStore& st, LoopAdapter& cfg, int total_hooks, int max_in_dim, std::string& err) {
    st.max_f16_in_dim = max_in_dim;
    st.d_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_f16_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_in_dim * sizeof(float), err));
    st.d_ws_ns = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_na = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_rms = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc * sizeof(float), err));
    if (!st.d_lora_tmp || !st.d_sh_lora_tmp || !st.d_f16_tmp || !st.d_ws_ns || !st.d_ws_na || !st.d_ws_rms) {
        st.reset();
        return false;
    }
    if (cublasCreate(&st.blas) != CUBLAS_STATUS_SUCCESS) {
        st.blas = nullptr;  // graceful fallback to custom kernels
    }
    cfg.total_lora_hooks = total_hooks;
    st.ready = true;
    return true;
}

// strata_dual_coda_loop_v1 (03_train_dual_coda_loop.py): mixers.{il}.{norm,mix_a,mix_b,gate}, core_lora.pass_{1,2}.{il}.
// {attn,mlp}_{a,b}, coda_lora.{sel}.{il}.{attn,mlp}_{a,b}, meta.cd_omega. Every LoRA delta is scaled by 0.25.
bool upload_dual_parts(LoopAdapterStore& st, const std::map<std::string, HostTensor>& T, LoopAdapter& cfg,
                       int& total_hooks, int& max_in_dim, std::string& err) {
    constexpr float kLoraScale = 0.25f;
    const int hc_dim = (int) cfg.hc_dim;
    const int core_len = cfg.core_end - cfg.core_start;
    const int extra_p = cfg.num_passes - 1;
    if (extra_p > 2) { err = "loop_adapter: the dual-coda file holds core_lora.pass_1 and pass_2 only (--loop-passes <= 3)"; return false; }
    auto get = [&](const std::string& n) -> const HostTensor* {
        auto it = T.find(n);
        if (it == T.end()) { err = "loop_adapter: missing tensor '" + n + "'"; return nullptr; }
        return &it->second;
    };
    {
        std::vector<float> zeros((size_t) hc_dim, 0.0f);
        st.d_zero = st.upload_f32(zeros, err);
        if (!st.d_zero) return false;
    }
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string p = "mixers." + std::to_string(cfg.core_start + i) + ".";
        const HostTensor *nw = get(p + "norm.weight"), *ma = get(p + "mix_a.weight"), *mb = get(p + "mix_b.weight"),
                         *gt = get(p + "gate.weight");
        if (!nw || !ma || !mb || !gt) return false;
        if ((int) nw->data.size() != hc_dim || ma->shape.size() != 2 || ma->shape[1] != hc_dim || mb->shape.size() != 2 ||
            mb->shape[0] != hc_dim || mb->shape[1] != ma->shape[0] || (int) gt->data.size() != hc_dim) {
            err = "loop_adapter: dual-coda mixer shape mismatch at layer " + std::to_string(cfg.core_start + i);
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        std::vector<float> w1(nw->data), gs(gt->data);
        for (float& v : w1) v += 1.0f;                       // rms_norm_f32(delta, 1 + mix_norm)
        for (float& v : gs) v = 1.0f / (1.0f + std::exp(-v));  // g = sigmoid(mix_gate)
        auto& mx = st.mixers[(size_t) i];
        mx.norm_w = st.upload_f32(w1, err);
        mx.mix_a = st.upload_f32(ma->data, err);
        mx.mix_b = st.upload_f32(mb->data, err);
        float* g = st.upload_f32(gs, err);
        if (!mx.norm_w || !mx.mix_a || !mx.mix_b || !g) return false;
        mx.g_eff.assign((size_t) extra_p, g);
        mx.dk_eff.assign((size_t) extra_p, st.d_zero);
    }
    auto pair = [&](const std::string& an, const std::string& bn, LoopLoraPair& dst) -> bool {
        const HostTensor *ta = get(an), *tb = get(bn);
        if (!ta || !tb) return false;
        if (ta->shape.size() != 2 || tb->shape.size() != 2 || ta->shape[0] != tb->shape[1] || ta->shape[0] > kMaxRank) {
            err = "loop_adapter: invalid LoRA shapes for " + an;
            return false;
        }
        std::vector<float> b_eff(tb->data);
        for (float& v : b_eff) v *= kLoraScale;
        dst.a = st.upload_f32(ta->data, err);
        dst.b_eff = st.upload_f32(b_eff, err);
        if (!dst.a || !dst.b_eff) return false;
        dst.rank = (int) ta->shape[0];
        dst.in_dim = (int) ta->shape[1];
        dst.out_dim = (int) tb->shape[0];
        ++total_hooks;
        max_in_dim = std::max(max_in_dim, dst.in_dim);
        return true;
    };
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    const char* kinds[2] = {"attn", "mlp"};
    const LoopTarget tg[2] = {LoopTarget::kAttn, LoopTarget::kMlp};
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    for (int p = 0; p < extra_p; ++p)
        for (int i = 0; i < core_len; ++i)
            for (int k = 0; k < 2; ++k) {
                const std::string b = "core_lora.pass_" + std::to_string(p + 1) + "." + std::to_string(cfg.core_start + i) + "." + kinds[k];
                if (!pair(b + "_a.weight", b + "_b.weight",
                          st.core_loras[((size_t) p * (size_t) core_len + (size_t) i) * n_tgt + (size_t) tg[k]]))
                    return false;
            }
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j)
        for (int k = 0; k < 2; ++k) {
            const std::string b = "coda_lora." + cfg.coda_sel + "." + std::to_string(cfg.core_end + j) + "." + kinds[k];
            if (!pair(b + "_a.weight", b + "_b.weight", st.coda_loras[(size_t) j * n_tgt + (size_t) tg[k]])) return false;
        }
    const HostTensor* cd = get("meta.cd_omega");
    if (!cd) return false;
    cfg.coda_cd = cd->data;
    for (float& v : cfg.coda_cd) v = std::min(1.0f, std::max(0.0f, v));   // .clamp(0, 1)
    if ((int) cfg.coda_cd.size() < cfg.coda_lora_layers) { err = "loop_adapter: meta.cd_omega is shorter than the coda"; return false; }
    return true;
}

bool upload_to_store(LoopAdapterStore& st, int dev, const std::map<std::string, HostTensor>& tensors, LoopAdapter& cfg,
                     bool per_pass_cond, std::string& err) {
    st.reset();
    st.device = dev;
    if (cfg.dual_coda) {
        int total_hooks = 0, max_in_dim = (int) cfg.n_embd;
        if (!upload_dual_parts(st, tensors, cfg, total_hooks, max_in_dim, err)) { st.reset(); return false; }
        return finish_store(st, cfg, total_hooks, max_in_dim, err);
    }

    auto req = [&](const std::string& name) -> const HostTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "loop_adapter: missing tensor '" + name + "'"; return nullptr; }
        return &it->second;
    };

    const int num_passes = cfg.num_passes;
    const int extra_p = num_passes - 1;
    const int core_len = cfg.core_end - cfg.core_start;
    const int max_slot = (cfg.t_max >= 2) ? std::max(0, cfg.t_max - 2) : -1;

    // 1. WorkspaceEntry (shared norm_s, norm_a, entry_a, entry_b + per-pass gs_eff, gm_eff)
    {
        const HostTensor* ns_w = req("workspace_entry.norm_s.weight");
        const HostTensor* na_w = req("workspace_entry.norm_a.weight");
        const HostTensor* ea = req("workspace_entry.entry_a");
        const HostTensor* eb = req("workspace_entry.entry_b");
        const HostTensor* gsb = req("workspace_entry.g_state_base");
        const HostTensor* gmb = req("workspace_entry.g_mix_base");
        if (!ns_w || !na_w || !ea || !eb || !gsb || !gmb) { st.reset(); return false; }
        if ((int64_t) ns_w->data.size() != cfg.hc_dim || (int64_t) na_w->data.size() != cfg.hc_dim ||
            ea->shape.size() != 2 || ea->shape[1] != 2 * cfg.hc_dim || eb->shape.size() != 2 ||
            eb->shape[0] != cfg.hc_dim || eb->shape[1] != ea->shape[0]) {
            err = "loop_adapter: workspace_entry tensor shape mismatch";
            st.reset();
            return false;
        }
        cfg.entry_rank = (int) ea->shape[0];
        if (cfg.entry_rank > kMaxRank) {
            err = "loop_adapter: workspace_entry rank exceeds " + std::to_string(kMaxRank);
            st.reset();
            return false;
        }
        st.we.norm_s_w = st.upload_f32(ns_w->data, err);
        st.we.norm_a_w = st.upload_f32(na_w->data, err);
        st.we.entry_a = st.upload_f32(ea->data, err);
        st.we.entry_b = st.upload_f32(eb->data, err);
        if (!st.we.norm_s_w || !st.we.norm_a_w || !st.we.entry_a || !st.we.entry_b) {
            st.reset();
            return false;
        }
        st.we.gs_eff.resize((size_t) extra_p, nullptr);
        st.we.gm_eff.resize((size_t) extra_p, nullptr);
        auto it_gsp = tensors.find("workspace_entry.g_state_pass");
        auto it_gsr = tensors.find("workspace_entry.g_state_rem");
        auto it_gmp = tensors.find("workspace_entry.g_mix_pass");
        auto it_gmr = tensors.find("workspace_entry.g_mix_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gs = gsb->data;
            std::vector<float> gm = gmb->data;
            if (per_pass_cond && it_gsp != tensors.end() && it_gsr != tensors.end() && it_gmp != tensors.end() &&
                it_gmr != tensors.end()) {
                const int nsl = (int) it_gsp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gs[(size_t) j] += it_gsp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gsr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    gm[(size_t) j] += it_gmp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gmr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            for (float& v : gs) v = std::tanh(v);
            st.we.gs_eff[(size_t) p_idx] = st.upload_f32(gs, err);
            st.we.gm_eff[(size_t) p_idx] = st.upload_f32(gm, err);
            if (!st.we.gs_eff[(size_t) p_idx] || !st.we.gm_eff[(size_t) p_idx]) {
                st.reset();
                return false;
            }
        }
    }

    // 2. CrossPassMixers [core_len]
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        const HostTensor* nw = req(pfx + "norm.weight");
        const HostTensor* ma = req(pfx + "mix_a");
        const HostTensor* mb = req(pfx + "mix_b");
        const HostTensor* gm = req(pfx + "gamma");
        const HostTensor* dk = req(pfx + "delta_kappa");
        if (!nw || !ma || !mb || !gm || !dk) { st.reset(); return false; }
        if ((int64_t) nw->data.size() != cfg.hc_dim || ma->shape.size() != 2 || ma->shape[1] != cfg.hc_dim ||
            mb->shape.size() != 2 || mb->shape[0] != cfg.hc_dim || mb->shape[1] != ma->shape[0]) {
            err = "loop_adapter: mixer shape mismatch at core step " + std::to_string(i);
            st.reset();
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        auto& mx = st.mixers[(size_t) i];
        mx.norm_w = st.upload_f32(nw->data, err);
        mx.mix_a = st.upload_f32(ma->data, err);
        mx.mix_b = st.upload_f32(mb->data, err);
        if (!mx.norm_w || !mx.mix_a || !mx.mix_b) { st.reset(); return false; }
        mx.g_eff.resize((size_t) extra_p, nullptr);
        mx.dk_eff.resize((size_t) extra_p, nullptr);
        auto it_gp = tensors.find(pfx + "gamma_pass");
        auto it_gr = tensors.find(pfx + "gamma_rem");
        auto it_dp = tensors.find(pfx + "dkappa_pass");
        auto it_dr = tensors.find(pfx + "dkappa_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gv = gm->data;
            std::vector<float> dv = dk->data;
            if (per_pass_cond && it_gp != tensors.end() && it_gr != tensors.end() && it_dp != tensors.end() &&
                it_dr != tensors.end()) {
                const int nsl = (int) it_gp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gv[(size_t) j] += it_gp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    dv[(size_t) j] += it_dp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_dr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            mx.g_eff[(size_t) p_idx] = st.upload_f32(gv, err);
            mx.dk_eff[(size_t) p_idx] = st.upload_f32(dv, err);
            if (!mx.g_eff[(size_t) p_idx] || !mx.dk_eff[(size_t) p_idx]) { st.reset(); return false; }
        }
    }

    // 3. Core per-pass LoRAs
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    int total_hooks = 0;
    int max_in_dim = (int) cfg.n_embd;
    for (int p = 1; p < num_passes; ++p) {
        const int p_idx = p - 1;
        const int rem_idx = num_passes - 1 - p;
        for (int i = 0; i < core_len; ++i) {
            const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
            for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
                LoopLoraPair& dst =
                    st.core_loras[((size_t) p_idx * (size_t) core_len + (size_t) i) * n_tgt + (size_t) t];
                if (!upload_folded_lora(st, tensors, lpfx + target_suffix((LoopTarget) t), (LoopTarget) t,
                                        cfg.lora_alpha, p_idx, rem_idx, per_pass_cond, max_slot, dst, err)) {
                    st.reset();
                    return false;
                }
                if (dst.valid()) {
                    ++total_hooks;
                    if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
                }
            }
        }
    }

    // 4. Coda LoRAs
    const int n_coda = std::min(cfg.coda_lora_layers, (int) (cfg.n_layers - cfg.core_end));
    cfg.coda_lora_layers = std::max(0, n_coda);
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j) {
        const std::string cpfx = "coda." + std::to_string(j) + ".";
        for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
            LoopLoraPair& dst = st.coda_loras[(size_t) j * n_tgt + (size_t) t];
            if (!upload_folded_lora(st, tensors, cpfx + target_suffix((LoopTarget) t), (LoopTarget) t,
                                    cfg.lora_alpha, -1, -1, false, max_slot, dst, err)) {
                st.reset();
                return false;
            }
            if (dst.valid()) {
                ++total_hooks;
                if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
            }
        }
    }

    // 5. Fixed scratch buffers + cuBLAS handle for fast batched prefill
    return finish_store(st, cfg, total_hooks, max_in_dim, err);
}

