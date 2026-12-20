// pack: nemochonk_file.cpp
#include "nemochonk_file_part01.cuh"
#include "nemochonk_file_part02.cuh"
#include "nemochonk_file_part03.cuh"
    }
    const uint64_t version = ver->as_u64(0);
    if (version != 31u && version != 11u) {
        err = "Unsupported Section 5 self-check version " + std::to_string(version) + " (known: 31, 11)";
        return false;
    }
    if (recs->a.empty()) {
        err = "Section 5 self-check contains 0 records";
        return false;
    }
    if (report) {
        report->format  = "json";
        report->version = static_cast<uint32_t>(version);
        report->records.clear();
    }

    const size_t   base      = 4u + static_cast<size_t>(json_len);
    const uint64_t blob_len  = s5.size() - base;
    const uint64_t x_offset  = xoff->as_u64(UINT64_MAX);
    const uint8_t* blob      = s5.data() + base;
    auto in_blob = [&](uint64_t off, uint64_t len) { return off <= blob_len && len <= blob_len - off; };

    std::vector<float>  got, x, xf;
    for (size_t ri = 0; ri < recs->a.size(); ++ri) {
        const JsonValue& r = recs->a[ri];
        const std::string where = "Section 5 record " + std::to_string(ri);
        const JsonValue* code_v = r.get("code");
        const JsonValue* cid_v  = r.get("code_id");
        const JsonValue* n_v    = r.get("n_elems");
        const JsonValue* eo_v   = r.get("enc_offset");
        const JsonValue* eb_v   = r.get("enc_bytes");
        const JsonValue* do_v   = r.get("dec_f16_offset");
        if (r.type != JsonValue::Obj || !cid_v || !n_v || !eo_v || !eb_v || !do_v) {
            err = where + " lacks code_id / n_elems / enc_offset / enc_bytes / dec_f16_offset";
            return false;
        }
        const uint64_t cid64 = cid_v->as_u64(0);
        const uint8_t  code  = static_cast<uint8_t>(cid64);
        const uint64_t n     = n_v->as_u64(0);
        const uint64_t eoff  = eo_v->as_u64(UINT64_MAX);
        const uint64_t eb    = eb_v->as_u64(0);
        const uint64_t doff  = do_v->as_u64(UINT64_MAX);
        const std::string cname = codec_name(code);
        if (cid64 > 255u || cname == "UNKNOWN" || code == CODEC_BF16 || code == CODEC_F32) {
            err = where + " has unsupported code_id=" + std::to_string(cid64);
            return false;
        }
        if (code_v && code_v->type == JsonValue::Str && code_v->as_str() != cname) {
            err = where + " code '" + code_v->as_str() + "' does not match code_id=" +
                  std::to_string(cid64) + " (" + cname + ")";
            return false;
        }
        const uint64_t unit = (code == CODEC_MXFP4) ? kMxfp4BlockWeights : kSuperblockWeights;
        if (n == 0u || n > (1u << 24) || (n % unit) != 0u || (n % 128u) != 0u) {
            err = where + " (" + cname + ") has invalid n_elems=" + std::to_string(n);
            return false;
        }
        if (eb != encoded_matrix_bytes(1u, n, code)) {
            err = where + " (" + cname + ") enc_bytes=" + std::to_string(eb) + " != " +
                  std::to_string(encoded_matrix_bytes(1u, n, code)) + " for " + std::to_string(n) + " elems";
            return false;
        }
        if (!in_blob(eoff, eb) || !in_blob(doff, 2u * n) || !in_blob(x_offset, 4u * n)) {
            err = where + " (" + cname + ") enc/dec/x range exceeds the Section 5 blob";
            return false;
        }

        got.assign(static_cast<size_t>(n), 0.0f);
        if (!dequant_matrix(blob + eoff, 1u, static_cast<size_t>(n), code, got.data(), tab)) {
            err = where + " (" + cname + ") dequant_matrix failed";
            return false;
        }
        if (code == CODEC_MXFP4) {
            std::vector<float> iso(static_cast<size_t>(n));
            dequant_mxfp4_int8x2_isomorphism(blob + eoff, 1u, static_cast<size_t>(n), iso.data());
            for (size_t i = 0; i < n; ++i) {
                if (std::isnan(iso[i]) != std::isnan(got[i]) || (!std::isnan(got[i]) && iso[i] != got[i])) {
                    err = where + " MXFP4 2*E2M1 INT8 isomorphism mismatch at elem " + std::to_string(i);
                    return false;
                }
            }
        }

        Section5RecordCheck rc{};
        rc.code    = cname;
        rc.code_id = code;
        rc.n_elems = static_cast<uint32_t>(n);
        // fp16 reference: allow 1e-3 relative (fp16 rounding is <= 4.9e-4) plus a subnormal floor.
        for (size_t i = 0; i < n; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, blob + doff + 2u * i, sizeof(uint16_t));
            const double ref  = static_cast<double>(fp16_to_fp32(h));
            const double g    = static_cast<double>(got[i]);
            const double diff = std::fabs(g - ref);
            if (std::isnan(diff) || diff > 1e-3 * std::fabs(ref) + 1e-7) {
                err = where + " (" + cname + ") decode mismatch at elem " + std::to_string(i) +
                      ": got=" + std::to_string(g) + ", fp16 reference=" + std::to_string(ref);
                return false;
            }
            rc.max_abs_err = std::max(rc.max_abs_err, diff);
            if (ref != 0.0) rc.max_rel_err = std::max(rc.max_rel_err, diff / std::fabs(ref));
        }

        const JsonValue* df_v = r.get("dot_f32");
        const JsonValue* dw_v = r.get("dot_fwht128");
        if (df_v && dw_v) {
            x.assign(static_cast<size_t>(n), 0.0f);
            std::memcpy(x.data(), blob + x_offset, static_cast<size_t>(4u * n));
            xf = x;
            fwht128_inplace(xf.data(), xf.size());
            double dot = 0.0, dotw = 0.0, mag = 0.0, magw = 0.0;
            for (size_t i = 0; i < n; ++i) {
                dot  += static_cast<double>(got[i]) * x[i];
                dotw += static_cast<double>(got[i]) * xf[i];
                mag  += std::fabs(static_cast<double>(got[i]) * x[i]);
                magw += std::fabs(static_cast<double>(got[i]) * xf[i]);
            }
            rc.has_dots     = true;
            rc.dot_f32_ref  = df_v->as_f64(0.0);
            rc.dot_fwht_ref = dw_v->as_f64(0.0);
            rc.dot_f32_got  = dot;
            rc.dot_fwht_got = dotw;
            if (!(std::fabs(dot - rc.dot_f32_ref) <= 1e-4 * mag + 1e-6)) {
                err = where + " (" + cname + ") dot(dec, x) = " + std::to_string(dot) +
                      " != stored dot_f32 " + std::to_string(rc.dot_f32_ref);
                return false;
            }
            if (!(std::fabs(dotw - rc.dot_fwht_ref) <= 1e-4 * magw + 1e-6)) {
                err = where + " (" + cname + ") dot(dec, FWHT128(x)) = " + std::to_string(dotw) +
                      " != stored dot_fwht128 " + std::to_string(rc.dot_fwht_ref);
                return false;
            }
        }
        rc.ok = true;
        if (report) report->records.push_back(rc);
    }
    return true;
}

} // namespace

bool NemoChonkPackReader::verify_section5_selfcheck(std::string& err, float tol) const {
    return verify_section5_selfcheck(err, tol, nullptr);
}

bool NemoChonkPackReader::verify_section5_selfcheck(
    std::string&         err,
    float                tol,
    Section5CheckReport* report
) const {
    if (!is_open()) {
        err = "Reader is not open";
        return false;
    }
    if (header_.sections[5].byte_length == 0ull) {
        err = "Section 5 self-check is empty";
        return false;
    }
    std::vector<uint8_t> s5;
    if (!read_section(5u, s5, err)) {
        return false;
    }
    if (s5.size() < sizeof(Section5SelfCheckHeader)) {
        err = "Section 5 self-check is truncated (< 16 B header)";
        return false;
    }

    // Golden vectors decode with the pack's own Gosset table when it ships one.
    alignas(64) uint8_t tab[256][8];
    std::memcpy(tab, e8p_table_, sizeof(tab));
    if (const TrunkTensorMeta* e8p_meta = find_trunk_tensor("sq.e8p_tables");
        e8p_meta != nullptr && e8p_meta->bytes == sizeof(tab)) {
        std::string tmp_err;
        if (!read_trunk_tensor_bytes("sq.e8p_tables", tab, sizeof(tab), tmp_err)) {
            err = "Section 5: cannot read sq.e8p_tables: " + tmp_err;
            return false;
        }
    }

    Section5SelfCheckHeader hdr{};
    std::memcpy(&hdr, s5.data(), sizeof(Section5SelfCheckHeader));
    if (std::memcmp(hdr.magic, kSelfCheckMagic, sizeof(kSelfCheckMagic)) != 0) {
        return verify_section5_json(s5, tab, err, report);
    }
    if (report) {
        report->format  = "STCHK31";
        report->version = 31u;
        report->records.clear();
    }
    if (hdr.num_records == 0u) {
        err = "Section 5 self-check contains 0 records";
        return false;
    }

    size_t pos = sizeof(Section5SelfCheckHeader);
    std::vector<float> got;
    std::vector<float> iso;

    for (uint32_t ri = 0; ri < hdr.num_records; ++ri) {
        if (pos + 8u > s5.size()) {
            err = "Section 5 self-check record " + std::to_string(ri) + " header truncated";
            return false;
        }
        uint32_t code_id = 0;
        uint32_t raw_len = 0;
        std::memcpy(&code_id, s5.data() + pos + 0u, sizeof(uint32_t));
        std::memcpy(&raw_len, s5.data() + pos + 4u, sizeof(uint32_t));

        size_t n_elems = 0;
        const uint8_t code_u8 = static_cast<uint8_t>(code_id);
        if (code_u8 == CODEC_MXFP4) {
            if (raw_len == 0u || (raw_len % 17u) != 0u) {
                err = "Section 5 MXFP4 record " + std::to_string(ri) + " has invalid raw_bytes_len=" +
                      std::to_string(raw_len);
                return false;
            }
            n_elems = (static_cast<size_t>(raw_len) / 17u) * 32u;
        } else if (code_u8 == CODEC_BF16) {
            if (raw_len == 0u || (raw_len % 2u) != 0u) {
                err = "Section 5 BF16 record " + std::to_string(ri) + " has invalid raw_bytes_len";
                return false;
            }
            n_elems = raw_len / 2u;
        } else if (code_u8 == CODEC_F32) {
            if (raw_len == 0u || (raw_len % 4u) != 0u) {
                err = "Section 5 F32 record " + std::to_string(ri) + " has invalid raw_bytes_len";
                return false;
            }
            n_elems = raw_len / 4u;
        } else {
            const uint32_t sb_bytes = codec_bytes_per_256(code_u8);
            if (sb_bytes == 0u || raw_len == 0u || (raw_len % sb_bytes) != 0u) {
                err = "Section 5 record " + std::to_string(ri) + " has unsupported code_id=" +
                      std::to_string(code_id) + " or raw_bytes_len=" + std::to_string(raw_len);
                return false;
            }
            n_elems = (static_cast<size_t>(raw_len) / sb_bytes) * kSuperblockWeights;
        }

        const size_t ref_off = static_cast<size_t>(align_up_u64(8ull + raw_len, 4ull));
        const size_t rec_sz  = ref_off + n_elems * sizeof(float);
        if (pos + rec_sz > s5.size()) {
            err = "Section 5 record " + std::to_string(ri) + " extends past section end";
            return false;
        }

        const uint8_t* raw_ptr = s5.data() + pos + 8u;
        const uint8_t* ref_ptr = s5.data() + pos + ref_off;

        got.resize(n_elems);
        if (!dequant_matrix(raw_ptr, 1u, n_elems, code_u8, got.data(), tab)) {
            err = "Section 5 dequant_matrix failed for code_id=" + std::to_string(code_id);
            return false;
        }

        if (code_u8 == CODEC_MXFP4) {
            iso.resize(n_elems);
            dequant_mxfp4_int8x2_isomorphism(raw_ptr, 1u, n_elems, iso.data());
            for (size_t i = 0; i < n_elems; ++i) {
                if (std::isnan(iso[i]) != std::isnan(got[i]) ||
                    (!std::isnan(got[i]) && iso[i] != got[i])) {
                    err = "Section 5 MXFP4 2*E2M1 INT8 isomorphism mismatch at elem " + std::to_string(i);
                    return false;
                }
            }
        }

        Section5RecordCheck rc{};
        rc.code    = codec_name(code_u8);
        rc.code_id = code_u8;
        rc.n_elems = static_cast<uint32_t>(n_elems);
        for (size_t i = 0; i < n_elems; ++i) {
            float ref_v = 0.0f;
            std::memcpy(&ref_v, ref_ptr + i * sizeof(float), sizeof(float));
            const float diff = std::fabs(got[i] - ref_v);
            if (std::isnan(diff) || diff > tol) {
                err = "Section 5 self-check mismatch for code_id=" + std::to_string(code_id) +
                      " (" + codec_name(code_u8) + ") at elem " + std::to_string(i) +
                      ": got=" + std::to_string(got[i]) + ", expected=" + std::to_string(ref_v);
                return false;
            }
            rc.max_abs_err = std::max(rc.max_abs_err, static_cast<double>(diff));
        }
        rc.ok = true;
        if (report) report->records.push_back(rc);
        pos += rec_sz;
    }

    return true;
}

DryRunMemoryPlan NemoChonkPackReader::compute_dry_run_gpu_plan(const DryRunPlanOptions& opts) const {
    DryRunMemoryPlan plan{};
    plan.total_experts = static_cast<uint32_t>(experts_.size());

    // 1. Fixed VRAM footprint (Section 1 trunk + Section 2 lookahead/screen + GDP state + workspace)
    uint64_t trunk_bytes = 0;
    for (const auto& t : trunk_tensors_) {
        trunk_bytes += t.bytes;
    }
    if (trunk_bytes == 0ull) {
        trunk_bytes = header_.sections[1].byte_length;
    }

    uint64_t sec2_bytes = 0;
    for (const auto& b : section2_blobs_) {
        sec2_bytes += b.bytes;
    }
    if (sec2_bytes == 0ull) {
        sec2_bytes = header_.sections[2].byte_length;
    }

    uint64_t total_expert_bytes = 0;
    for (const auto& e : experts_) {
        total_expert_bytes += e.body_bytes;
    }

    const uint32_t slots = std::max(1u, opts.running_slots);
    const uint64_t gdp_s_bytes =
        static_cast<uint64_t>(cfg_.gdp_heads) * cfg_.gdp_dv * cfg_.gdp_dk * 2ull;
    const uint64_t gdp_conv_bytes =
        static_cast<uint64_t>(cfg_.gdp_conv_channels()) *
        (cfg_.gdp_conv_kernel > 0u ? (cfg_.gdp_conv_kernel - 1u) : 0u) * 2ull;
    const uint64_t gdp_state_bytes =
        static_cast<uint64_t>(cfg_.n_gdp_layers) * slots * (gdp_s_bytes + gdp_conv_bytes);

    const uint64_t dmtp5_vram_bytes = opts.include_dmtp5 ? (300ull << 20) : 0ull;
    const uint64_t logits_scratch =
        static_cast<uint64_t>(cfg_.vocab_size) * sizeof(float) * slots;
    const uint64_t act_scratch =
        std::min<uint64_t>(256ull << 20, static_cast<uint64_t>(cfg_.dim) * 16384ull * slots + logits_scratch);
    const uint64_t model_bytes = trunk_bytes + total_expert_bytes;
    const uint64_t driver_headroom = (model_bytes >= (1ull << 30))
        ? (256ull << 20)
        : (model_bytes / 16ull);

    plan.fixed_vram_bytes =
        trunk_bytes + sec2_bytes + gdp_state_bytes + dmtp5_vram_bytes + act_scratch + driver_headroom;

    // 2. Per-token KV cache cost across all DSA layers (+1 mtp layer if DMTP5 active)
    const uint32_t kv_layers = cfg_.n_dsa_layers + (opts.include_dmtp5 ? 1u : 0u);
    const uint64_t bpt_fp8 = static_cast<uint64_t>(kv_layers) *
        dsa_layer_bytes_per_token(KvCacheFormat::FP8_E4M3, cfg_.dsa_head_dim, cfg_.dsa_idx_dim);
    const uint64_t bpt_k8v4 = static_cast<uint64_t>(kv_layers) *
        dsa_layer_bytes_per_token(KvCacheFormat::K8V4_Paged, cfg_.dsa_head_dim, cfg_.dsa_idx_dim);
    const uint64_t bpt_req = static_cast<uint64_t>(kv_layers) *
        dsa_layer_bytes_per_token(opts.kv_format, cfg_.dsa_head_dim, cfg_.dsa_idx_dim);

    plan.kv_floor_bytes = opts.requested_context * bpt_req;

    // 3. Context ceilings
    const uint64_t vram_after_fixed =
        (opts.free_vram_bytes > plan.fixed_vram_bytes) ? (opts.free_vram_bytes - plan.fixed_vram_bytes) : 0ull;
    plan.max_start_context_fp8  = (bpt_fp8 > 0ull) ? (vram_after_fixed / bpt_fp8) : 0ull;
    plan.max_start_context_k8v4 = (bpt_k8v4 > 0ull) ? (vram_after_fixed / bpt_k8v4) : 0ull;

    const uint64_t vram_after_full_experts =
        (vram_after_fixed > total_expert_bytes) ? (vram_after_fixed - total_expert_bytes) : 0ull;
    plan.max_full_vram_context_fp8 = (bpt_fp8 > 0ull) ? (vram_after_full_experts / bpt_fp8) : 0ull;

    // 4. Start feasibility check
    if (opts.free_vram_bytes < plan.fixed_vram_bytes + plan.kv_floor_bytes) {
        plan.fits_at_start = false;
        std::ostringstream rs;
        rs << std::fixed << std::setprecision(1)
           << "Insufficient VRAM at start: need "
           << to_mib(plan.fixed_vram_bytes + plan.kv_floor_bytes) << " MiB (fixed="
           << to_mib(plan.fixed_vram_bytes) << " MiB + KV floor="
           << to_mib(plan.kv_floor_bytes) << " MiB), free="
           << to_mib(opts.free_vram_bytes) << " MiB";
        plan.refusal_reason = rs.str();

        // Still report where experts would live (all complement -> pinned RAM up to 45% roof, then SSD)
        const uint64_t pinned_ram_roof = opts.unified_memory ? 0ull : ((opts.avail_ram_bytes * 45ull) / 100ull);
        for (const auto& e : experts_) {
            if (!opts.unified_memory && plan.expert_ram_pinned_bytes + e.body_bytes <= pinned_ram_roof) {
                plan.expert_ram_pinned_bytes += e.body_bytes;
            } else {
                plan.expert_ssd_bytes += e.body_bytes;
            }
        }
        return plan;
    }

    plan.fits_at_start = true;

    // 5. Priority-ordered expert residency: VRAM -> 45% available-RAM pinned complement -> SSD
    const uint64_t expert_vram_budget = opts.free_vram_bytes - plan.fixed_vram_bytes - plan.kv_floor_bytes;
    std::vector<uint32_t> order(experts_.size());
    if (vram_load_order_.size() == experts_.size()) {
        for (size_t i = 0; i < experts_.size(); ++i) {
            const uint32_t idx = vram_load_order_[i];
            order[i] = (idx < experts_.size()) ? idx : static_cast<uint32_t>(i);
        }
    } else {
        std::iota(order.begin(), order.end(), 0u);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            const bool  have = expert_p_hit_.size() == experts_.size();
            const float pa = have ? expert_p_hit_[a] : experts_[a].empirical_p_hit();
            const float pb = have ? expert_p_hit_[b] : experts_[b].empirical_p_hit();
            const bool a_valid = std::isfinite(pa) && pa >= 0.0f && pa <= 1.0f;
            const bool b_valid = std::isfinite(pb) && pb >= 0.0f && pb <= 1.0f;
            if (a_valid && b_valid && pa != pb) {
                return pa > pb;
            }
            return experts_[a].expert_id < experts_[b].expert_id;
        });
    }

    const uint64_t pinned_ram_roof = opts.unified_memory ? 0ull : ((opts.avail_ram_bytes * 45ull) / 100ull);
    for (uint32_t idx : order) {
        const uint64_t sb = experts_[idx].body_bytes;
        if (plan.expert_vram_bytes + sb <= expert_vram_budget) {
            plan.expert_vram_bytes += sb;
            ++plan.vram_resident_experts;
        } else if (!opts.unified_memory && plan.expert_ram_pinned_bytes + sb <= pinned_ram_roof) {
            plan.expert_ram_pinned_bytes += sb;
        } else {
            plan.expert_ssd_bytes += sb;
        }
    }

    plan.resident_pct = (plan.total_experts > 0u)
        ? (100.0 * static_cast<double>(plan.vram_resident_experts) / static_cast<double>(plan.total_experts))
        : 100.0;

    return plan;
}

DryRunMemoryPlan NemoChonkPackReader::compute_dry_run_gpu_plan(
    uint64_t      free_vram_bytes,
    uint64_t      avail_ram_bytes,
    uint64_t      requested_context,
    KvCacheFormat kv_format,
    uint32_t      running_slots,
    bool          include_dmtp5,
    bool          unified_memory
) const {
    DryRunPlanOptions opts{};
    opts.free_vram_bytes   = free_vram_bytes;
    opts.avail_ram_bytes   = avail_ram_bytes;
    opts.requested_context = requested_context;
    opts.kv_format         = kv_format;
    opts.running_slots     = running_slots;
    opts.include_dmtp5     = include_dmtp5;
    opts.unified_memory    = unified_memory;
    return compute_dry_run_gpu_plan(opts);
}

} // namespace strata::nemochonk
