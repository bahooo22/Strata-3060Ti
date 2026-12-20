// pack: nemochonk_pack_verifier.cpp
#include "nemochonk_pack_verifier_part01.cuh"
#include "nemochonk_pack_verifier_part02.cuh"
#include "nemochonk_pack_verifier_part03.cuh"
            if (const TrunkTensorMeta* strp_meta = reader.find_trunk_tensor("sq.expert_profile_strp")) {
                if (strp_meta->bytes < 8ull) {
                    report.errors.push_back("sq.expert_profile_strp is smaller than 8 B STRP header");
                } else {
                    std::vector<uint8_t> strp_raw;
                    if (!reader.read_trunk_tensor_bytes("sq.expert_profile_strp", strp_raw, err)) {
                        report.errors.push_back(err);
                    } else if (strp_raw.size() < 8u || std::memcmp(strp_raw.data(), "STRP", 4u) != 0) {
                        report.errors.push_back("sq.expert_profile_strp missing 'STRP' magic");
                    } else {
                        uint32_t cnt = 0u;
                        std::memcpy(&cnt, strp_raw.data() + 4u, sizeof(uint32_t));
                        const size_t need = 8u + static_cast<size_t>(cnt) * sizeof(StrpProfileRecord);
                        if (strp_raw.size() < need) {
                            report.errors.push_back("sq.expert_profile_strp truncated");
                        } else if (cnt != expected_experts) {
                            report.errors.push_back(
                                "sq.expert_profile_strp count=" + std::to_string(cnt) +
                                " mismatches expected_experts=" + std::to_string(expected_experts));
                        } else {
                            for (uint32_t r = 0u; r < cnt; ++r) {
                                StrpProfileRecord rec{};
                                std::memcpy(&rec, strp_raw.data() + 8u + r * sizeof(rec), sizeof(rec));
                                if (rec.moe_slot >= cfg.n_moe_layers || rec.expert_id >= cfg.n_experts) {
                                    report.errors.push_back(
                                        "STRP record " + std::to_string(r) + " has out-of-range slot/expert");
                                    break;
                                }
                                if (!std::isfinite(rec.p_hit) || rec.p_hit < 0.0f || rec.p_hit > 1.0f) {
                                    report.errors.push_back(
                                        "STRP record " + std::to_string(r) + " has out-of-range p_hit=" +
                                        std::to_string(rec.p_hit));
                                    break;
                                }
                                if (!std::isfinite(rec.gate_mass) || rec.gate_mass < 0.0f) {
                                    report.errors.push_back(
                                        "STRP record " + std::to_string(r) + " has invalid gate_mass");
                                    break;
                                }
                            }
                        }
                    }
                }
            } else if (const Section2BlobMeta* prior_meta = reader.find_section2_blob("strp_prior_f32")) {
                if (prior_meta->bytes != expected_experts * sizeof(float)) {
                    report.errors.push_back("Section 2 strp_prior_f32 size mismatches expert count");
                } else {
                    std::vector<uint8_t> prior_raw;
                    if (!reader.read_section2_blob("strp_prior_f32", prior_raw, err)) {
                        report.errors.push_back(err);
                    } else {
                        for (size_t i = 0u; i < expected_experts; ++i) {
                            float p = 0.0f;
                            std::memcpy(&p, prior_raw.data() + i * sizeof(float), sizeof(float));
                            if (!std::isfinite(p) || p < 0.0f || p > 1.0f) {
                                report.errors.push_back(
                                    "Section 2 strp_prior_f32[" + std::to_string(i) + "] out of [0, 1]");
                                break;
                            }
                        }
                    }
                }
            }
        }

        // Real packs: the manifest's own expert codec counts must match the directory.
        if (real_pack) {
            const JsonValue* rco = manifest_root.get("rco_summary");
            const JsonValue* cc  = rco ? rco->get("codec_counts") : nullptr;
            if (cc && cc->type == JsonValue::Obj) {
                for (const auto& kv : cc->o) {
                    const auto it = report.codec_histogram.find(kv.key);
                    const uint64_t have = (it == report.codec_histogram.end()) ? 0ull : it->second;
                    if (have != kv.val.as_u64(UINT64_MAX)) {
                        report.errors.push_back("rco_summary.codec_counts[" + kv.key + "]=" +
                                                std::to_string(kv.val.as_u64(0)) + " but the directory has " +
                                                std::to_string(have));
                    }
                }
            }
            if (const JsonValue* tre = manifest_root.get("total_routed_experts")) {
                if (tre->as_u64(0) != reader.experts().size()) {
                    report.errors.push_back("total_routed_experts=" + std::to_string(tre->as_u64(0)) +
                                            " but the directory has " + std::to_string(reader.experts().size()));
                }
            }
        }

        // Real DMTP5 pack: MTP block tensors + adapter, hot MXFP4 / cold S2_E8P split, prior.
        if (kind == PackKind::Drafter && real_pack) {
            static constexpr const char* kReq[] = {
                "mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_linear.weight", "mtp_norm.weight",
                "mtp_layers.0.attention.wq.weight", "mtp_layers.0.attention.wk.weight",
                "mtp_layers.0.attention.wv.weight", "mtp_layers.0.attention.wo.weight",
                "mtp_layers.0.gate.weight", "mtp_layers.0.router_biases",
                "mtp_layers.0.shared_experts.w1.weight", "mtp_layers.0.shared_experts.w2.weight",
                "dmtp5.slot_pos_emb", "dmtp5.lora_A", "dmtp5.lora_B", "dmtp5.W_tree",
                "dmtp5.conf_head.weight", "dmtp5.conf_head.bias", "sq.e8p_tables",
            };
            for (const char* nm : kReq) {
                if (!reader.find_trunk_tensor(nm)) {
                    report.errors.push_back(std::string("DMTP5 pack missing trunk tensor '") + nm + "'");
                }
            }
            auto key_u64 = [&](const char* k) -> uint64_t {
                const JsonValue* v = manifest_root.get(k);
                return v ? v->as_u64(UINT64_MAX) : UINT64_MAX;
            };
            const uint64_t hot = key_u64("hot_mxfp4_experts");
            const uint64_t cold = key_u64("cold_s2_e8p_experts");
            const JsonValue* hot_ids = manifest_root.get("hot_expert_ids");
            const auto& exps = reader.experts();
            if (hot == UINT64_MAX || cold == UINT64_MAX || !hot_ids || hot_ids->type != JsonValue::Arr ||
                hot + cold != exps.size() || hot_ids->a.size() != hot) {
                report.errors.push_back("DMTP5 manifest hot/cold expert counts do not add up to the directory (" +
                                        std::to_string(exps.size()) + " entries)");
            } else {
                std::vector<uint8_t> is_hot(exps.size(), 0u);
                for (const auto& v : hot_ids->a) {
                    const uint64_t id = v.as_u64(UINT64_MAX);
                    if (id < is_hot.size()) is_hot[id] = 1u;
                }
                for (size_t i = 0u; i < exps.size(); ++i) {
                    const uint8_t want = is_hot[exps[i].expert_id] ? CODEC_MXFP4 : CODEC_S2_E8P;
                    if (exps[i].w1_code_id != want || exps[i].w2_code_id != want) {
                        report.errors.push_back("DMTP5 expert " + std::to_string(exps[i].expert_id) +
                                                " codec does not match its hot/cold class");
                        break;
                    }
                }
            }
            // Section 2 is a bare float32[n_experts] MTP routing prior (sums to 1).
            const auto& prior = reader.expert_p_hit();
            double sum = 0.0;
            bool   bad = prior.size() != exps.size();
            for (float p : prior) {
                if (!std::isfinite(p) || p < 0.0f || p > 1.0f) bad = true;
                sum += p;
            }
            if (bad || std::fabs(sum - 1.0) > 1e-3) {
                report.errors.push_back("DMTP5 Section 2 routing prior is not a float32[" +
                                        std::to_string(exps.size()) + "] distribution (sum=" +
                                        std::to_string(sum) + ")");
            }
        }
    } else if (report.profile == 3u) {
        // VisionShard (`nemochonk_vision_v31` fixtures, `nemochonk_pixtral_vision_30l` real)
        if (real_pack) {
            const JsonValue* nl = manifest_root.get("num_hidden_layers");
            std::vector<uint32_t> lids;
            const std::string pre = "vision_encoder.transformer.layers.";
            for (const auto& t : reader.trunk_tensors()) {
                if (t.name.rfind(pre, 0) != 0) continue;
                const uint32_t lid = static_cast<uint32_t>(std::strtoul(t.name.c_str() + pre.size(), nullptr, 10));
                if (std::find(lids.begin(), lids.end(), lid) == lids.end()) lids.push_back(lid);
            }
            if (!nl || nl->as_u64(0) != lids.size()) {
                report.errors.push_back("Vision num_hidden_layers=" + std::to_string(nl ? nl->as_u64(0) : 0ull) +
                                        " but Section 1 holds " + std::to_string(lids.size()) + " encoder layers");
            }
        }
        if (sec1_len == 0ull) {
            report.errors.push_back("VisionShard missing non-empty Section 1 payload");
        } else {
            size_t vision_tensor_count = reader.trunk_tensors().size();
            if (vision_tensor_count == 0u) {
                const JsonValue* alt = manifest_root.get("tensors");
                if (alt && alt->type == JsonValue::Arr) {
                    vision_tensor_count = alt->a.size();
                    for (const auto& item : alt->a) {
                        if (item.type != JsonValue::Obj) continue;
                        const JsonValue* off_v = item.get("offset");
                        const JsonValue* byt_v = item.get("bytes");
                        if (!off_v || !byt_v || off_v->i64 < 0 || byt_v->i64 <= 0) {
                            report.errors.push_back("VisionShard tensor entry has invalid offset/bytes");
                            break;
                        }
                        const uint64_t off = static_cast<uint64_t>(off_v->i64);
                        const uint64_t byt = static_cast<uint64_t>(byt_v->i64);
                        if (off > sec1_len || byt > (sec1_len - off)) {
                            report.errors.push_back("VisionShard tensor exceeds Section 1 bounds");
                            break;
                        }
                    }
                }
            }
            if (vision_tensor_count == 0u) {
                report.errors.push_back("VisionShard Section 0 manifest declares 0 tensors");
            }
        }
    } else if (report.profile == 4u) {
        // DrafterShard (`nemochonk_dmtp5_v31`)
        if (sec1_len == 0ull) {
            report.errors.push_back("DrafterShard missing non-empty Section 1");
        }
        if (sec2_len == 0ull) {
            report.errors.push_back("DrafterShard missing non-empty Section 2");
        }

        const TrunkTensorMeta* hdr_m = reader.find_trunk_tensor("dmtp5.header");
        const TrunkTensorMeta* la_m  = reader.find_trunk_tensor("dmtp5.lora_A");
        const TrunkTensorMeta* lb_m  = reader.find_trunk_tensor("dmtp5.lora_B");
        const TrunkTensorMeta* lt_m  = reader.find_trunk_tensor("dmtp5.litetree_proj");
        if (!hdr_m) report.errors.push_back("DrafterShard missing required 'dmtp5.header' in Section 1");
        if (!la_m)  report.errors.push_back("DrafterShard missing required 'dmtp5.lora_A' in Section 1");
        if (!lb_m)  report.errors.push_back("DrafterShard missing required 'dmtp5.lora_B' in Section 1");
        if (!lt_m)  report.errors.push_back("DrafterShard missing required 'dmtp5.litetree_proj' in Section 1");

        DMTP5Header d5{};
        bool have_d5 = false;
        if (hdr_m) {
            if (hdr_m->bytes != sizeof(DMTP5Header)) {
                report.errors.push_back(
                    "DrafterShard 'dmtp5.header' must be 64 bytes (got " +
                    std::to_string(hdr_m->bytes) + ")");
            } else {
                std::vector<uint8_t> d5_raw;
                if (!reader.read_trunk_tensor_bytes("dmtp5.header", d5_raw, err)) {
                    report.errors.push_back(err);
                } else {
                    std::memcpy(&d5, d5_raw.data(), sizeof(DMTP5Header));
                    have_d5 = true;
                    if (std::memcmp(d5.magic, kDmtp5Magic, sizeof(kDmtp5Magic)) != 0) {
                        report.errors.push_back("DrafterShard 'dmtp5.header' magic != DMTP5V31");
                    }
                    if (d5.version != 310u) {
                        report.errors.push_back(
                            "DrafterShard 'dmtp5.header' version=" + std::to_string(d5.version) +
                            " (expected 310)");
                    }
                    if (d5.num_continuation_slots == 0u || d5.lora_rank == 0u ||
                        d5.screen_vocab_size == 0u || d5.litetree_proj_dim == 0u) {
                        report.errors.push_back("DrafterShard 'dmtp5.header' has zero dimension field");
                    }
                    if (report.vocab_size == 0u) {
                        report.vocab_size = d5.screen_vocab_size;
                    }
                }
            }
        }

        const Section2BlobMeta* scr_m = reader.find_section2_blob("dmtp5.screen_head.weight");
        if (!scr_m) {
            report.errors.push_back("DrafterShard missing required 'dmtp5.screen_head.weight' in Section 2");
        } else {
            if (scr_m->code_id != CODEC_MXFP4) {
                report.errors.push_back(
                    "DrafterShard 'dmtp5.screen_head.weight' must use CODEC_MXFP4 (got " +
                    std::to_string(scr_m->code_id) + ")");
            } else {
                report.codec_histogram["MXFP4"] += 1ull;
            }
            if (scr_m->rows == 0u || scr_m->cols == 0u || (scr_m->cols % kMxfp4BlockWeights) != 0u) {
                report.errors.push_back("DrafterShard 'dmtp5.screen_head.weight' has invalid MXFP4 shape");
            } else if (scr_m->bytes != encoded_matrix_bytes(scr_m->rows, scr_m->cols, CODEC_MXFP4)) {
                report.errors.push_back("DrafterShard 'dmtp5.screen_head.weight' byte length mismatches MXFP4 shape");
            }
            if (have_d5 && scr_m->rows != d5.screen_vocab_size) {
                report.errors.push_back(
                    "DrafterShard 'dmtp5.screen_head.weight' rows=" + std::to_string(scr_m->rows) +
                    " mismatches dmtp5.screen_vocab_size=" + std::to_string(d5.screen_vocab_size));
            }
        }
    }

    // 6. Section 5 `"STCHK31\0"` golden self-check when Section 5 is non-empty
    if (opts.verify_section5 && sec5_len > 0ull) {
        report.section5_checked = true;
        if (const TrunkTensorMeta* e8p_meta = reader.find_trunk_tensor("sq.e8p_tables")) {
            if (e8p_meta->bytes == sizeof(uint8_t) * 256u * 8u) {
                std::vector<uint8_t> file_e8p;
                if (reader.read_trunk_tensor_bytes("sq.e8p_tables", file_e8p, err)) {
                    const uint8_t (*canon)[8] = default_e8p_table();
                    if (std::memcmp(file_e8p.data(), canon, 256u * 8u) != 0) {
                        report.warnings.push_back("sq.e8p_tables differs from canonical Gosset 2*E8 codebook");
                    }
                }
            }
        }
        std::string s5_err;
        Section5CheckReport s5rep{};
        const bool s5_ok = reader.verify_section5_selfcheck(s5_err, opts.selfcheck_tol, &s5rep);
        report.section5_format          = s5rep.format;
        report.section5_version         = s5rep.version;
        report.section5_records         = s5rep.records;
        report.section5_vectors_checked = s5rep.records.size();
        if (!s5_ok) {
            report.section5_ok = false;
            report.errors.push_back(s5_err);
        } else {
            report.section5_ok = true;
        }
    } else if ((report.profile == 0u || report.profile == 1u) && sec5_len == 0ull) {
        report.warnings.push_back("Core pack has empty Section 5 STCHK31 self-check");
    }

    // 7. Section summaries + optional full streaming SHA-256 verification
    bool all_sha_ok = true;
    for (size_t pi = 0u; pi < parts.size(); ++pi) {
        const auto& pt = parts[pi];
        for (uint32_t s = 0u; s < 6u; ++s) {
            const StrataSectionEntryV12& sec = pt.hdr.sections[s];
            if (sec.byte_length == 0ull) {
                continue;
            }
            PackSectionSummary sum{};
            sum.section_id  = s;
            sum.part_index  = static_cast<uint32_t>(pi + 1u);
            sum.file_offset = sec.file_offset;
            sum.byte_length = sec.byte_length;
            sum.sha256_hex  = bytes_to_hex(sec.sha256, 32u);

            if (opts.verify_all_sha256) {
                sum.sha256_checked = true;
                std::array<uint8_t, 32> actual{};
                if (!stream_sha256_range(pt.fp.get(), sec.file_offset, sec.byte_length, actual, err)) {
                    sum.sha256_ok = false;
                    all_sha_ok    = false;
                    report.errors.push_back(err);
                } else if (std::memcmp(actual.data(), sec.sha256, 32u) != 0) {
                    sum.sha256_ok = false;
                    all_sha_ok    = false;
                    report.errors.push_back(
                        "SHA-256 mismatch in part " + std::to_string(pi + 1u) +
                        " section " + std::to_string(s) +
                        ": header=" + sum.sha256_hex +
                        ", computed=" + bytes_to_hex(actual.data(), 32u));
                } else {
                    sum.sha256_ok = true;
                }
            }
            report.sections.push_back(std::move(sum));
        }
    }
    report.sha256_verified_all = opts.verify_all_sha256 && all_sha_ok;

    return finish();
}

} // namespace strata::nemochonk
