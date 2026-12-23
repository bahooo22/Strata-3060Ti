// pack: nemochonk_pack_verify_report.cuh - part 03 of the nemochonk_pack_verifier split. PackAuditReport json/human summary, NemoChonkPackVerifier::verify_file
// -----------------------------------------------------------------------------
std::string PackAuditReport::to_json() const {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{"
       << "\"ok\":" << (ok ? "true" : "false") << ","
       << "\"path\":\"" << json_escape(path) << "\","
       << "\"part_paths\":[";
    for (size_t i = 0u; i < part_paths.size(); ++i) {
        if (i > 0u) os << ",";
        os << "\"" << json_escape(part_paths[i]) << "\"";
    }
    os << "],"
       << "\"profile\":" << profile << ","
       << "\"profile_name\":\"" << json_escape(profile_name) << "\","
       << "\"arch\":\"" << json_escape(arch) << "\","
       << "\"vocab_size\":" << vocab_size << ","
       << "\"n_moe_layers\":" << n_moe_layers << ","
       << "\"n_experts\":" << n_experts << ","
       << "\"total_file_bytes\":" << total_file_bytes << ","
       << "\"part_count\":" << part_count << ","
       << "\"section5_checked\":" << (section5_checked ? "true" : "false") << ","
       << "\"section5_ok\":" << (section5_ok ? "true" : "false") << ","
       << "\"section5_vectors_checked\":" << section5_vectors_checked << ","
       << "\"section5_format\":\"" << json_escape(section5_format) << "\","
       << "\"section5_version\":" << section5_version << ","
       << "\"section5_records\":[";
    for (size_t i = 0u; i < section5_records.size(); ++i) {
        const auto& r = section5_records[i];
        if (i > 0u) os << ",";
        os << std::setprecision(9)
           << "{\"code\":\"" << json_escape(r.code) << "\",\"code_id\":" << static_cast<unsigned>(r.code_id)
           << ",\"n_elems\":" << r.n_elems << ",\"max_abs_err\":" << r.max_abs_err
           << ",\"max_rel_err\":" << r.max_rel_err << ",\"has_dots\":" << (r.has_dots ? "true" : "false")
           << ",\"dot_f32_ref\":" << r.dot_f32_ref << ",\"dot_f32_got\":" << r.dot_f32_got
           << ",\"dot_fwht_ref\":" << r.dot_fwht_ref << ",\"dot_fwht_got\":" << r.dot_fwht_got
           << ",\"ok\":" << (r.ok ? "true" : "false") << "}";
    }
    os << std::setprecision(3) << "],"
       << "\"sha256_verified_all\":" << (sha256_verified_all ? "true" : "false") << ","
       << "\"elapsed_ms\":" << elapsed_ms << ","
       << "\"codec_histogram\":{";
    {
        bool first = true;
        for (const auto& kv : codec_histogram) {
            if (!first) os << ",";
            first = false;
            os << "\"" << json_escape(kv.first) << "\":" << kv.second;
        }
    }
    os << "},\"sections\":[";
    for (size_t i = 0u; i < sections.size(); ++i) {
        if (i > 0u) os << ",";
        const auto& s = sections[i];
        os << "{"
           << "\"section_id\":" << s.section_id << ","
           << "\"part_index\":" << s.part_index << ","
           << "\"file_offset\":" << s.file_offset << ","
           << "\"byte_length\":" << s.byte_length << ","
           << "\"sha256_checked\":" << (s.sha256_checked ? "true" : "false") << ","
           << "\"sha256_ok\":" << (s.sha256_ok ? "true" : "false") << ","
           << "\"sha256\":\"" << json_escape(s.sha256_hex) << "\""
           << "}";
    }
    os << "],\"errors\":[";
    for (size_t i = 0u; i < errors.size(); ++i) {
        if (i > 0u) os << ",";
        os << "\"" << json_escape(errors[i]) << "\"";
    }
    os << "],\"warnings\":[";
    for (size_t i = 0u; i < warnings.size(); ++i) {
        if (i > 0u) os << ",";
        os << "\"" << json_escape(warnings[i]) << "\"";
    }
    os << "]}";
    return os.str();
}

std::string PackAuditReport::to_human_summary() const {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    os << "Strata NemoChonk Pack Audit: " << (ok ? "PASS" : "FAIL") << "\n"
       << "  Path            : " << path << "\n"
       << "  Profile         : " << profile << " (" << profile_name << ")\n"
       << "  Architecture    : " << (arch.empty() ? "<unknown>" : arch) << "\n"
       << "  Vocab Size      : " << vocab_size << "\n"
       << "  Parts / Bytes   : " << part_count << " part(s), " << total_file_bytes << " B ("
       << (static_cast<double>(total_file_bytes) / static_cast<double>(1024ull * 1024ull * 1024ull))
       << " GiB)\n"
       << "  Section 5 Check : "
       << (!section5_checked ? "SKIPPED (empty)" : (section5_ok ? "PASS" : "FAIL"))
       << " (" << section5_vectors_checked << " vectors"
       << (section5_format.empty() ? std::string() : (", " + section5_format + " v" + std::to_string(section5_version)))
       << ")\n";
    for (const auto& r : section5_records) {
        char line[320];
        if (r.has_dots) {
            std::snprintf(line, sizeof(line),
                          "    %-7s n=%u max_abs=%.3e max_rel=%.3e dot_f32 %.7f/%.7f dot_fwht128 %.7f/%.7f (got/stored)\n",
                          r.code.c_str(), r.n_elems, r.max_abs_err, r.max_rel_err, r.dot_f32_got, r.dot_f32_ref,
                          r.dot_fwht_got, r.dot_fwht_ref);
        } else {
            std::snprintf(line, sizeof(line), "    %-7s n=%u max_abs=%.3e\n", r.code.c_str(), r.n_elems, r.max_abs_err);
        }
        os << line;
    }
    os
       << "  SHA-256 Stream  : " << (sha256_verified_all ? "VERIFIED" : "SKIPPED (metadata mode)") << "\n"
       << "  Elapsed         : " << elapsed_ms << " ms\n";
    if (!codec_histogram.empty()) {
        os << "  Codec Mix       :";
        for (const auto& kv : codec_histogram) {
            os << " " << kv.first << "=" << kv.second;
        }
        os << "\n";
    }
    for (const auto& w : warnings) {
        os << "  [WARN] " << w << "\n";
    }
    for (const auto& e : errors) {
        os << "  [ERR ] " << e << "\n";
    }
    return os.str();
}

// -----------------------------------------------------------------------------
// NemoChonkPackVerifier::verify_file
// -----------------------------------------------------------------------------
PackAuditReport NemoChonkPackVerifier::verify_file(
    const std::string& path,
    bool               verify_all_sha256
) {
    PackAuditOptions opts{};
    opts.verify_all_sha256 = verify_all_sha256;
    return verify_file(path, opts);
}

PackAuditReport NemoChonkPackVerifier::verify_file(
    const std::string&      path,
    const PackAuditOptions& opts
) {
    const auto t0 = std::chrono::steady_clock::now();
    PackAuditReport report{};
    report.path = path;

    auto finish = [&]() -> PackAuditReport {
        const auto t1 = std::chrono::steady_clock::now();
        report.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        report.ok         = report.errors.empty();
        return report;
    };

    // 1. Validate Part 1 entrypoint header + 16 KiB file size / section alignment
    PartValidation p1;
    std::string err;
    if (!validate_part_header_16k(path, p1, err)) {
        report.errors.push_back(err);
        return finish();
    }

    report.profile      = p1.hdr.profile;
    report.profile_name = profile_name(p1.hdr.profile);

    // Fail-closed refusal on non-Part-1 shard entrypoints
    std::string mp_prefix;
    uint32_t    mp_num   = 0u;
    int         mp_width = 0;
    const bool  has_mp_suffix = parse_multipart_suffix(path, mp_prefix, mp_num, mp_width);

    if (p1.hdr.part_index > 1u || (p1.hdr.part_count > 1u && p1.hdr.part_index != 1u)) {
        report.errors.push_back(
            "Non-Part-1 shard entrypoint refused: '" + path + "' has part_index=" +
            std::to_string(p1.hdr.part_index) + " (part_count=" +
            std::to_string(p1.hdr.part_count) + "); open -01.strata instead");
        return finish();
    }
    if (p1.hdr.part_count <= 1u && has_mp_suffix && mp_num != 1u) {
        report.errors.push_back(
            "Non-Part-1 shard entrypoint refused: '" + path + "' carries suffix -" +
            std::to_string(mp_num) + ".strata");
        return finish();
    }

    // 2. Discover & validate multi-part shards
    std::vector<PartValidation> parts;
    parts.push_back(std::move(p1));
    if (parts[0].hdr.part_count > 1u) {
        const uint16_t n_parts = parts[0].hdr.part_count;
        if (!has_mp_suffix || mp_num != 1u) {
            report.errors.push_back(
                "Multi-part .strata file '" + path + "' has part_count=" +
                std::to_string(n_parts) + " without a -01.strata entrypoint filename");
            return finish();
        }
        if ((parts[0].hdr.flags & 0x100u) == 0u) {
            report.warnings.push_back(
                "Multi-part header flags lack bit 8 (0x100) on '" + path + "'");
        }
        for (uint16_t pi = 2u; pi <= n_parts; ++pi) {
            const std::string pk_path = format_part_path(mp_prefix, pi, mp_width);
            PartValidation pk;
            if (!validate_part_header_16k(pk_path, pk, err)) {
                report.errors.push_back(err);
                return finish();
            }
            if (pk.hdr.part_index != pi) {
                report.errors.push_back(
                    "Multi-part shard '" + pk_path + "' has part_index=" +
                    std::to_string(pk.hdr.part_index) + ", expected " + std::to_string(pi));
                return finish();
            }
            if (pk.hdr.part_count != n_parts) {
                report.errors.push_back(
                    "Multi-part shard '" + pk_path + "' has part_count=" +
                    std::to_string(pk.hdr.part_count) + ", expected " + std::to_string(n_parts));
                return finish();
            }
            if (pk.hdr.profile != parts[0].hdr.profile) {
                report.errors.push_back(
                    "Multi-part shard '" + pk_path + "' profile=" +
                    std::to_string(pk.hdr.profile) + " mismatches Part 1 profile=" +
                    std::to_string(parts[0].hdr.profile));
                return finish();
            }
            if (pk.hdr.tile_layout_id != parts[0].hdr.tile_layout_id) {
                report.errors.push_back(
                    "Multi-part shard '" + pk_path + "' tile_layout_id mismatches Part 1");
                return finish();
            }
            parts.push_back(std::move(pk));
        }

        // Cross-part companion_sha256 binding consistency check (Section 3/4 split)
        if (n_parts == 2u) {
            const auto& h1 = parts[0].hdr;
            const auto& h2 = parts[1].hdr;
            if (!is_all_zero(h1.companion_sha256, 32u) &&
                h1.sections[4].byte_length == 0ull && h2.sections[4].byte_length > 0ull) {
                const bool match_sec4 = std::memcmp(h1.companion_sha256, h2.sections[4].sha256, 32u) == 0;
                const bool match_comp = std::memcmp(h1.companion_sha256, h2.companion_sha256, 32u) == 0;
                if (!match_sec4 && !match_comp) {
                    report.errors.push_back(
                        "Multi-part Part 1 companion_sha256 does not match Part 2 Section 4 digest");
                }
            }
            if (!is_all_zero(h2.companion_sha256, 32u) &&
                h2.sections[3].byte_length == 0ull && h1.sections[3].byte_length > 0ull) {
                const bool match_sec3 = std::memcmp(h2.companion_sha256, h1.sections[3].sha256, 32u) == 0;
                const bool match_comp = std::memcmp(h2.companion_sha256, h1.companion_sha256, 32u) == 0;
                if (!match_sec3 && !match_comp) {
                    report.errors.push_back(
                        "Multi-part Part 2 companion_sha256 does not match Part 1 Section 3 digest");
                }
            }
        }
    }

    report.part_count = static_cast<uint32_t>(parts.size());
    for (const auto& pt : parts) {
        report.part_paths.push_back(pt.path);
        report.total_file_bytes += pt.file_size;
    }

    if (parts[0].hdr.sections[0].byte_length == 0ull) {
        report.errors.push_back("Missing Section 0 ZSTD manifest in '" + path + "'");
        return finish();
    }

    // Also verify Part 2..N Section 0 ZSTD manifests when present
    for (size_t pi = 1u; pi < parts.size(); ++pi) {
        const auto& s0 = parts[pi].hdr.sections[0];
        if (s0.byte_length == 0ull) {
            continue;
        }
        std::vector<uint8_t> raw0(static_cast<size_t>(s0.byte_length));
        if (!read_exact_at(parts[pi].fp.get(), s0.file_offset, raw0.data(), raw0.size(), err)) {
            report.errors.push_back(err);
            return finish();
        }
        std::string jtxt;
        if (!decompress_zstd_section0(raw0, jtxt, err)) {
            report.errors.push_back("Part " + std::to_string(pi + 1u) + " " + err);
            return finish();
        }
        try {
            const JsonValue jroot = JsonParser(jtxt.data(), jtxt.size()).parse();
            if (jroot.type != JsonValue::Obj) {
                report.errors.push_back("Part " + std::to_string(pi + 1u) + " Section 0 is not a JSON object");
                return finish();
            }
            std::string part_arch;
            if (!extract_manifest_arch(jroot, part_arch) ||
                find_arch_rule(parts[0].hdr.profile, part_arch) == nullptr) {
                report.errors.push_back(
                    "Part " + std::to_string(pi + 1u) + " Section 0 arch mismatch (got '" +
                    part_arch + "', expected '" + accepted_archs_for_profile(parts[0].hdr.profile) + "')");
            }
        } catch (const std::exception& ex) {
            report.errors.push_back("Part " + std::to_string(pi + 1u) + " " + ex.what());
            return finish();
        }
    }

    // 3. Open via NemoChonkPackReader in fast metadata_only mode
    NemoChonkPackReader reader;
    if (!reader.open(path, err, /*metadata_only=*/true)) {
        report.errors.push_back(err);
        return finish();
    }

    // 4. Strict Section-0 manifest JSON parse + arch + vocab_size sanity
    JsonValue manifest_root;
    try {
        manifest_root = JsonParser(reader.manifest_json().data(), reader.manifest_json().size()).parse();
    } catch (const std::exception& ex) {
        report.errors.push_back(ex.what());
        return finish();
    }
    if (manifest_root.type != JsonValue::Obj) {
        report.errors.push_back("Section 0 manifest is not a JSON object");
        return finish();
    }

    std::string manifest_arch;
    const ArchRule* rule = nullptr;
    if (!extract_manifest_arch(manifest_root, manifest_arch)) {
        report.errors.push_back("Section 0 manifest missing required 'architecture' / 'arch' field");
    } else {
        report.arch = manifest_arch;
        rule = find_arch_rule(report.profile, manifest_arch);
        if (rule == nullptr) {
            report.errors.push_back(
                "Architecture mismatch for profile " + std::to_string(report.profile) +
                " (" + report.profile_name + "): got '" + manifest_arch +
                "', expected '" + accepted_archs_for_profile(report.profile) + "'");
        }
    }
    const PackKind kind      = rule ? rule->kind : PackKind::Unknown;
    const bool     real_pack = rule != nullptr && rule->real;
    if (real_pack) {
        const JsonValue* fv = manifest_root.get("format_version");
        if (!fv || fv->type != JsonValue::Str) {
            report.errors.push_back("Real pack manifest missing 'format_version'");
        } else if (fv->s != "strata_v3.1_c1.2") {
            report.warnings.push_back("Manifest format_version '" + fv->s + "' (this verifier knows strata_v3.1_c1.2)");
        }
        // Manifest profile, when given, must agree with the header profile.
        if (const JsonValue* pv = manifest_root.get("profile")) {
            const bool says_vision = pv->type == JsonValue::Str && pv->s.find("VISION") != std::string::npos;
            const bool mismatch =
                (pv->type == JsonValue::Num && pv->as_u64() != report.profile) ||
                (pv->type == JsonValue::Str && says_vision != (report.profile == 3u));
            if (mismatch) {
                report.errors.push_back("Manifest profile does not match header profile " +
                                        std::to_string(report.profile));
            }
        }
    }

    // vocab_size: the `vocab_size` key (fixtures) or, on real packs, tok_embeddings / output rows.
    const JsonValue* vocab_v = find_manifest_key(manifest_root, "vocab_size");
    const TrunkTensorMeta* emb_m = reader.find_trunk_tensor("tok_embeddings.weight");
    const TrunkTensorMeta* out_m = reader.find_trunk_tensor("output.weight");
    if (vocab_v != nullptr) {
        if (vocab_v->type != JsonValue::Num || !vocab_v->is_int || vocab_v->i64 <= 0 || vocab_v->i64 > 16777216) {
            report.errors.push_back("Invalid manifest vocab_size (must be integer in 1..16777216)");
        } else {
            report.vocab_size = static_cast<uint32_t>(vocab_v->i64);
        }
    } else if (kind == PackKind::Core && (emb_m || out_m)) {
        const uint64_t ve = (emb_m && emb_m->shape.size() == 2u) ? emb_m->shape[0] : 0ull;
        const uint64_t vo = (out_m && out_m->shape.size() == 2u) ? out_m->shape[0] : 0ull;
        if ((emb_m && ve == 0u) || (out_m && vo == 0u) || (ve != 0u && vo != 0u && ve != vo) ||
            std::max(ve, vo) > 16777216ull) {
            report.errors.push_back("Vocab from tok_embeddings / output.weight rows is inconsistent (" +
                                    std::to_string(ve) + " / " + std::to_string(vo) + ")");
        } else {
            report.vocab_size = static_cast<uint32_t>(std::max(ve, vo));
        }
    } else if (kind == PackKind::Core) {
        report.errors.push_back("Core pack manifest has neither 'vocab_size' nor tok_embeddings / output.weight");
    } else if (report.profile == 4u) {
        const JsonValue* sv = find_manifest_key(manifest_root, "screen_vocab_size");
        if (!sv) {
            if (const JsonValue* d5_obj = manifest_root.get("dmtp5")) {
                sv = d5_obj->get("screen_vocab_size");
            }
        }
        if (sv && sv->type == JsonValue::Num && sv->is_int && sv->i64 > 0) {
            report.vocab_size = static_cast<uint32_t>(sv->i64);
        }
    }

    const ModelConfig& cfg = reader.config();
    const uint64_t sec1_len = reader.header().sections[1].byte_length;
    const uint64_t sec2_len = reader.header().sections[2].byte_length;
    const uint64_t sec4_len = reader.header().sections[4].byte_length;
    const uint64_t sec5_len = reader.header().sections[5].byte_length;

    // Validate trunk tensor & section 2 blob ranges when declared in manifest
    for (const auto& t : reader.trunk_tensors()) {
        if (t.bytes == 0ull || t.offset > sec1_len || t.bytes > (sec1_len - t.offset)) {
            report.errors.push_back(
                "Trunk tensor '" + t.name + "' out of Section 1 bounds (offset=" +
                std::to_string(t.offset) + ", bytes=" + std::to_string(t.bytes) +
                ", sec1_bytes=" + std::to_string(sec1_len) + ")");
            break;
        }
    }
    for (const auto& b : reader.section2_blobs()) {
        if (b.bytes == 0ull || b.offset > sec2_len || b.bytes > (sec2_len - b.offset)) {
            report.errors.push_back(
                "Section 2 blob '" + b.name + "' out of bounds (offset=" +
                std::to_string(b.offset) + ", bytes=" + std::to_string(b.bytes) +
                ", sec2_bytes=" + std::to_string(sec2_len) + ")");
            break;
        }
    }

    // Byte length must match shape x codec; offsets 256 B aligned; no two tensors overlap.
    // (Only for codecs with a fixed size law; unknown format strings are reported.)
    auto check_layout = [&](const char* what, const std::string& name, uint64_t off, uint64_t bytes,
                            uint32_t rows, uint32_t cols, uint8_t code) -> bool {
        if (code == CODEC_NONE) {
            report.errors.push_back(std::string(what) + " '" + name + "' has an unknown format / dtype");
            return false;
        }
        const uint64_t n = static_cast<uint64_t>(rows) * cols;
        const bool sb_codec = code != CODEC_MXFP4 && code < CODEC_BF16;
        if (n == 0u || (sb_codec && (n % kSuperblockWeights) != 0u) ||
            (code == CODEC_MXFP4 && (cols % kMxfp4BlockWeights) != 0u)) {
            report.errors.push_back(std::string(what) + " '" + name + "' shape does not fit codec " + codec_name(code));
            return false;
        }
        const uint64_t want = encoded_matrix_bytes(rows, cols, code);
        if (bytes != want) {
            report.errors.push_back(std::string(what) + " '" + name + "' bytes=" + std::to_string(bytes) +
                                    " != " + std::to_string(want) + " for shape [" + std::to_string(rows) +
                                    ", " + std::to_string(cols) + "] " + codec_name(code));
            return false;
        }
        if ((off % kTensorAlignBytes) != 0u) {
            report.errors.push_back(std::string(what) + " '" + name + "' offset " + std::to_string(off) +
                                    " is not 256 B aligned");
            return false;
        }
        return true;
    };
    if (real_pack) {
        struct Span { uint64_t off, end; const std::string* name; };
        std::vector<Span> spans;
        for (const auto& t : reader.trunk_tensors()) {
            if (!check_layout("Trunk tensor", t.name, t.offset, t.bytes, t.rows, t.cols, t.code_id)) break;
            spans.push_back(Span{t.offset, t.offset + t.bytes, &t.name});
        }
        std::sort(spans.begin(), spans.end(), [](const Span& a, const Span& b) { return a.off < b.off; });
        for (size_t i = 1u; i < spans.size(); ++i) {
            if (spans[i].off < spans[i - 1u].end) {
                report.errors.push_back("Trunk tensors '" + *spans[i - 1u].name + "' and '" + *spans[i].name + "' overlap");
                break;
            }
        }
        for (const auto& b : reader.section2_blobs()) {
            if (!check_layout("Section 2 blob", b.name, b.offset, b.bytes, b.rows, b.cols, b.code_id)) break;
        }
    }

    // 5. Profile-Specific Deep Validation
    if (kind == PackKind::Core || (kind == PackKind::Drafter && real_pack)) {
        // Core pack (`TieredCore` / `UnifiedCore`), and the real DMTP5 pack, which carries one
        // 512-expert MoE layer (`mtp_layers.0`) in the same Section 3/4 layout.
        if (sec1_len == 0ull) {
            report.errors.push_back("Core pack missing non-empty Section 1 trunk arena");
        }

        report.n_moe_layers = cfg.n_moe_layers;
        report.n_experts    = cfg.n_experts;

        if (cfg.n_moe_layers == 0u || cfg.n_experts == 0u) {
            report.errors.push_back("Core pack manifest has zero n_moe_layers or n_experts");
        } else {
            const uint64_t expected_experts =
                static_cast<uint64_t>(cfg.n_moe_layers) * static_cast<uint64_t>(cfg.n_experts);
            const auto& exps = reader.experts();
            if (exps.size() != expected_experts) {
                report.errors.push_back(
                    "Expert directory entry count mismatch: got " + std::to_string(exps.size()) +
                    ", expected " + std::to_string(expected_experts));
            }
            if (sec4_len == 0ull) {
                report.errors.push_back("Core pack has empty Section 4 expert slab arena");
            }

            struct SlabRange {
                uint64_t off;
                uint64_t end;
                size_t   idx;
            };
            std::vector<SlabRange> slabs;
            slabs.reserve(exps.size());

            for (size_t i = 0u; i < exps.size(); ++i) {
                const StrataExpertEntryV11& e = exps[i];
                if (e.expert_id >= cfg.n_experts) {
                    report.errors.push_back(
                        "Expert entry " + std::to_string(i) + " has out-of-range expert_id=" +
                        std::to_string(e.expert_id) + " (n_experts=" + std::to_string(cfg.n_experts) + ")");
                    break;
                }
                if ((e.body_offset % kPageAlignBytes) != 0ull ||
                    e.body_bytes == 0u || (e.body_bytes % kPageAlignBytes) != 0u) {
                    report.errors.push_back(
                        "Expert entry " + std::to_string(i) + " slab is not 16 KiB aligned (offset=" +
                        std::to_string(e.body_offset) + ", bytes=" + std::to_string(e.body_bytes) + ")");
                    break;
                }
                if (e.w2_offset == 0u || (e.w2_offset % kTensorAlignBytes) != 0u || e.w2_offset >= e.body_bytes) {
                    report.errors.push_back(
                        "Expert entry " + std::to_string(i) + " has invalid 256 B w2_offset=" +
                        std::to_string(e.w2_offset) + " (body_bytes=" + std::to_string(e.body_bytes) + ")");
                    break;
                }
                if (e.body_offset > sec4_len || e.body_bytes > (sec4_len - e.body_offset)) {
                    report.errors.push_back(
                        "Expert entry " + std::to_string(i) + " slab exceeds Section 4 bounds");
                    break;
                }
                if (!is_valid_expert_codec(e.w1_code_id) || !is_valid_expert_codec(e.w2_code_id)) {
                    report.errors.push_back(
                        "Expert entry " + std::to_string(i) + " has invalid codec id (w1=" +
                        std::to_string(e.w1_code_id) + ", w2=" + std::to_string(e.w2_code_id) + ")");
                    break;
                }

                if (reader.expert_aux_is_byte_lengths()) {
                    // Real packs: aux0 = w1 bytes (== w2_offset), aux1 = w2 bytes; slab = w1 | w2,
                    // padded to 16 KiB. w1 is [expert_hidden, latent], w2 is [latent, expert_hidden].
                    const uint64_t w1_b = encoded_matrix_bytes(cfg.expert_hidden_dim, cfg.latent_dim, e.w1_code_id);
                    const uint64_t w2_b = encoded_matrix_bytes(cfg.latent_dim, cfg.expert_hidden_dim, e.w2_code_id);
                    if (e.aux0 != w1_b || e.aux1 != w2_b ||
                        e.body_bytes != align_16k(static_cast<uint64_t>(e.w2_offset) + e.aux1)) {
                        report.errors.push_back(
                            "Expert entry " + std::to_string(i) + " (" + codec_name(e.w1_code_id) + ", " +
                            codec_name(e.w2_code_id) + ") w1/w2 bytes " + std::to_string(e.aux0) + "/" +
                            std::to_string(e.aux1) + " body " + std::to_string(e.body_bytes) +
                            " do not match codec sizes " + std::to_string(w1_b) + "/" + std::to_string(w2_b));
                        break;
                    }
                } else {
                    const float p_hit = e.empirical_p_hit();
                    if (!std::isfinite(p_hit) || p_hit < 0.0f || p_hit > 1.0f) {
                        report.errors.push_back(
                            "Expert entry " + std::to_string(i) + " has invalid STRP aux1 p_hit=" +
                            std::to_string(p_hit) + " (expected in [0, 1])");
                        break;
                    }
                }
                if (real_pack && e.expert_id != (i % cfg.n_experts)) {
                    report.errors.push_back(
                        "Expert entry " + std::to_string(i) + " has expert_id=" + std::to_string(e.expert_id) +
                        " (expected entry index moe_slot * n_experts + expert_id)");
                    break;
                }

                report.codec_histogram[codec_name(e.w1_code_id)] += 1ull;
                report.codec_histogram[codec_name(e.w2_code_id)] += 1ull;
                slabs.push_back(SlabRange{e.body_offset, e.body_offset + e.body_bytes, i});
            }

            std::sort(slabs.begin(), slabs.end(), [](const SlabRange& a, const SlabRange& b) {
                return a.off < b.off;
            });
            for (size_t i = 1u; i < slabs.size(); ++i) {
                if (slabs[i].off < slabs[i - 1u].end) {
                    report.errors.push_back(
                        "Section 4 expert slabs overlap between directory entries " +
                        std::to_string(slabs[i - 1u].idx) + " and " + std::to_string(slabs[i].idx));
                    break;
                }
            }

            // Validate vram_load_order if present
            if (!reader.vram_load_order().empty()) {
                const auto& ord = reader.vram_load_order();
                if (ord.size() != exps.size()) {
                    report.errors.push_back("Section 3 vram_load_order length mismatches expert count");
                } else {
                    std::vector<uint8_t> seen(ord.size(), 0u);
                    for (size_t i = 0u; i < ord.size(); ++i) {
                        if (ord[i] >= ord.size() || seen[ord[i]] != 0u) {
                            report.errors.push_back("Section 3 vram_load_order contains invalid or duplicate index");
                            break;
                        }
                        seen[ord[i]] = 1u;
                    }
                }
            }

            // Validate STRP payload in Section 1 (`sq.expert_profile_strp`) or Section 2 (`strp_prior_f32`)
