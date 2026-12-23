// pack: nemochonk_file_reader.cuh - part 03 of the nemochonk_file split. NemoChonkPackReader: open/close, section reads
// -----------------------------------------------------------------------------
NemoChonkPackReader::NemoChonkPackReader() = default;
NemoChonkPackReader::NemoChonkPackReader(NemoChonkPackReader&&) noexcept = default;
NemoChonkPackReader& NemoChonkPackReader::operator=(NemoChonkPackReader&&) noexcept = default;

NemoChonkPackReader::~NemoChonkPackReader() {
    close();
}

void NemoChonkPackReader::close() noexcept {
    parts_.clear();
    part_paths_.clear();
    for (auto& sl : section_slices_) {
        sl.clear();
    }
    header_ = StrataFileHeaderV12{};
    cfg_ = ModelConfig{};
    manifest_json_.clear();
    trunk_tensors_.clear();
    trunk_index_.clear();
    trunk_alias_index_.clear();
    expert_p_hit_.clear();
    expert_aux_bytes_ = false;
    section2_blobs_.clear();
    section2_index_.clear();
    experts_.clear();
    vram_load_order_.clear();
    strp_records_.clear();
    fill_canonical_e8p_table(e8p_table_);
}

bool NemoChonkPackReader::open(const std::string& path, std::string& err, bool metadata_only) {
    close();

    auto open_part = [&](const std::string& p_path, std::unique_ptr<PartFile>& out) -> bool {
        auto pf = std::make_unique<PartFile>();
        pf->fp = std::fopen(p_path.c_str(), "rb");
        if (!pf->fp) {
            err = "Failed to open .strata file '" + p_path + "': " + std::strerror(errno);
            return false;
        }
        pf->file_size = query_file_size(pf->fp);
        if (pf->file_size < sizeof(StrataFileHeaderV12)) {
            err = "Truncated .strata file '" + p_path + "' (size " +
                  std::to_string(pf->file_size) + " < 16384 B header)";
            return false;
        }
        if (!read_part_exact(pf->fp, pf->io_mu, 0ull, &pf->hdr, sizeof(StrataFileHeaderV12), err)) {
            return false;
        }
        if (!validate_header_frame(pf->hdr, pf->file_size, p_path, err)) {
            return false;
        }
        out = std::move(pf);
        return true;
    };

    std::unique_ptr<PartFile> p1;
    if (!open_part(path, p1)) {
        close();
        return false;
    }

    // Fail-closed multi-part Part 1 check
    if (p1->hdr.part_index > 1u || (p1->hdr.part_count > 1u && p1->hdr.part_index != 1u)) {
        err = "Cannot open '" + path + "': part_index=" + std::to_string(p1->hdr.part_index) +
              " is not part 1 (open -01.strata instead)";
        close();
        return false;
    }

    std::string mp_prefix;
    uint32_t    mp_num   = 0;
    int         mp_width = 0;
    const bool  has_mp_name = parse_multipart_suffix(path, mp_prefix, mp_num, mp_width);

    if (p1->hdr.part_count > 1u) {
        if (!has_mp_name || mp_num != 1u) {
            err = "Multi-part .strata file '" + path + "' has part_count=" +
                  std::to_string(p1->hdr.part_count) + " but is not part 1 (-01.strata)";
            close();
            return false;
        }
        const uint16_t n_parts = p1->hdr.part_count;
        parts_.push_back(std::move(p1));
        part_paths_.push_back(path);

        for (uint16_t pi = 2u; pi <= n_parts; ++pi) {
            const std::string p_path = format_part_path(mp_prefix, pi, mp_width);
            std::unique_ptr<PartFile> pk;
            if (!open_part(p_path, pk)) {
                close();
                return false;
            }
            if (pk->hdr.part_index != pi) {
                err = "Multi-part shard '" + p_path + "' has part_index=" +
                      std::to_string(pk->hdr.part_index) + ", expected " + std::to_string(pi);
                close();
                return false;
            }
            if (pk->hdr.part_count != n_parts) {
                err = "Multi-part shard '" + p_path + "' has part_count=" +
                      std::to_string(pk->hdr.part_count) + ", expected " + std::to_string(n_parts);
                close();
                return false;
            }
            parts_.push_back(std::move(pk));
            part_paths_.push_back(p_path);
        }
    } else {
        if (has_mp_name && mp_num != 1u) {
            err = "File '" + path + "' has multi-part suffix -" + std::to_string(mp_num) +
                  ".strata and is not part 1";
            close();
            return false;
        }
        parts_.push_back(std::move(p1));
        part_paths_.push_back(path);
    }

    // Build unified section slice routing table from all parts
    header_ = parts_[0]->hdr;
    for (uint32_t s = 0; s < 6u; ++s) {
        header_.sections[s].file_offset = 0ull;
        header_.sections[s].byte_length = 0ull;
        header_.sections[s].section_id  = s;
        header_.sections[s].flags       = 0u;
    }
    for (size_t pi = 0; pi < parts_.size(); ++pi) {
        const StrataFileHeaderV12& ph = parts_[pi]->hdr;
        for (uint32_t s = 0; s < 6u; ++s) {
            const StrataSectionEntryV12& sec = ph.sections[s];
            if (sec.byte_length == 0ull) {
                continue;
            }
            SectionSlice sl{};
            sl.part_idx       = pi;
            sl.file_offset    = sec.file_offset;
            sl.logical_offset = header_.sections[s].byte_length;
            sl.byte_length    = sec.byte_length;
            section_slices_[s].push_back(sl);

            if (section_slices_[s].size() == 1u) {
                header_.sections[s] = sec;
            } else {
                header_.sections[s].byte_length += sec.byte_length;
                header_.sections[s].flags |= sec.flags;
            }
        }
    }

    // Section 0: ZSTD manifest decompression & metadata extraction
    if (header_.sections[0].byte_length == 0ull) {
        err = "Missing Section 0 manifest in '" + path + "'";
        close();
        return false;
    }
    std::vector<uint8_t> s0_raw;
    if (!read_section(0u, s0_raw, err)) {
        close();
        return false;
    }
    if (!decompress_section0_zstd(s0_raw, manifest_json_, err)) {
        close();
        return false;
    }

    bool explicit_moe_counts = false;
    if (!extract_manifest_data(
            manifest_json_,
            cfg_,
            trunk_tensors_,
            trunk_index_,
            section2_blobs_,
            section2_index_,
            explicit_moe_counts,
            err)) {
        close();
        return false;
    }
    build_trunk_aliases(trunk_tensors_, trunk_index_, cfg_, trunk_alias_index_);

    // Section 3: Expert directory (+ optional vram_load_order)
    if (header_.sections[3].byte_length > 0ull) {
        std::vector<uint8_t> s3_raw;
        if (!read_section(3u, s3_raw, err)) {
            close();
            return false;
        }
        const uint64_t s3_len = s3_raw.size();
        const bool flag_order = (header_.sections[3].flags & 1u) != 0u;
        const uint64_t manifest_n = explicit_moe_counts
            ? (static_cast<uint64_t>(cfg_.n_moe_layers) * cfg_.n_experts)
            : 0ull;

        size_t n_entries = 0;
        bool   has_order = false;
        if (manifest_n > 0ull) {
            const uint64_t need_order = manifest_n * (sizeof(StrataExpertEntryV11) + sizeof(uint16_t));
            const uint64_t need_plain = manifest_n * sizeof(StrataExpertEntryV11);
            if (flag_order && s3_len >= need_order && (s3_len - need_order) < kPageAlignBytes) {
                n_entries = static_cast<size_t>(manifest_n);
                has_order = true;
            } else if (s3_len >= need_plain && (s3_len - need_plain) < kPageAlignBytes) {
                n_entries = static_cast<size_t>(manifest_n);
                has_order = false;
            } else {
                err = "Section 3 size (" + std::to_string(s3_len) +
                      " B) does not match manifest expert count (" + std::to_string(manifest_n) + ")";
                close();
                return false;
            }
        } else {
            if (flag_order && (s3_len % 34ull) == 0ull) {
                n_entries = static_cast<size_t>(s3_len / 34ull);
                has_order = true;
            } else {
                n_entries = static_cast<size_t>(s3_len / sizeof(StrataExpertEntryV11));
                static constexpr uint8_t kZeroEntry[sizeof(StrataExpertEntryV11)] = {};
                while (n_entries > 0u &&
                       std::memcmp(
                           s3_raw.data() + (n_entries - 1u) * sizeof(StrataExpertEntryV11),
                           kZeroEntry,
                           sizeof(kZeroEntry)) == 0) {
                    --n_entries;
                }
                if (flag_order && n_entries > 0u) {
                    const uint64_t min_order_bytes = static_cast<uint64_t>(n_entries) * 34ull;
                    if (s3_len >= min_order_bytes && (s3_len - min_order_bytes) < kPageAlignBytes) {
                        has_order = true;
                    }
                }
            }
        }

        experts_.resize(n_entries);
        if (n_entries > 0u) {
            std::memcpy(experts_.data(), s3_raw.data(), n_entries * sizeof(StrataExpertEntryV11));
        }
        // The real packs set flags=1 on every section without writing an order; an all-zero
        // tail is the 16 KiB padding, not a vram_load_order.
        if (has_order && n_entries > 0u) {
            const uint8_t* ord = s3_raw.data() + n_entries * sizeof(StrataExpertEntryV11);
            const size_t   ord_bytes = n_entries * sizeof(uint16_t);
            if (std::all_of(ord, ord + ord_bytes, [](uint8_t b) { return b == 0u; })) {
                has_order = false;
            }
        }
        if (has_order && n_entries > 0u) {
            vram_load_order_.resize(n_entries);
            std::memcpy(
                vram_load_order_.data(),
                s3_raw.data() + n_entries * sizeof(StrataExpertEntryV11),
                n_entries * sizeof(uint16_t));
        }
    }

    // Real packs store the w1/w2 encoded byte lengths in aux0/aux1 (aux0 == w2_offset); the
    // synthetic fixtures store a layer id and a float p_hit there.
    if (!experts_.empty()) {
        expert_aux_bytes_ = std::all_of(experts_.begin(), experts_.end(), [](const StrataExpertEntryV11& e) {
            return e.aux0 == e.w2_offset && e.aux1 != 0u;
        });
        expert_p_hit_.assign(experts_.size(), 0.0f);
        const uint64_t need = static_cast<uint64_t>(experts_.size()) * sizeof(float);
        const Section2BlobMeta* prior = find_section2_blob("strp_prior_f32");
        const bool dmtp5_raw_prior =
            prior == nullptr && section2_blobs_.empty() &&
            cfg_.arch.size() > 6u && cfg_.arch.compare(cfg_.arch.size() - 6u, 6u, "_dmtp5") == 0 &&
            header_.sections[2].byte_length >= need;
        if (prior != nullptr && prior->bytes == need) {
            std::string tmp_err;
            if (!read_section_range(2u, prior->offset, expert_p_hit_.data(), static_cast<size_t>(need), tmp_err)) {
                err = tmp_err;
                close();
                return false;
            }
        } else if (dmtp5_raw_prior) {
            // Real DMTP5 pack: Section 2 is a bare float32[512] MTP routing prior (no layout key).
            std::string tmp_err;
            if (!read_section_range(2u, 0ull, expert_p_hit_.data(), static_cast<size_t>(need), tmp_err)) {
                err = tmp_err;
                close();
                return false;
            }
        } else if (!expert_aux_bytes_) {
            for (size_t i = 0; i < experts_.size(); ++i) {
                expert_p_hit_[i] = experts_[i].empirical_p_hit();
            }
        }
    }

    // When `metadata_only == true`, skip reading Section 1 and Section 4 payloads
    if (!metadata_only) {
        if (const TrunkTensorMeta* e8p_meta = find_trunk_tensor("sq.e8p_tables")) {
            if (e8p_meta->bytes == 2048ull) {
                std::string tmp_err;
                if (!read_trunk_tensor_bytes("sq.e8p_tables", e8p_table_, sizeof(e8p_table_), tmp_err)) {
                    err = tmp_err;
                    close();
                    return false;
                }
            }
        }

        if (const TrunkTensorMeta* strp_meta = find_trunk_tensor("sq.expert_profile_strp");
            strp_meta != nullptr && strp_meta->bytes >= 8ull) {
            std::vector<uint8_t> strp_raw;
            if (!read_trunk_tensor_bytes("sq.expert_profile_strp", strp_raw, err)) {
                close();
                return false;
            }
            if (strp_raw.size() >= 8u && std::memcmp(strp_raw.data(), "STRP", 4) == 0) {
                uint32_t cnt = 0;
                std::memcpy(&cnt, strp_raw.data() + 4, sizeof(uint32_t));
                const size_t need = 8u + static_cast<size_t>(cnt) * sizeof(StrpProfileRecord);
                if (strp_raw.size() < need) {
                    err = "Truncated sq.expert_profile_strp blob";
                    close();
                    return false;
                }
                strp_records_.resize(cnt);
                if (cnt > 0u) {
                    std::memcpy(
                        strp_records_.data(),
                        strp_raw.data() + 8u,
                        static_cast<size_t>(cnt) * sizeof(StrpProfileRecord));
                }
            }
        } else if (const Section2BlobMeta* prior_meta = find_section2_blob("strp_prior_f32")) {
            if (prior_meta->bytes == static_cast<uint64_t>(experts_.size()) * sizeof(float) &&
                !experts_.empty()) {
                std::vector<uint8_t> prior_raw;
                std::string tmp_err;
                if (read_section2_blob("strp_prior_f32", prior_raw, tmp_err)) {
                    strp_records_.resize(experts_.size());
                    const uint32_t n_exp_layer = std::max(1u, cfg_.n_experts);
                    for (size_t i = 0; i < experts_.size(); ++i) {
                        float ph = 0.0f;
                        std::memcpy(&ph, prior_raw.data() + i * sizeof(float), sizeof(float));
                        StrpProfileRecord rec{};
                        rec.moe_slot   = static_cast<uint16_t>(i / n_exp_layer);
                        rec.expert_id  = experts_[i].expert_id;
                        rec.p_hit      = ph;
                        rec.gate_mass  = ph;
                        rec.slab_bytes = experts_[i].body_bytes;
                        strp_records_[i] = rec;
                    }
                }
            }
        }
    }

    return true;
}

bool NemoChonkPackReader::read_section_range(
    uint32_t     section_id,
    uint64_t     rel_offset,
    void*        dst,
    size_t       bytes,
    std::string& err
) const {
    if (!is_open()) {
        err = "Reader is not open";
        return false;
    }
    if (section_id >= 6u) {
        err = "Invalid section_id=" + std::to_string(section_id);
        return false;
    }
    if (bytes == 0u) {
        return true;
    }
    if (!dst) {
        err = "Null destination buffer";
        return false;
    }
    const uint64_t sec_total = header_.sections[section_id].byte_length;
    if (rel_offset > sec_total || static_cast<uint64_t>(bytes) > sec_total - rel_offset) {
        err = "Read past end of section " + std::to_string(section_id) +
              " (offset=" + std::to_string(rel_offset) + ", bytes=" + std::to_string(bytes) +
              ", section_bytes=" + std::to_string(sec_total) + ")";
        return false;
    }

    uint8_t* out = static_cast<uint8_t*>(dst);
    uint64_t cur = rel_offset;
    size_t   rem = bytes;

    for (const SectionSlice& sl : section_slices_[section_id]) {
        const uint64_t sl_end = sl.logical_offset + sl.byte_length;
        if (cur >= sl_end) {
            continue;
        }
        if (cur < sl.logical_offset) {
            err = "Section " + std::to_string(section_id) + " has internal slice gap";
            return false;
        }
        const uint64_t in_slice_off = cur - sl.logical_offset;
        const size_t   avail        = static_cast<size_t>(sl.byte_length - in_slice_off);
        const size_t   take         = std::min(rem, avail);

        const PartFile& pf = *parts_[sl.part_idx];
        if (!read_part_exact(pf.fp, pf.io_mu, sl.file_offset + in_slice_off, out, take, err)) {
            return false;
        }
        out += take;
        cur += take;
        rem -= take;
        if (rem == 0u) {
            return true;
        }
    }

    err = "Incomplete multi-part read in section " + std::to_string(section_id);
    return false;
}

bool NemoChonkPackReader::read_section(
    uint32_t              section_id,
    std::vector<uint8_t>& out,
    std::string&          err
) const {
    if (section_id >= 6u) {
        err = "Invalid section_id=" + std::to_string(section_id);
        return false;
    }
    const uint64_t len = header_.sections[section_id].byte_length;
    out.resize(static_cast<size_t>(len));
    if (len == 0ull) {
        return true;
    }
    return read_section_range(section_id, 0ull, out.data(), out.size(), err);
}

const TrunkTensorMeta* NemoChonkPackReader::find_trunk_tensor(const std::string& name) const noexcept {
    const auto it = trunk_index_.find(name);
    if (it != trunk_index_.end()) {
        return &trunk_tensors_[it->second];
    }
    const auto ia = trunk_alias_index_.find(name);
    if (ia != trunk_alias_index_.end()) {
        return &trunk_tensors_[ia->second];
    }
    return nullptr;
}

const Section2BlobMeta* NemoChonkPackReader::find_section2_blob(const std::string& name) const noexcept {
    const auto it = section2_index_.find(name);
    if (it == section2_index_.end()) {
        return nullptr;
    }
    return &section2_blobs_[it->second];
}

bool NemoChonkPackReader::read_trunk_tensor_bytes(
    const std::string& name,
    void*              dst,
    size_t             max_bytes,
    std::string&       err
) const {
    const TrunkTensorMeta* m = find_trunk_tensor(name);
    if (!m) {
        err = "Trunk tensor not found in manifest: " + name;
        return false;
    }
    if (m->bytes > max_bytes) {
        err = "Destination buffer too small for trunk tensor '" + name + "' (" +
              std::to_string(max_bytes) + " < " + std::to_string(m->bytes) + ")";
        return false;
    }
    return read_section_range(1u, m->offset, dst, static_cast<size_t>(m->bytes), err);
}

bool NemoChonkPackReader::read_trunk_tensor_bytes(
    const std::string&    name,
    std::vector<uint8_t>& out,
    std::string&          err
) const {
    const TrunkTensorMeta* m = find_trunk_tensor(name);
    if (!m) {
        err = "Trunk tensor not found in manifest: " + name;
        return false;
    }
    out.resize(static_cast<size_t>(m->bytes));
    return read_section_range(1u, m->offset, out.data(), out.size(), err);
}

bool NemoChonkPackReader::read_section2_blob(
    const std::string& name,
    void*              dst,
    size_t             max_bytes,
    std::string&       err
) const {
    const Section2BlobMeta* m = find_section2_blob(name);
    if (!m) {
        err = "Section 2 blob not found in manifest: " + name;
        return false;
    }
    if (m->bytes > max_bytes) {
        err = "Destination buffer too small for section 2 blob '" + name + "' (" +
              std::to_string(max_bytes) + " < " + std::to_string(m->bytes) + ")";
        return false;
    }
    return read_section_range(2u, m->offset, dst, static_cast<size_t>(m->bytes), err);
}

bool NemoChonkPackReader::read_section2_blob(
    const std::string&    name,
    std::vector<uint8_t>& out,
    std::string&          err
) const {
    const Section2BlobMeta* m = find_section2_blob(name);
    if (!m) {
        err = "Section 2 blob not found in manifest: " + name;
        return false;
    }
    out.resize(static_cast<size_t>(m->bytes));
    return read_section_range(2u, m->offset, out.data(), out.size(), err);
}

const StrataExpertEntryV11* NemoChonkPackReader::find_expert(
    uint32_t moe_slot,
    uint32_t expert_id
) const noexcept {
    if (moe_slot >= cfg_.n_moe_layers || expert_id >= cfg_.n_experts) {
        return nullptr;
    }
    const size_t idx = static_cast<size_t>(moe_slot) * cfg_.n_experts + expert_id;
    if (idx >= experts_.size()) {
        return nullptr;
    }
    return &experts_[idx];
}

bool NemoChonkPackReader::read_expert_slab(
    uint32_t     moe_slot,
    uint32_t     expert_id,
    void*        dst,
    size_t       max_bytes,
    std::string& err
) const {
    const StrataExpertEntryV11* e = find_expert(moe_slot, expert_id);
    if (!e) {
        err = "Expert out of bounds (moe_slot=" + std::to_string(moe_slot) +
              ", expert_id=" + std::to_string(expert_id) + ")";
        return false;
    }
    if ((e->body_offset % kPageAlignBytes) != 0ull || (e->body_bytes % kPageAlignBytes) != 0u) {
        err = "Expert slab (moe_slot=" + std::to_string(moe_slot) +
              ", expert_id=" + std::to_string(expert_id) + ") is not 16 KiB page-aligned";
        return false;
    }
    if (max_bytes < e->body_bytes) {
        err = "Destination buffer too small for expert slab (" + std::to_string(max_bytes) +
              " < " + std::to_string(e->body_bytes) + ")";
        return false;
    }
    return read_section_range(4u, e->body_offset, dst, e->body_bytes, err);
}

namespace {

// Real-pack Section 5 (packer `build_selfcheck_section_v31`, version 31; Vision uses 11):
//   [u32 json_len][JSON {"version","seed","x_offset","records":[{"code","code_id","sb_bytes",
//   "n_elems","enc_offset","enc_bytes","dec_f16_offset","dot_f32","dot_fwht128"}]}][blob]
// with all offsets relative to the blob start (4 + json_len). The blob holds each record's
// encoded bytes, its decoded fp16 reference, and one float32 test vector x at x_offset.
bool verify_section5_json(
    const std::vector<uint8_t>& s5,
    const uint8_t               tab[256][8],
    std::string&                err,
    Section5CheckReport*        report
) {
    if (s5.size() < 4u) {
        err = "Section 5 self-check is truncated (< 4 B)";
        return false;
    }
    uint32_t json_len = 0;
    std::memcpy(&json_len, s5.data(), sizeof(uint32_t));
    if (json_len == 0u || static_cast<uint64_t>(json_len) + 4u > s5.size() || s5[4] != '{') {
        err = "Invalid Section 5: neither STCHK31\\0 binary header nor u32 json_len + JSON object "
              "(json_len=" + std::to_string(json_len) + ", section bytes=" + std::to_string(s5.size()) + ")";
        return false;
    }
    JsonValue root;
    try {
        root = JsonParser(reinterpret_cast<const char*>(s5.data()) + 4, json_len).parse();
    } catch (const std::exception& ex) {
        err = std::string("Section 5 JSON: ") + ex.what();
        return false;
    }
    const JsonValue* ver  = root.get("version");
    const JsonValue* xoff = root.get("x_offset");
    const JsonValue* recs = root.get("records");
    if (root.type != JsonValue::Obj || !ver || !xoff || !recs || recs->type != JsonValue::Arr) {
        err = "Section 5 JSON lacks version / x_offset / records";
        return false;
