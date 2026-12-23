// gguf: gguf.hpp - Multi-shard GGUF v2/v3 reader & K-quant geometry/dequant helpers.
// engine/src/nemochonk/nc_gguf.hpp - Multi-shard GGUF v2/v3 reader & K-quant geometry/dequant helpers.
// Own multi-shard GGUF reader, no external library dependency. Thread-safe POSIX pread() / portable fallback.
#pragma once
#include "gguf_qtypes.cuh"
                    shards.push_back(std::move(sp));
                }
            } else {
                shards.push_back(seed_file);
            }
        }

        shard_paths_ = std::move(shards);
        shard_sizes_.assign(shard_paths_.size(), 0);
        fds_.assign(shard_paths_.size(), -1);
        for (size_t si = 0; si < shard_paths_.size(); ++si) {
            if (!parse_shard((int)si, shard_paths_[si], err)) {
                close();
                return false;
            }
#ifndef _WIN32
            int fd = ::open(shard_paths_[si].c_str(), O_RDONLY);
            if (fd < 0) {
                err = "failed to open GGUF shard for pread: " + shard_paths_[si];
                close();
                return false;
            }
            fds_[si] = fd;
#endif
        }
        return true;
    }

    bool has(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }
    const GgufTensorInfo* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    const GgufMetaVal* get_meta(const std::string& key) const {
        auto it = meta_.find(key);
        return it == meta_.end() ? nullptr : &it->second;
    }
    const std::unordered_map<std::string, GgufTensorInfo>& tensors() const { return tensors_; }
    const std::vector<std::string>& shard_paths() const { return shard_paths_; }

    // Thread-safe exact byte read from any tensor (or sub-slice at byte_off)
    bool read_slice(const std::string& name, uint64_t byte_off, void* dst, size_t nbytes, std::string& err) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) { err = "missing GGUF tensor: " + name; return false; }
        const auto& ti = it->second;
        if (byte_off > ti.nbytes || (uint64_t)nbytes > ti.nbytes - byte_off) {
            err = "GGUF read_slice out of bounds for " + name;
            return false;
        }
        if (ti.file_offset > UINT64_MAX - byte_off) {
            err = "GGUF read_slice offset overflow for " + name;
            return false;
        }
        return read_raw(ti.shard_idx, ti.file_offset + byte_off, dst, nbytes, err);
    }

    bool read_tensor(const std::string& name, void* dst, size_t nbytes, std::string& err) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) { err = "missing GGUF tensor: " + name; return false; }
        const auto& ti = it->second;
        if (nbytes != ti.nbytes) {
            err = "GGUF tensor byte-size mismatch for " + name + ": expected " +
                  std::to_string(nbytes) + ", got " + std::to_string(ti.nbytes);
            return false;
        }
        return read_raw(ti.shard_idx, ti.file_offset, dst, nbytes, err);
    }

    bool read_tensor_f32(const std::string& name, std::vector<float>& out, std::string& err) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) { err = "missing GGUF tensor: " + name; return false; }
        const auto& ti = it->second;
        int64_t total = 1;
        for (int64_t d : ti.dims) {
            if (d <= 0 || total > INT64_MAX / d) { err = "GGUF tensor dims overflow for " + name; return false; }
            total *= d;
        }
        if ((uint64_t)total > (1ULL << 32) || (uint64_t)total > SIZE_MAX / sizeof(float)) {
            err = "GGUF tensor too large for f32 load: " + name;
            return false;
        }
        out.resize((size_t)total);
        if (ti.qtype == NcQuantType::F32) {
            if ((uint64_t)total * 4ULL != ti.nbytes) { err = "GGUF F32 size mismatch for " + name; return false; }
            return read_raw(ti.shard_idx, ti.file_offset, out.data(), (size_t)total * 4, err);
        }
        std::vector<uint8_t> raw((size_t)ti.nbytes);
        if (!read_raw(ti.shard_idx, ti.file_offset, raw.data(), raw.size(), err)) return false;
        int64_t K = ti.dims.empty() ? total : ti.dims[0];
        int64_t rows = (K > 0) ? (total / K) : 1;
        size_t rb = nc_qtype_row_bytes(ti.qtype, K);
        if (rb == 0) { err = "unsupported GGUF dequant type for " + name; return false; }
        for (int64_t r = 0; r < rows; ++r) {
            if (!nc_dq::dequant_row_f32(ti.qtype, raw.data() + (size_t)r * rb, out.data() + (size_t)r * K, K)) {
                err = "failed dequant_row_f32 for " + name;
                return false;
            }
        }
        return true;
    }

private:
    static constexpr uint64_t kMaxTensors    = 1ULL << 20;
    static constexpr uint64_t kMaxKv         = 1ULL << 20;
    static constexpr uint64_t kMaxArrayElems = 16ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t kMaxStrBytes   = 1ULL << 26;
    static constexpr uint64_t kMaxAlignment  = 1ULL << 24;
    static constexpr uint64_t kMaxDim        = 1ULL << 40;
    static constexpr int      kMaxArrayDepth = 8;

    std::vector<std::string> shard_paths_;
    std::vector<uint64_t> shard_sizes_;
    std::vector<int> fds_;
    std::unordered_map<std::string, GgufMetaVal> meta_;
    std::unordered_map<std::string, GgufTensorInfo> tensors_;

    bool read_raw(int shard_idx, uint64_t offset, void* dst, size_t nbytes, std::string& err) const {
        if (shard_idx < 0 || shard_idx >= (int)shard_paths_.size()) {
            err = "invalid GGUF shard index";
            return false;
        }
        const uint64_t fsz = shard_sizes_[(size_t)shard_idx];
        if (offset > fsz || (uint64_t)nbytes > fsz - offset) {
            err = "GGUF read out of file bounds on shard " + shard_paths_[(size_t)shard_idx];
            return false;
        }
#ifndef _WIN32
        int fd = fds_[(size_t)shard_idx];
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < nbytes) {
            ssize_t r = ::pread(fd, p + done, nbytes - done, (off_t)(offset + done));
            if (r <= 0) {
                err = "pread failed on GGUF shard " + shard_paths_[(size_t)shard_idx];
                return false;
            }
            done += (size_t)r;
        }
        return true;
#else
        std::ifstream ifs(shard_paths_[(size_t)shard_idx], std::ios::binary);
        if (!ifs) { err = "open failed: " + shard_paths_[(size_t)shard_idx]; return false; }
        ifs.seekg((std::streamoff)offset);
        ifs.read(static_cast<char*>(dst), (std::streamsize)nbytes);
        if (!ifs) { err = "read failed: " + shard_paths_[(size_t)shard_idx]; return false; }
        return true;
#endif
    }

    template <typename T>
    static bool rd_pod(std::ifstream& ifs, T& out) {
        return (bool)ifs.read(reinterpret_cast<char*>(&out), sizeof(T));
    }

    static bool rd_str(std::ifstream& ifs, std::string& out) {
        uint64_t n = 0;
        if (!rd_pod(ifs, n)) return false;
        if (n > kMaxStrBytes) return false;
        out.resize((size_t)n);
        if (n > 0 && !ifs.read(out.data(), (std::streamsize)n)) return false;
        return true;
    }

    static bool skip_or_read_scalar(std::ifstream& ifs, uint32_t vt, GgufMetaVal& v, bool keep) {
        if (keep) v.type = vt;
        switch (vt) {
            case 0: { uint8_t  x; if (!rd_pod(ifs, x)) return false; if (keep) v.u64 = x; return true; }
            case 1: { int8_t   x; if (!rd_pod(ifs, x)) return false; if (keep) v.i64 = x; return true; }
            case 2: { uint16_t x; if (!rd_pod(ifs, x)) return false; if (keep) v.u64 = x; return true; }
            case 3: { int16_t  x; if (!rd_pod(ifs, x)) return false; if (keep) v.i64 = x; return true; }
            case 4: { uint32_t x; if (!rd_pod(ifs, x)) return false; if (keep) v.u64 = x; return true; }
            case 5: { int32_t  x; if (!rd_pod(ifs, x)) return false; if (keep) v.i64 = x; return true; }
            case 6: { float    x; if (!rd_pod(ifs, x)) return false; if (keep) v.f64 = x; return true; }
            case 7: { uint8_t  x; if (!rd_pod(ifs, x)) return false; if (keep) v.b = (x != 0); return true; }
            case 8: { std::string s; if (!rd_str(ifs, s)) return false; if (keep) v.str = std::move(s); return true; }
            case 10:{ uint64_t x; if (!rd_pod(ifs, x)) return false; if (keep) v.u64 = x; return true; }
            case 11:{ int64_t  x; if (!rd_pod(ifs, x)) return false; if (keep) v.i64 = x; return true; }
            case 12:{ double   x; if (!rd_pod(ifs, x)) return false; if (keep) v.f64 = x; return true; }
            default: return false;
        }
    }

    static bool read_meta_val(std::ifstream& ifs, uint32_t vt, GgufMetaVal& out, bool keep_large_arrays, int depth = 0) {
        if (depth > kMaxArrayDepth) return false;
        out.type = vt;
        if (vt != 9) return skip_or_read_scalar(ifs, vt, out, true);
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!rd_pod(ifs, et) || !rd_pod(ifs, cnt)) return false;
        if (cnt > kMaxArrayElems) return false;
        out.elem_type = et;
        const bool keep = keep_large_arrays || cnt <= 4096;
        if (et == 8) {
            if (keep) out.arr_str.reserve((size_t)cnt);
            for (uint64_t i = 0; i < cnt; ++i) {
                std::string s;
                if (!rd_str(ifs, s)) return false;
                if (keep) out.arr_str.push_back(std::move(s));
            }
            return true;
        }
        if (et == 6 || et == 12) {
            if (keep) out.arr_f64.reserve((size_t)cnt);
            for (uint64_t i = 0; i < cnt; ++i) {
                GgufMetaVal elem;
                if (!skip_or_read_scalar(ifs, et, elem, keep)) return false;
                if (keep) out.arr_f64.push_back(elem.f64);
            }
            return true;
        }
        if (et == 9) {
            if (depth >= kMaxArrayDepth) return false;
            for (uint64_t i = 0; i < cnt; ++i) {
                GgufMetaVal sub;
                if (!read_meta_val(ifs, 9, sub, false, depth + 1)) return false;
            }
            return true;
        }
        if (keep) out.arr_i64.reserve((size_t)cnt);
        for (uint64_t i = 0; i < cnt; ++i) {
            GgufMetaVal elem;
            if (!skip_or_read_scalar(ifs, et, elem, keep)) return false;
            if (keep) out.arr_i64.push_back(elem.as_i64());
        }
        return true;
    }

    bool parse_shard(int shard_idx, const std::string& path, std::string& err) {
        std::error_code ec;
        const uint64_t file_size = (uint64_t)std::filesystem::file_size(path, ec);
        if (ec) { err = "cannot stat GGUF file: " + path; return false; }
        shard_sizes_[(size_t)shard_idx] = file_size;

        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) { err = "cannot open GGUF file: " + path; return false; }

        char magic[4] = {};
        uint32_t version = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!ifs.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
            err = "invalid GGUF magic in " + path;
            return false;
        }
        if (!rd_pod(ifs, version) || (version != 2 && version != 3)) {
            err = "unsupported GGUF version " + std::to_string(version) + " in " + path;
            return false;
        }
        if (!rd_pod(ifs, n_tensors) || !rd_pod(ifs, n_kv)) {
            err = "truncated GGUF header in " + path;
            return false;
        }
        if (n_tensors > kMaxTensors || n_kv > kMaxKv) {
            err = "GGUF header counts exceed safety caps in " + path;
            return false;
        }

        uint64_t alignment = 32;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t vt = 0;
            if (!rd_str(ifs, key) || !rd_pod(ifs, vt)) {
                err = "truncated GGUF KV entry in " + path;
                return false;
            }
            // Keep tokenizer tokens & types in full; skip huge tokenizer.ggml.merges array (532K strings) since Tekken uses vocab rank order!
            static const char* const kTokKey = "tokenizer.ggml.tokens";
            static const char* const kTypKey = "tokenizer.ggml.token_type";
            const bool keep_large = (std::strcmp(key.c_str(), kTokKey) == 0 || std::strcmp(key.c_str(), kTypKey) == 0);
            GgufMetaVal val;
            if (!read_meta_val(ifs, vt, val, keep_large, 0)) {
                err = "failed parsing GGUF KV value for key " + key + " in " + path;
                return false;
            }
            if (key == "general.alignment") {
                const int64_t a_raw = val.as_i64(32);
                if (a_raw >= 1 && (uint64_t)a_raw <= kMaxAlignment) {
                    const uint64_t a = (uint64_t)a_raw;
                    if ((a & (a - 1)) == 0) alignment = a;
                }
            }
            if (shard_idx == 0 || meta_.find(key) == meta_.end()) {
                meta_[std::move(key)] = std::move(val);
            }
        }

        struct RawDesc {
            std::string name;
            GgufTensorInfo info;
            uint64_t rel_off = 0;
        };
        std::vector<RawDesc> descs;
        descs.reserve((size_t)n_tensors);

        for (uint64_t i = 0; i < n_tensors; ++i) {
            RawDesc d;
            uint32_t nd = 0;
            if (!rd_str(ifs, d.name) || !rd_pod(ifs, nd) || nd > 4) {
                err = "invalid GGUF tensor header in " + path;
                return false;
            }
            d.info.dims.resize(nd);
            for (uint32_t k = 0; k < nd; ++k) {
                uint64_t dim = 0;
                if (!rd_pod(ifs, dim)) { err = "truncated GGUF tensor dims in " + path; return false; }
                if (dim == 0 || dim > kMaxDim) {
                    err = "invalid GGUF tensor dim for " + d.name + " in " + path;
                    return false;
                }
                d.info.dims[k] = (int64_t)dim;
            }
            if (!rd_pod(ifs, d.info.gguf_type) || !rd_pod(ifs, d.rel_off)) {
                err = "truncated GGUF tensor footer in " + path;
                return false;
            }
            d.info.shard_idx = shard_idx;
            nc_qtype_from_gguf(d.info.gguf_type, d.info.qtype);

            int64_t K = nd >= 1 ? d.info.dims[0] : 1;
            int64_t rows = 1;
            for (uint32_t k = 1; k < nd; ++k) {
                if (rows > INT64_MAX / d.info.dims[k]) {
                    err = "GGUF tensor row count overflow for " + d.name + " in " + path;
                    return false;
                }
                rows *= d.info.dims[k];
            }
            size_t rb = nc_qtype_row_bytes(d.info.qtype, K);
            if (rb > 0 && (uint64_t)rows > UINT64_MAX / (uint64_t)rb) {
                err = "GGUF tensor byte size overflow for " + d.name + " in " + path;
                return false;
            }
            d.info.nbytes = (uint64_t)rows * (uint64_t)rb;
            descs.push_back(std::move(d));
        }

        const std::streamoff pos = ifs.tellg();
        if (pos < 0) { err = "failed reading GGUF header end offset in " + path; return false; }
        const uint64_t hdr_end = (uint64_t)pos;
        if (hdr_end > UINT64_MAX - (alignment - 1)) {
            err = "GGUF alignment overflow in " + path;
            return false;
        }
        const uint64_t data_base = ((hdr_end + alignment - 1) / alignment) * alignment;
        if (data_base > file_size) {
            err = "GGUF data_base exceeds file size in " + path;
            return false;
        }

        for (auto& d : descs) {
            if (d.rel_off > file_size - data_base) {
                err = "GGUF tensor offset out of file bounds for " + d.name + " in " + path;
                return false;
            }
            d.info.file_offset = data_base + d.rel_off;
            if (d.info.nbytes > file_size - d.info.file_offset) {
                err = "GGUF tensor payload exceeds file size for " + d.name + " in " + path;
                return false;
            }
            tensors_[std::move(d.name)] = std::move(d.info);
        }
        return true;
    }
};

}  // namespace strata::nemochonk
