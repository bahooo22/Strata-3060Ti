// ncsy: ncsy_engine_gguf.cuh - part 01 of the ncsy_engine split. device selector, repack S8/S4, GGUF transpose/stage/split
// ncsy_engine.cpp - see ncsy_engine.hpp
#include "ncsy_engine.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>
#include <type_traits>
#include <unordered_set>

#include "../../ncx/ncx_pack.hpp"

namespace ncsy {

namespace sx = sycl::ext::oneapi::experimental;

struct Engine::TrunkGraphs {
    struct Slot {
        bool captured = false;
        std::vector<int> dsa_bi;
        std::vector<sx::command_graph<sx::graph_state::executable>> segs;
        float* end_cur = nullptr;
        float* end_alt = nullptr;
        float* end_stm = nullptr;
    };
    Slot slots[16];  // (n - 1) * 2 + rec_hist for n in [1..8]
};

static int prefer_l0_gpu_selector(const sycl::device& d) {
    if (!d.is_gpu()) return -1;
    if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) return 1000;
    return 100;
}

std::vector<sycl::device> Engine::enumerate_l0_gpus() {
    std::vector<sycl::device> l0, other;
    for (const auto& plat : sycl::platform::get_platforms()) {
        const bool is_l0 = (plat.get_backend() == sycl::backend::ext_oneapi_level_zero);
        for (const auto& d : plat.get_devices()) {
            if (!d.is_gpu()) continue;
            if (is_l0) l0.push_back(d);
            else other.push_back(d);
        }
    }
    return !l0.empty() ? l0 : other;
}

Engine::Engine()
    : q(prefer_l0_gpu_selector, make_qprops()),
      qc(q.get_context(), q.get_device(), make_qprops()),
      tgraphs(std::make_unique<TrunkGraphs>()) {
    trunk_graph_on = std::getenv("NCSY_NO_TRUNK_GRAPH") == nullptr;
}

Engine::Engine(const sycl::device& dev, int dev_idx_, int layer_begin_, int layer_end_)
    : q(sycl::context(dev), dev, make_qprops()),
      dev_idx(dev_idx_),
      layer_begin(layer_begin_),
      layer_end(layer_end_),
      qc(q.get_context(), dev, make_qprops()),
      tgraphs(std::make_unique<TrunkGraphs>()) {
    trunk_graph_on = std::getenv("NCSY_NO_TRUNK_GRAPH") == nullptr;
}

Engine::~Engine() {
    try { q.wait(); qc.wait(); } catch (...) {}
    if (stage_host) { try { sycl::free(stage_host, q); } catch (...) {} stage_host = nullptr; }
    kv_stage.release(q);
    for (auto& ks : kv_stream) ks.release(q);
    kv_stream.clear();
    xe2.free_all(q);
}

static double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// S8_K superblocks [fp16 D][4 x u8 group scale][256 x int8] -> int8 [N][K] followed by fp16 group scales [N][K/64] (D * scale / 255)
static void repack_s8k(const uint8_t* src, int N, int K, uint8_t* dst) {
    const int nsb = K >> 8;
    int8_t* wq = reinterpret_cast<int8_t*>(dst);
    uint16_t* sc = reinterpret_cast<uint16_t*>(dst + static_cast<size_t>(N) * K);
    const int nth = static_cast<int>(std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    std::vector<std::thread> th;
    for (int ti = 0; ti < nth; ++ti) {
        th.emplace_back([=]() {
            for (int n = ti; n < N; n += nth) {
                for (int i = 0; i < nsb; ++i) {
                    const uint8_t* bp = src + (static_cast<size_t>(n) * nsb + i) * 262;
                    const float D = rd_half(bp);
                    std::memcpy(wq + static_cast<size_t>(n) * K + static_cast<size_t>(i) * 256, bp + 6, 256);
                    for (int g = 0; g < 4; ++g) {
                        const float eff = D * (div255(bp[2 + g]));
                        sc[static_cast<size_t>(n) * (K >> 6) + i * 4 + g] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(eff));
                    }
                }
            }
        });
    }
    for (auto& t : th) t.join();
}

// S4_K superblocks [fp16 D][4 x u8 group scale][128 x packed u4] -> q4 [N][K/2] followed by fp16 half-scales [N][K/64] (0.5 * D * scale / 255)
static void repack_s4k(const uint8_t* src, int N, int K, uint8_t* dst) {
    const int nsb = K >> 8;
    const size_t halfK = static_cast<size_t>(K) >> 1;
    uint8_t* wq = dst;
    uint16_t* sc = reinterpret_cast<uint16_t*>(dst + static_cast<size_t>(N) * halfK);
    const int nth = static_cast<int>(std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    std::vector<std::thread> th;
    for (int ti = 0; ti < nth; ++ti) {
        th.emplace_back([=]() {
            for (int n = ti; n < N; n += nth) {
                for (int i = 0; i < nsb; ++i) {
                    const uint8_t* bp = src + (static_cast<size_t>(n) * nsb + i) * 134;
                    const float D = rd_half(bp);
                    std::memcpy(wq + static_cast<size_t>(n) * halfK + static_cast<size_t>(i) * 128, bp + 6, 128);
                    for (int g = 0; g < 4; ++g) {
                        const float eff_half = 0.5f * D * div255(bp[2 + g]);
                        sc[static_cast<size_t>(n) * (K >> 6) + i * 4 + g] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(eff_half));
                    }
                }
            }
        });
    }
    for (auto& t : th) t.join();
}

void Engine::gguf_transpose_expert(int ei, const uint8_t* w1_src, const uint8_t* w2_src, uint8_t* dst) const {
    const int slot = ei / 512;
    const ExpertEntry& e = ents[static_cast<size_t>(ei)];
    const int c1_gpu = layer_w1_code[static_cast<size_t>(slot)];
    const int c2_gpu = layer_w2_code[static_cast<size_t>(slot)];
    const uint32_t w2o = layer_w2_off[static_cast<size_t>(slot)];
    if (is_r4_soa(c1_gpu)) iq_repack_mat_r4_soa16(e.w1_code, w1_src, 4096, 768, dst, 1);
    else iq_transpose_mat_soa16(e.w1_code, w1_src, 4096, 768, dst, 1);
    if (is_r4_soa(c2_gpu)) iq_repack_mat_r4_soa16(e.w2_code, w2_src, 768, 4096, dst + w2o, 1);
    else iq_transpose_mat_soa16(e.w2_code, w2_src, 768, 4096, dst + w2o, 1);
}

void Engine::gguf_split_ptrs(int ei, const uint8_t*& w1_out, const uint8_t*& w2_out) const {
    const ncx::Expert& gx = gpack->experts[static_cast<size_t>(ei)];
    w1_out = gpack->map + gx.off;
    w2_out = gpack->map + gx.w2_file_off;
}

void Engine::gguf_stage_expert_host(int ei, uint8_t* dst) const {
    const ExpertEntry& e = ents[static_cast<size_t>(ei)];
    if (exp_host[static_cast<size_t>(ei)]) {
        if (exp_host_soa) {
            std::memcpy(dst, exp_host[static_cast<size_t>(ei)], layer_gpu_bytes[static_cast<size_t>(ei / 512)]);
        } else {
            gguf_transpose_expert(ei, exp_host[static_cast<size_t>(ei)], exp_host[static_cast<size_t>(ei)] + e.w2_off, dst);
        }
    } else if (exp_page[static_cast<size_t>(ei)]) {
        gguf_transpose_expert(ei, exp_page[static_cast<size_t>(ei)], exp_page[static_cast<size_t>(ei)] + e.w2_off, dst);
    } else {
        const uint8_t *w1 = nullptr, *w2 = nullptr;
        gguf_split_ptrs(ei, w1, w2);
        gguf_transpose_expert(ei, w1, w2, dst);
    }
}

void Engine::load(const Opts& op) {
    o = op;
    dev_idx = op.dev_idx;
    if (op.layer_begin != 0 || op.layer_end >= 0) {
        layer_begin = op.layer_begin;
        layer_end = op.layer_end;
    }
    CH = o.chunk;
    if (!o.vision.empty()) {
        if (o.vision_gpu) std::fprintf(stderr, "[ncsy] --vision-mode gpu is not implemented in ncsy yet; using CPU vision\n");
        ncx::Pack vp;
        std::string verr;
        if (!vp.open(o.vision, verr)) throw std::runtime_error("vision pack: " + verr);
        vis = std::make_unique<ncxv::CpuVision>();
        if (!vis->load(vp, verr)) throw std::runtime_error("vision: " + verr);
        std::fprintf(stderr, "[ncsy] CPU vision loaded from %s (%.0f MiB RAM)\n", o.vision.c_str(),
                     (double)vis->ram_bytes() / (1024.0 * 1024.0));
    }
    // Open pack via ncx::Pack when --idx is not given (supports both .strata v3.1 and GGUF GSQ-RCO!)
    if (o.idx.empty()) {
        auto pk = std::make_unique<ncx::Pack>();
        std::string err;
        if (!pk->open(o.pack, err)) throw std::runtime_error("pack: " + err);
        is_gguf = pk->is_gguf;
        lids = pk->layer_ids;
        moe_lids = pk->moe_ids;
        if (is_gguf) {
            gpack = std::move(pk);
            for (const auto& pt : gpack->tensors) {
                Tensor t;
                t.name = pt.name;
                t.code = code_of(pt.fmt);
                t.rows = pt.shape.size() >= 2 ? static_cast<int>(pt.shape[0]) : 1;
                t.cols = pt.shape.empty() ? 0 : static_cast<int>(pt.shape.back());
                t.off = pt.off;
                t.bytes = pt.bytes;
                t.fwht = false;
                t.host = gpack->ptr(pt);
                tens[t.name] = t;
            }
            ents.resize(gpack->experts.size());
            for (size_t i = 0; i < gpack->experts.size(); ++i) {
                const ncx::Expert& x = gpack->experts[i];
                ExpertEntry e{};
                e.expert_id = static_cast<uint16_t>(i % 512);
                e.w1_code = x.c1;
                e.w2_code = x.c2;
                e.cluster = 0;
                e.flags = 0;
                e.body_off = x.off;
                e.body_bytes = x.bytes;
                e.w2_off = x.w2off;
                ents[i] = e;
            }
            prior.resize(ents.size());
            for (size_t i = 0; i < ents.size(); ++i) prior[i] = gpack->experts[i].p_hit;
            layer_w1_code.resize(moe_lids.size(), 0);
            layer_w2_code.resize(moe_lids.size(), 0);
            layer_w2_off.resize(moe_lids.size(), 0);
            layer_gpu_bytes.resize(moe_lids.size(), 0);
            for (size_t slot = 0; slot < moe_lids.size(); ++slot) {
                const ExpertEntry& e = ents[slot * 512];
                layer_w1_code[slot] = soa_code_for(e.w1_code);
                layer_w2_code[slot] = soa_code_for(e.w2_code);
                layer_w2_off[slot] = e.w2_off;
                layer_gpu_bytes[slot] = e.body_bytes;
            }
        } else {
            if (!mf.open(o.pack)) throw std::runtime_error("cannot open pack " + o.pack);
            if (std::memcmp(mf.p, "STRATA\0\1", 8) != 0) throw std::runtime_error("not a .strata pack");
            for (int i = 0; i < 6; ++i) {
                std::memcpy(&sec[i][0], mf.p + 0x20 + 64 * i, 8);
                std::memcpy(&sec[i][1], mf.p + 0x20 + 64 * i + 8, 8);
            }
            for (auto& pt : pk->tensors) {
                Tensor t;
                t.name = pt.name;
                t.code = code_of(pt.fmt);
                t.rows = pt.shape.size() >= 2 ? static_cast<int>(pt.shape[0]) : 1;
                t.cols = pt.shape.empty() ? 0 : static_cast<int>(pt.shape.back());
                t.off = pt.off - sec[1][0];
                t.bytes = pt.bytes;
                t.fwht = pt.fwht;
                t.host = mf.p + sec[1][0] + t.off;
                tens[t.name] = t;
            }
            prior.resize(pk->experts.size());
            for (size_t i = 0; i < pk->experts.size(); ++i) prior[i] = pk->experts[i].p_hit;
            manifest_text = pk->manifest_text;
            pk->close();
        }
    } else {
        if (!mf.open(o.pack)) throw std::runtime_error("cannot open pack " + o.pack);
        if (std::memcmp(mf.p, "STRATA\0\1", 8) != 0) throw std::runtime_error("not a .strata pack");
        for (int i = 0; i < 6; ++i) {
            std::memcpy(&sec[i][0], mf.p + 0x20 + 64 * i, 8);
            std::memcpy(&sec[i][1], mf.p + 0x20 + 64 * i + 8, 8);
        }
        std::ifstream f(o.idx);
        if (!f) throw std::runtime_error("cannot open idx " + o.idx);
        std::string line;
        while (std::getline(f, line)) {
            if (line.size() < 3) continue;
            std::istringstream ss(line.substr(2));
            if (line[0] == 'L') { int l; ss >> l; lids.push_back(l); }
            else if (line[0] == 'M') { int l; ss >> l; moe_lids.push_back(l); }
            else if (line[0] == 'T') {
                Tensor t;
                std::string fmt;
                int fw;
                ss >> t.name >> fmt >> t.rows >> t.cols >> t.off >> t.bytes >> fw;
                t.code = code_of(fmt);
                t.fwht = fw != 0;
                t.host = mf.p + sec[1][0] + t.off;
                tens[t.name] = t;
            }
        }
    }
    if (!is_gguf) {
        sec4 = mf.p + sec[4][0];
        if (sec[3][1] >= 14336 * 32) {
            ents.resize(14336);
            std::memcpy(ents.data(), mf.p + sec[3][0], 14336 * 32);
        }
        if (prior.size() != ents.size()) {
            prior.assign(ents.size(), 0.f);
            if (sec[2][1] >= ents.size() * 4) std::memcpy(prior.data(), mf.p + sec[2][0], ents.size() * 4);
        }
    }
    // upload the trunk (everything except what the host reads itself) into one device arena
    const double t0 = now_s();
    xe2.init(q, CH, is_gguf);
    // S8_K and S4_K trunk matrices are repacked into C_S8R / C_S4R; GGUF IQ*/Q4_K/Q8_0 trunk matrices into Wave-3 Xe2 tiles or SOA-16 / lossless R4_SOA16
    const bool allow_s8r = !std::getenv("NCSY_NO_S8R");
    const bool allow_s4r = !std::getenv("NCSY_NO_S4R");
    const bool allow_r4_trunk = is_gguf && !std::getenv("NCSY_NO_R4") && !(o.vram_gib > 0.0 && o.vram_gib <= 14.0);
    // Identify shared-input narrow projection groups (GDP split projections & DSA Q/K/V/indexer.wk) eligible for 1-launch gemm2_jobs
    std::unordered_set<std::string> jobs_tensors;
    if (is_gguf && xe2.gemm2_jobs_on) {
        auto collect_group = [&](const std::string& pf, const char* const* names, int cnt) {
            std::unordered_map<int, std::vector<std::string>> by_code;
            for (int i = 0; i < cnt; ++i) {
                const std::string full = pf + names[i];
                auto it = tens.find(full);
                if (it == tens.end()) continue;
                const Tensor& t = it->second;
                if (t.fwht || t.rows <= 0 || (t.cols % 256) != 0 || !is_gguf_iq(t.code)) continue;
                const int jc = xe2_jobs_code_for(t.code);
                if (jc >= 0) by_code[jc].push_back(full);
            }
            for (const auto& kvg : by_code) {
                if (kvg.second.size() >= 2) {
                    for (const auto& nm : kvg.second) jobs_tensors.insert(nm);
                }
            }
        };
        static const char* const kGdpParts[6] = {"wq.weight", "wk.weight", "wv.weight", "wgate.weight", "wdecay.weight", "wbeta.weight"};
        static const char* const kDsaParts[4] = {"wq.weight", "wk.weight", "wv.weight", "indexer.wk.weight"};
        for (int lid : lids) {
            const std::string pf = "layers." + std::to_string(lid) + ".attention.";
            if (is_gdp_layer(lid) && !has(pf + "w_gdp_in.weight")) {
                collect_group(pf, kGdpParts, 6);
            } else if (!is_gdp_layer(lid) && has(pf + "wq.weight")) {
                collect_group(pf, kDsaParts, 4);
            }
        }
    }
    std::unordered_map<std::string, int> wire_codes;
    int n_s4r = 0, n_r4_trunk = 0, n_soa_trunk = 0, n_xe2_trunk = 0, n_xe2_jobs = 0;
    for (auto& kv : tens) {
        Tensor& t = kv.second;
        if (kv.first == "tok_embeddings.weight" || t.rows <= 0 || (t.cols % 256) != 0) continue;
        if (allow_s8r && t.code == C_S8K) {
            t.repack = true;
            t.code = C_S8R;
            t.bytes = mat_bytes(C_S8R, static_cast<size_t>(t.rows), static_cast<size_t>(t.cols));
        } else if (allow_s4r && t.code == C_S4K) {
            t.repack = true;
            t.code = C_S4R;
            t.bytes = mat_bytes(C_S4R, static_cast<size_t>(t.rows), static_cast<size_t>(t.cols));
            ++n_s4r;
        } else if (is_gguf && is_gguf_iq(t.code)) {
            const int wc = t.code;
            wire_codes[kv.first] = wc;
            const int j2c = jobs_tensors.count(kv.first) ? xe2_jobs_code_for(wc) : -1;
            const int x2c = (j2c < 0 && xe2.iqx_on) ? xe2_iq_code_for(wc) : -1;
            const int r4c = allow_r4_trunk ? r4_code_for(wc) : -1;
            t.repack = true;
            if (j2c >= 0) {
                t.code = j2c;
                t.bytes = Xe2State::iq_packed_bytes(j2c, t.rows, t.cols);
                ++n_xe2_jobs;
            } else if (x2c >= 0) {
                t.code = x2c;
                t.bytes = Xe2State::iq_packed_bytes(x2c, t.rows, t.cols);
                ++n_xe2_trunk;
            } else if (r4c >= 0) {
                t.code = r4c;
                t.bytes = iq_mat_bytes(r4c, static_cast<size_t>(t.rows), static_cast<size_t>(t.cols));
                ++n_r4_trunk;
            } else {
                t.code = soa_code_for(wc);
                t.bytes = iq_mat_bytes(t.code, static_cast<size_t>(t.rows), static_cast<size_t>(t.cols));
                ++n_soa_trunk;
            }
        }
    }
    size_t total = 0;
    for (auto& kv : tens) {
        if (kv.first == "tok_embeddings.weight") continue;  // stays host-resident (~0.8-1.5 GiB VRAM reclaimed for experts!)
        if (kv.second.code != 21 || kv.first == "sq.e8p_tables") total += (kv.second.bytes + 255) & ~size_t(255);
    }
    uint8_t* arena = dalloc<uint8_t>(total);
    trunk_bytes = total;
    size_t cur_off = 0;
    const int nth_repack = static_cast<int>(std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    for (auto& kv : tens) {
        Tensor& t = kv.second;
        if (kv.first == "tok_embeddings.weight") {
            t.dev = nullptr;
            emb_row_bytes = is_gguf_iq(t.code) ? iq_mat_bytes(t.code, 1, static_cast<size_t>(D)) : mat_bytes(t.code, 1, static_cast<size_t>(D));
            continue;
        }
        if (t.code == 21 && kv.first != "sq.e8p_tables") continue;
        t.dev = arena + cur_off;
        cur_off += (t.bytes + 255) & ~size_t(255);
        std::vector<uint8_t> tmp;
        const uint8_t* srcp = t.host;
        if (t.repack) {
            tmp.resize(t.bytes);
            if (t.code == C_S8R) repack_s8k(t.host, t.rows, t.cols, tmp.data());
            else if (t.code == C_S4R) repack_s4k(t.host, t.rows, t.cols, tmp.data());
            else if (is_xe2_iq(t.code)) xe2.iq_pack_weights(t.code, t.host, tmp.data(), t.rows, t.cols, nth_repack);
            else if (is_r4_soa(t.code)) iq_repack_mat_r4_soa16(wire_codes.at(kv.first), t.host, t.rows, t.cols, tmp.data(), nth_repack);
            else if (is_native_soa(t.code)) iq_transpose_mat_soa16(wire_codes.at(kv.first), t.host, t.rows, t.cols, tmp.data(), nth_repack);
            srcp = tmp.data();
        }
        for (uint64_t c = 0; c < t.bytes; c += (256u << 20)) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(256u << 20, t.bytes - c));
            q.memcpy(t.dev + c, srcp + c, n);
        }
        q.wait();
    }
    has_e8p = has("sq.e8p_tables");
    if (has_e8p) {
        e8p = tens.at("sq.e8p_tables").dev;
    } else {
        e8p = dalloc<uint8_t>(2048);
        q.memset(e8p, 0, 2048).wait();
    }
    if (is_gguf) {
        iq_tbl = iq_alloc_tables(q);
        std::fprintf(stderr, "[ncsy] GGUF trunk %.2f GiB uploaded in %.1fs (%zu tensors: %d Xe2-Jobs, %d Xe2-IQ, %d R4_SOA16, %d SOA-16)\n",
                     total / 1073741824.0, now_s() - t0, tens.size(), n_xe2_jobs, n_xe2_trunk, n_r4_trunk, n_soa_trunk);
    } else {
        std::fprintf(stderr, "[ncsy] trunk %.2f GiB uploaded in %.1fs (%zu tensors, %d native S4_K)\n",
                     total / 1073741824.0, now_s() - t0, tens.size(), n_s4r);
    }

    no_xmx = std::getenv("NCSY_NO_XMX") != nullptr;
    i8pf = std::getenv("NCSY_NO_I8PF") == nullptr;

    // Plan DSA KV residency (--kv-resident <cells> & --kv-grow / --no-kv-grow) BEFORE chunk auto-sizing & alloc_state()
    int n_dsa = 0;
    for (int lid : lids) if (has("layers." + std::to_string(lid) + ".attention.wq.weight") && !is_gdp_layer(lid)) ++n_dsa;
    {
        int cli_kv_res = o.kv_resident;
        if (cli_kv_res < 0) {
            if (const char* ev = std::getenv("NCSY_KV_RESIDENT"); ev && ev[0]) cli_kv_res = std::atoi(ev);
        }
        int cli_kv_grow = o.kv_grow;
        if (cli_kv_grow < 0) {
            if (const char* ev = std::getenv("NCSY_KV_GROW"); ev && ev[0]) cli_kv_grow = std::atoi(ev);
        }
        kv_host_dma = kv_env_flag(std::getenv("NCSY_KV_HOST_DMA"), true);
        kv_host_lazy = kv_env_flag(std::getenv("NCSY_KV_HOST_LAZY"), true);
        bool is_uma = false;
        try { is_uma = q.get_device().get_info<sycl::info::device::host_unified_memory>(); } catch (...) {}
        try {
            const std::string dname = q.get_device().get_info<sycl::info::device::name>();
            if (dname.find("Arc(TM) Pro") != std::string::npos || dname.find("B580") != std::string::npos ||
                dname.find("B570") != std::string::npos || dname.find("B70") != std::string::npos ||
                dname.find("B60") != std::string::npos || dname.find("A770") != std::string::npos ||
                dname.find("A750") != std::string::npos || dname.find("A580") != std::string::npos) {
                is_uma = false;
            }
        } catch (...) {}
        const double total_vram_gib = (o.vram_gib > 0.0)
            ? o.vram_gib
            : (static_cast<double>(q.get_device().get_info<sycl::info::device::global_mem_size>()) / 1073741824.0);
        kv_host_pin_cap = kv_host_pin_ceiling_bytes();
        const KvStreamDecision ksd = kv_stream_plan(total_vram_gib, o.max_ctx, n_dsa, is_uma, kv_host_pin_cap,
                                                    cli_kv_res, cli_kv_grow, kv_host_lazy);
        kv_stream_on = ksd.enabled;
        kv_resident_cells = ksd.resident_cells;
        const KvGrowDecision kgd = kv_grow_plan(total_vram_gib, o.max_ctx, n_dsa, kv_stream_on, cli_kv_grow);
        kv_grow_on = kgd.enabled;
        kv_grow_init_cells = kgd.enabled ? kgd.init_cells : o.max_ctx;
        if (kv_stream_on) {
            std::fprintf(stderr, "[ncsy] [kv-resident] ON (%s): ctx=%d -> VRAM window %d cells (%.1f MiB), "
                                 "full host KV %.2f GiB (pin_cap=%.2f GiB, dma=%d, lazy=%d)\n",
                         ksd.reason, o.max_ctx, kv_resident_cells,
                         static_cast<double>(ksd.vram_res_bytes) / 1048576.0,
                         static_cast<double>(ksd.full_host_bytes) / 1073741824.0,
                         static_cast<double>(kv_host_pin_cap) / 1073741824.0,
                         kv_host_dma ? 1 : 0, kv_host_lazy ? 1 : 0);
        } else if (kv_grow_on) {
            std::fprintf(stderr, "[ncsy] [kv-grow] ON (%s): init=%d cells (%.1f MiB) -> max_ctx=%d (%.2f GiB max, chunked USM)\n",
                         kgd.reason, kv_grow_init_cells,
                         static_cast<double>(static_cast<uint64_t>(n_dsa) * static_cast<uint64_t>(kv_grow_init_cells) * kKvLayerRowBytes) / 1048576.0,
                         o.max_ctx,
                         static_cast<double>(static_cast<uint64_t>(n_dsa) * static_cast<uint64_t>(o.max_ctx) * kKvLayerRowBytes) / 1073741824.0);
        } else if (cli_kv_res > 0 || cli_kv_grow > 0) {
            std::fprintf(stderr, "[ncsy] [kv] flat VRAM KV (%s / %s, ctx=%d)\n", ksd.reason, kgd.reason, o.max_ctx);
        }
    }

    // Honest VRAM-aware chunk auto-sizing before state+scratch allocation so 512K fits 12 GB B580 and 1M fits 32 GB B70!
    {
        int owned_dsa = 0;
        for (size_t bi = 0; bi < lids.size(); ++bi) {
            if (!owns_layer_idx(static_cast<int>(bi))) continue;
            const int lid = lids[bi];
            if (has("layers." + std::to_string(lid) + ".attention.wq.weight") && !is_gdp_layer(lid)) ++owned_dsa;
        }
        const int eff_par = std::max(1, std::min(o.parallel, kMaxParallel));
        const int kv_init_cells = kv_stream_on ? kv_resident_cells : (kv_grow_on ? kv_grow_init_cells : o.max_ctx);
        const double kv_gib = static_cast<double>(eff_par) * static_cast<double>(owned_dsa) * static_cast<double>(kv_init_cells) * (256 + 256 + 128) * 2.0 / 1073741824.0;
        const double fg0 = (o.vram_gib > 0) ? std::min(free_gib(), o.vram_gib - tracked_bytes / 1073741824.0) : free_gib();
        const double avail_after_kv = fg0 - kv_gib - o.reserve_gib;
        while (CH > 128 && (0.38 + 0.62 * (CH / 1024.0)) > std::max(0.55, avail_after_kv - 0.25)) {
            CH /= 2;
        }
        if (CH != o.chunk) {
            std::fprintf(stderr, "[ncsy] auto-sized chunk %d -> %d for ctx=%d (init KV %.2f GiB, free after KV %.2f GiB)\n",
                         o.chunk, CH, o.max_ctx, kv_gib, avail_after_kv);
        }
    }

    alloc_state();

    // expert pool
    exp_dev.assign(28 * 512, nullptr);
    size_t maxbody = 0;
    for (auto& e : ents) maxbody = std::max<size_t>(maxbody, e.body_bytes);
    if (is_gguf) {
        // Reserve max possible R4 slab size for scratch/pin so any R4-upgraded or Q8_0 slab fits cleanly
        const size_t r4_slab = ((iq_mat_bytes(C_R4_IQ3S, 4096, 768) + 63u) & ~size_t(63u)) +
                               ((iq_mat_bytes(C_R4_IQ3S, 768, 4096) + 63u) & ~size_t(63u));
        maxbody = std::max(maxbody, r4_slab);
    }
    scratch_bytes = maxbody;
    for (int i = 0; i < kScratch; ++i) scratch[i] = dalloc<uint8_t>(scratch_bytes);
    for (int i = 0; i < kScratch; ++i) pin[i] = halloc<uint8_t>(scratch_bytes);
    const size_t ch_host = static_cast<size_t>(std::max(CH, 4096));
    const size_t tiles_cap_host = 2 * (ch_host * 10 / 8 + 1100);
    tiles_cap = 2 * (static_cast<size_t>(CH) * 10 / 8 + 1100);
    tiles_d = dalloc<Tile>(tiles_cap);
    for (int r = 0; r < kPfring; ++r) {
        tiles_ring_h[r] = halloc<Tile>(tiles_cap_host);
        rows_ring_h[r] = halloc<int32_t>(ch_host * 10);
        pos_ring_h[r] = halloc<int32_t>(ch_host * 10);
        rf1_ring_pf_h[r] = halloc<uint8_t>(ch_host * 10);
        rf2_ring_pf_h[r] = halloc<uint8_t>(ch_host * 10);
    }
    y1 = dalloc<float>(static_cast<size_t>(CH) * 10 * 4096);
    xall = dalloc<float>(static_cast<size_t>(CH) * 10 * 768);
    if (is_gguf) {
        xh = dalloc<sycl::half>(static_cast<size_t>(CH + 64) * 4096);
        const size_t n_qraw = std::max<size_t>(static_cast<size_t>(CH) * 10u, 80u) * (4096u / 32u);
        const size_t n_qt8_dense = ((static_cast<size_t>(CH) + 7u) / 8u) * (12288u / 32u);
        // Shared activation quantization arena: serves Q81Blk (decode/verify) OR dense/bucketed-MoE Q81Tile8 (prefill).
        // Eliminating Q81Tile8Split frees ~24 MiB vs legacy layout while fitting all bucketed prefill MoE tiles!
        const size_t n_qt8_moe = std::max<size_t>(n_qt8_dense, (static_cast<size_t>(CH) * 10u / 8u + 640u) * (4096u / 32u));
        const size_t arena_bytes = std::max(n_qraw * sizeof(Q81Blk), n_qt8_moe * sizeof(Q81Tile8));
        uint8_t* iq_arena = dalloc<uint8_t>(arena_bytes);
        iq_qraw = reinterpret_cast<Q81Blk*>(iq_arena);
        iq_qt8 = reinterpret_cast<Q81Tile8*>(iq_arena);
        iq_qsp8 = nullptr;
        iq_moe_qt8_cap = arena_bytes / sizeof(Q81Tile8);
        if (!o.dmtp5.empty()) {
            xq8 = dalloc<int8_t>(static_cast<size_t>(128 + 64) * 4096);
            sx8 = dalloc<float>(static_cast<size_t>(128 + 64) * (4096 / 64));
        }
    } else {
        if (!i8pf || no_xmx) {
            xh = dalloc<sycl::half>(static_cast<size_t>(CH + 64) * 12288);
            xall_h = dalloc<sycl::half>(static_cast<size_t>(CH) * 10 * 768 + 64 * 768);
            y1_h = dalloc<sycl::half>(static_cast<size_t>(CH) * 10 * 4096 + 64 * 4096);
        } else {
            xh = dalloc<sycl::half>(static_cast<size_t>(CH + 64) * 4096);
        }
        {
            std::vector<uint8_t> tb(4608, 0);
            const uint8_t* e8h = tens.at("sq.e8p_tables").host;
            for (int i = 0; i < 2048; ++i) { tb[i] = e8h[i]; tb[2048 + i] = e8h[i] ? static_cast<uint8_t>(256 - e8h[i]) : 0; }
            auto val2 = [](int n) { static const int v[8] = {0, 1, 2, 3, 4, 6, 8, 12}; const int m = v[n & 7]; return (n & 8) ? -m : m; };
            for (int bt = 0; bt < 256; ++bt) {
                const uint16_t u = static_cast<uint16_t>((val2(bt & 15) & 255) | ((val2(bt >> 4) & 255) << 8));
                tb[4096 + 2 * bt] = static_cast<uint8_t>(u & 255);
                tb[4096 + 2 * bt + 1] = static_cast<uint8_t>(u >> 8);
            }
            i8tab_d = dalloc<uint8_t>(4608);
            q.memcpy(i8tab_d, tb.data(), 4608).wait();
            xq_all = dalloc<int8_t>((static_cast<size_t>(CH) * 10 + 64) * 768);
            sx_all = dalloc<float>((static_cast<size_t>(CH) * 10 + 64) * 12);
            y1q = dalloc<int8_t>((static_cast<size_t>(CH) * 10 + 64) * 4096);
            y1s = dalloc<float>((static_cast<size_t>(CH) * 10 + 64) * 64);
        }
        xq8 = dalloc<int8_t>(static_cast<size_t>(CH + 64) * 12288);
        sx8 = dalloc<float>(static_cast<size_t>(CH + 64) * (12288 / 64));
    }
    rf1_d = dalloc<uint8_t>(static_cast<size_t>(CH) * 10);
    rf2_d = dalloc<uint8_t>(static_cast<size_t>(CH) * 10);
    pool = new Pool(std::max(2u, std::min(16u, std::thread::hardware_concurrency() / 2)));
    items_d = dalloc<MultiItem>(160);
    items_h = halloc<MultiItem>(160);
    bitems_d = dalloc<BatchMultiItem>(160);
    bitems_h = halloc<BatchMultiItem>(160);
    d_nuniq = dalloc<int32_t>(1);
    xin10 = dalloc<float>(80 * 768);
    h10 = dalloc<float>(80 * 4096);
    xsc = dalloc<float>(8 * D);
    idx_h = halloc<int32_t>(ch_host * 10);
    zin_h = halloc<float>(8 * 768);
    for (int r = 0; r < kVring; ++r) {
        items_ring_h[r] = halloc<MultiItem>(20);
        bitems_ring_h[r] = halloc<BatchMultiItem>(160);
        rf1_ring_h[r] = halloc<uint8_t>(80);
        rf2_ring_h[r] = halloc<uint8_t>(80);
        eo_cpu_ring_h[r] = halloc<float>(32 * 768);
    }
    am_h = halloc<int32_t>(16);
    ed_upd_h = halloc<ExpDev>(2 * kPromoPin);
    cpu_moe = new CpuMoePool(has_e8p ? tens.at("sq.e8p_tables").host : nullptr);
    dyn_cache = std::getenv("NCSY_NO_DYN_CACHE") == nullptr;
    if (const char* e = std::getenv("NCSY_ADAPTIVE_CACHE")) adaptive_cache = std::atoi(e) != 0;
    if (const char* e = std::getenv("NCSY_HEAT_HALF")) heat_half = std::max(16.0, std::atof(e));
    if (const char* e = std::getenv("NCSY_PROMO_STEP")) promo_step = std::max(0, std::min(static_cast<int>(kPromoPin), std::atoi(e)));
    if (const char* e = std::getenv("NCSY_PROMO_BULK")) promo_bulk = std::max(0, std::atoi(e));
    if (!o.dmtp5.empty()) {
        bool mtp_ok = false;
        std::string mtp_err;
        try {
            hfin_raw = dalloc<float>(static_cast<size_t>(CH) * D);
            mtp_ok = mtp_load(*this, o.dmtp5);
            if (!mtp_ok) mtp_err = "unsupported or invalid drafter pack";
        } catch (const std::exception& ex) {
            mtp_ok = false;
            mtp_err = ex.what();
        }
        if (!mtp_ok) {
            std::fprintf(stderr, "[ncsy] WARNING: drafter failed to load (%s: %s); continuing without speculative drafting\n",
                         o.dmtp5.c_str(), mtp_err.c_str());
            mtp.loaded = false;
            if (hfin_raw) { sycl::free(hfin_raw, q); hfin_raw = nullptr; }
        }
    } else if (o.alloc_rb) {
        if (mtp_init_rollback(*this)) {
            std::fprintf(stderr, "[ncsy] GPU%d GDP rollback buffers ready (%d tensors, %d slots)\n",
                         dev_idx, mtp.n_rb, MtpState::HIST_SLOTS);
        }
    }
    {
        size_t bad_al = 0;
        for (auto& e : ents) if (e.w2_off % 8) ++bad_al;
        g_multi_lc = bad_al == 0 && !std::getenv("NCSY_OLD_MULTI");
        std::fprintf(stderr, "[ncsy] lane-contiguous expert GEMV: %s (slabs with w2_off %% 8 != 0: %zu)\n", g_multi_lc ? "on" : "off", bad_al);
    }
    if (is_gguf) {
        uniform_flags = !ents.empty();
    } else {
        uniform_flags = !ents.empty();
        for (auto& e : ents) if (e.flags != 3) uniform_flags = false;
    }
    std::fprintf(stderr, "[ncsy] expert flags uniform (%s): %d\n", is_gguf ? "GGUF unrotated" : "FWHT on w1 and w2", uniform_flags ? 1 : 0);
    if (o.parallel > 1) alloc_extra_slots();
    double fg = free_gib();
    double budget = fg > 0 ? fg - o.reserve_gib : 20.0;
    if (o.pool_gib >= 0) budget = std::min(budget, o.pool_gib);
    if (o.vram_gib > 0) budget = std::min(budget, o.vram_gib - tracked_bytes / 1073741824.0);
    {
        // Enforce safe physical VRAM cap during kv_grow_ensure() / restore_trimmed_expert_chunks() even when
        // o.vram_gib == 0 OOTB (on Windows WDDM, aligned_alloc_device silently spills into shared RAM instead of throwing!).
        const double phys_cap_gib = std::max(0.0, tracked_bytes / 1073741824.0 + std::max(0.0, fg - o.reserve_gib));
        const double eff_cap_gib = (o.vram_gib > 0.0) ? std::min(o.vram_gib, phys_cap_gib) : phys_cap_gib;
        vram_cap_bytes = static_cast<size_t>(eff_cap_gib * 1073741824.0);
    }
    std::fprintf(stderr, "[ncsy] VRAM free %.2f GiB after trunk+state+buffers (tracked %.2f GiB, cap %.2f GiB); expert pool budget %.2f GiB\n",
                 fg, tracked_bytes / 1073741824.0, vram_cap_bytes / 1073741824.0, budget);

    // Lossless R4 VRAM-headroom upgrade for whole GGUF MoE layers when 100% of experts fit in VRAM with spare headroom!
    if (is_gguf && !ents.empty() && budget > 0.1 && !std::getenv("NCSY_NO_R4") && !(o.vram_gib > 0.0 && o.vram_gib <= 14.0)) {
        const size_t bud_bytes = static_cast<size_t>(budget * 1073741824.0);
        size_t tot_soa = 0;
        for (size_t i = 0; i < ents.size(); ++i) tot_soa += (static_cast<size_t>(ents[i].body_bytes) + 15u) & ~size_t(15u);
        if (bud_bytes > tot_soa + (128u << 20)) {
            size_t spare = bud_bytes - tot_soa - (128u << 20);
            auto prio = [](int wc) {
                switch (wc) {
                    case C_IQ1_S: return 650; case C_IQ1_M: return 600; case C_IQ2_XXS: return 500; case C_IQ2_XS: return 450;
                    case C_IQ2_S: return 400; case C_IQ3_XXS: return 350; case C_IQ3_S: return 300;
                    default: return 0;
                }
            };
            std::vector<size_t> slots(moe_lids.size());
            std::iota(slots.begin(), slots.end(), 0);
            std::stable_sort(slots.begin(), slots.end(), [&](size_t a, size_t b) {
                const int pa = prio(ents[a * 512].w1_code) + prio(ents[a * 512].w2_code);
                const int pb = prio(ents[b * 512].w1_code) + prio(ents[b * 512].w2_code);
                return pa > pb;
            });
            int n_r4_layers = 0;
            for (size_t sl : slots) {
                const ExpertEntry& e = ents[sl * 512];
                const int r4_1 = r4_code_for(e.w1_code);
                const int r4_2 = r4_code_for(e.w2_code);
                if (r4_1 < 0 && r4_2 < 0) continue;
                const int nc1 = (r4_1 >= 0) ? r4_1 : soa_code_for(e.w1_code);
                const int nc2 = (r4_2 >= 0) ? r4_2 : soa_code_for(e.w2_code);
                const uint32_t b1 = static_cast<uint32_t>(iq_mat_bytes(nc1, 4096, 768));
                const uint32_t b2 = static_cast<uint32_t>(iq_mat_bytes(nc2, 768, 4096));
                const uint32_t nw2o = (b1 + 63u) & ~63u;
                const uint32_t ntot = nw2o + ((b2 + 63u) & ~63u);
                const size_t old_abb = (static_cast<size_t>(e.body_bytes) + 15u) & ~size_t(15u);
                const size_t new_abb = (static_cast<size_t>(ntot) + 15u) & ~size_t(15u);
                const size_t delta = (new_abb > old_abb) ? (new_abb - old_abb) * 512u : 0u;
                if (delta <= spare) {
                    layer_w1_code[sl] = nc1;
                    layer_w2_code[sl] = nc2;
                    layer_w2_off[sl] = nw2o;
                    layer_gpu_bytes[sl] = ntot;
                    spare -= delta;
                    ++n_r4_layers;
                }
            }
            if (n_r4_layers > 0) {
                std::fprintf(stderr, "[ncsy] [R4 headroom] upgraded %d/%zu MoE layers to lossless R4_SOA16 (%.2f GiB spare left)\n",
                             n_r4_layers, moe_lids.size(), spare / 1073741824.0);
            }
        }
    }

    auto gpu_slab_bytes = [&](int i) -> size_t {
        return is_gguf ? static_cast<size_t>(layer_gpu_bytes[static_cast<size_t>(i / 512)]) : static_cast<size_t>(ents[static_cast<size_t>(i)].body_bytes);
    };

    // Traffic-density ordering (p_hit / slab_bytes): packs maximum hit mass per byte into VRAM, pinned RAM, and pageable RAM.
    // Fallback when all experts carry a uniform (or missing) prior: interleave round-robin across layers so no large-slab layer is starved.
    float p_min = prior.empty() ? 0.f : prior[0];
    float p_max = p_min;
    for (size_t i = 1; i < prior.size(); ++i) {
        if (prior[i] < p_min) p_min = prior[i];
        if (prior[i] > p_max) p_max = prior[i];
    }
    const bool uniform_prior = (p_max <= 0.f) || ((p_max - p_min) <= 1e-7f * std::max(1.0f, p_max));
    auto density_cmp = [&](int a, int b) {
        if (uniform_prior) {
            const int ea = a % 512, eb = b % 512;
            if (ea != eb) return ea < eb;
            return (a / 512) < (b / 512);
        }
        const size_t ba = gpu_slab_bytes(a), bb = gpu_slab_bytes(b);
        const double da = ba ? (static_cast<double>(prior[a]) / static_cast<double>(ba)) : 0.0;
        const double db = bb ? (static_cast<double>(prior[b]) / static_cast<double>(bb)) : 0.0;
        if (da != db) return da > db;
        return prior[a] > prior[b];
    };
    exp_slot_idx.assign(ents.size(), -1);
    exp_miss_cnt.assign(ents.size(), 0);
    exp_in_promo.assign(ents.size(), 0);

    if (!ents.empty() && budget > 0.1) {
        std::vector<int> order(ents.size());
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), density_cmp);
        const size_t bud = static_cast<size_t>(budget * 1073741824.0);

        if (!is_gguf && i8pf && !no_xmx && !std::getenv("NCSY_NO_PP_POOL")) {
            int want_pp = (CH < 4096 && budget >= 14.0) ? 4096 : ((CH < 2048 && budget >= 7.0) ? 2048 : 0);
            if (const char* ep = std::getenv("NCSY_PP_CHUNK")) want_pp = std::atoi(ep);
            if (want_pp > CH) {
                const size_t need = pp_bind_arena(nullptr, want_pp, false);
                if (need + (2ull << 30) <= bud) {
                    try {
                        pp_arena = dalloc<uint8_t>(need);
                        pp_arena_bytes = need;
                        pp_chunk = want_pp;
                        std::fprintf(stderr, "[ncsy] [pp-pool] borrowable tail arena ready: CH_PP=%d (%.2f GiB, decode CH=%d)\n",
                                     pp_chunk, pp_arena_bytes / 1073741824.0, CH);
                    } catch (...) {
                        pp_arena = nullptr;
                        pp_arena_bytes = 0;
                        pp_chunk = 0;
                    }
                }
            }
        }

        const size_t hot_bud = (bud > pp_arena_bytes) ? (bud - pp_arena_bytes) : 0;
        const size_t chunk_sz = 64u << 20;
        uint8_t* cur_chunk = nullptr;
        size_t used = 0, cap = 0, chunk_alloc_bytes = 0;
        size_t pp_used = 0;
        bool in_pp_tail = false;
        std::vector<int> vram_list;
        vram_list.reserve(ents.size());
        for (int i : order) {
            if (layer_end >= 0) {
                const int slot = i / 512;
                bool owned = true;
                if (slot >= 0 && slot < static_cast<int>(moe_lids.size())) {
                    const int mlid = moe_lids[slot];
                    owned = false;
                    for (size_t bi = 0; bi < lids.size(); ++bi) {
                        if (lids[bi] == mlid) { owned = owns_layer_idx(static_cast<int>(bi)); break; }
                    }
                }
                if (!owned) continue;
            }
            const size_t bb = gpu_slab_bytes(i);
            const size_t abb = (bb + 15) & ~static_cast<size_t>(15);
            uint8_t* dst = nullptr;
            if (!in_pp_tail) {
                if (!cur_chunk || used + abb > cap) {
                    // Issue #12329: budget against actual allocated chunk bytes (not sum of packed slabs)
                    // so per-chunk tail slack never overshoots hot_bud / --vram-gib.
                    const size_t rem_bud = (hot_bud > chunk_alloc_bytes) ? (hot_bud - chunk_alloc_bytes) : 0;
                    cur_chunk = nullptr;
                    if (rem_bud >= abb) {
                        size_t req = std::min(chunk_sz, rem_bud);
                        while (req >= abb) {
                            try { cur_chunk = dalloc<uint8_t>(req); cap = req; used = 0; break; } catch (...) {
                                if (req == abb) break;
                                req = std::max(abb, req / 2);
                            }
                        }
                    }
                    if (cur_chunk) {
                        chunk_alloc_bytes += cap;
                        exp_pool_chunks.push_back(ExpPoolChunk{cur_chunk, cap, false, {}});
                    } else {
                        in_pp_tail = true;
                    }
                }
                if (cur_chunk && used + abb <= cap) {
                    dst = cur_chunk + used;
                    used += abb;
                }
            }
            if (!dst && pp_arena && pp_used + abb <= pp_arena_bytes) {
                in_pp_tail = true;
                dst = pp_arena + pp_used;
                pp_used += abb;
            }
