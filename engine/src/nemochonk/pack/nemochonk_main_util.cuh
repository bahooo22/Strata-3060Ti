// pack: nemochonk_main_util.cuh - part 01 of the nemochonk_main split. pack tool utils: timers, host memory query, tiny JSON accessors
// =============================================================================
// engine/src/nemochonk/nemochonk_main.cpp
//
// `strata-nemochonk` — First-Party Strata C++20 Runtime, Diagnostics, Planner,
// Self-Test, Micro-Benchmark & OpenAI-Compatible Serving Executable for
// `NemoChonk-Nano-95B-A7B` (`.strata v1.2 / v3.1`, `DMTP-5`, `Bitplane Head`).
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"
#include "strata/nemochonk/nemochonk_bitplane_head.hpp"
#include "strata/nemochonk/nemochonk_spec_graph.hpp"
#include "strata/nemochonk/nemochonk_sampler.hpp"
#include "strata/nemochonk/nemochonk_pack_verifier.hpp"
#include "strata/nemochonk/nemochonk_tekken.hpp"
#include "strata/nemochonk/nemochonk_suffix_drafter.hpp"
#include "strata/nemochonk/nemochonk_grammar_mask.hpp"
#include "strata/nemochonk/nemochonk_prefix_cache.hpp"
#include "strata/nemochonk/nemochonk_tier1_accel.hpp"
#include "strata/nemochonk/nemochonk_ep_multigpu.hpp"

// Optional integration headers when compiled as part of the full multi-worker tree
#if defined(__has_include)
#  if __has_include("strata/nemochonk/nemochonk_file.hpp")
#    define STRATA_NC_HAS_FILE_HDR 1
#  else
#    define STRATA_NC_HAS_FILE_HDR 0
#  endif
#  if __has_include("strata/nemochonk/nemochonk_engine.hpp")
#    include "strata/nemochonk/nemochonk_engine.hpp"
#    define STRATA_NC_HAS_ENGINE 1
#  else
#    define STRATA_NC_HAS_ENGINE 0
#  endif
#else
#  define STRATA_NC_HAS_FILE_HDR 0
#  define STRATA_NC_HAS_ENGINE 0
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <windows.h>
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <unistd.h>
#endif

namespace strata::nemochonk::cli {

inline constexpr const char* kStrataNemochonkVersion = "0.2.33";

// -----------------------------------------------------------------------------
// 1. Platform Probes & Lightweight Helpers
// -----------------------------------------------------------------------------
inline double now_sec() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

struct HostMemoryInfo {
    uint64_t total_bytes = 0ull;
    uint64_t avail_bytes = 0ull;
};

inline HostMemoryInfo query_host_memory() noexcept {
    HostMemoryInfo info{};
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        info.total_bytes = static_cast<uint64_t>(ms.ullTotalPhys);
        info.avail_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
    }
#elif defined(__linux__)
    if (FILE* fp = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        unsigned long long kb_tot = 0, kb_avail = 0, kb_free = 0;
        while (std::fgets(line, sizeof(line), fp) != nullptr) {
            unsigned long long v = 0;
            if (std::sscanf(line, "MemTotal: %llu kB", &v) == 1) kb_tot = v;
            else if (std::sscanf(line, "MemAvailable: %llu kB", &v) == 1) kb_avail = v;
            else if (std::sscanf(line, "MemFree: %llu kB", &v) == 1) kb_free = v;
        }
        std::fclose(fp);
        info.total_bytes = kb_tot * 1024ull;
        info.avail_bytes = (kb_avail > 0 ? kb_avail : kb_free) * 1024ull;
    }
#endif
    return info;
}

inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16u);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline bool json_find_key_pos(std::string_view json, std::string_view key, size_t& out_val_pos) noexcept {
    const std::string needle = "\"" + std::string(key) + "\"";
    bool in_str = false;
    bool esc = false;
    for (size_t i = 0u; i < json.size(); ++i) {
        const char ch = json[i];
        if (in_str) {
            if (esc) esc = false;
            else if (ch == '\\') esc = true;
            else if (ch == '"') in_str = false;
            continue;
        }
        if (ch == '"') {
            if (i + needle.size() <= json.size() && json.substr(i, needle.size()) == needle) {
                size_t p = i + needle.size();
                while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\n' || json[p] == '\r')) ++p;
                if (p < json.size() && json[p] == ':') {
                    ++p;
                    while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\n' || json[p] == '\r')) ++p;
                    out_val_pos = p;
                    return true;
                }
            }
            in_str = true;
        }
    }
    return false;
}

inline bool json_get_string(std::string_view json, std::string_view key, std::string& out) {
    size_t p = 0u;
    if (!json_find_key_pos(json, key, p) || p >= json.size() || json[p] != '"') return false;
    ++p;
    out.clear();
    bool esc = false;
    while (p < json.size()) {
        const char c = json[p++];
        if (esc) {
            switch (c) {
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default:  out.push_back(c); break;
            }
            esc = false;
        } else if (c == '\\') {
            esc = true;
        } else if (c == '"') {
            return true;
        } else {
            out.push_back(c);
        }
    }
    return false;
}

inline bool json_get_double(std::string_view json, std::string_view key, double& out) noexcept {
    size_t p = 0u;
    if (!json_find_key_pos(json, key, p) || p >= json.size()) return false;
    char* end = nullptr;
    const std::string sub(json.substr(p, std::min<size_t>(64u, json.size() - p)));
    const double v = std::strtod(sub.c_str(), &end);
    if (end == sub.c_str() || !std::isfinite(v)) return false;
    out = v;
    return true;
}

inline bool json_get_bool(std::string_view json, std::string_view key, bool& out) noexcept {
    size_t p = 0u;
    if (!json_find_key_pos(json, key, p) || p >= json.size()) return false;
    if (json.substr(p, 4u) == "true")  { out = true;  return true; }
    if (json.substr(p, 5u) == "false") { out = false; return true; }
    return false;
}

inline std::string extract_last_user_message(std::string_view body) {
    size_t p = body.rfind("\"role\"");
    if (p == std::string_view::npos) {
        std::string prompt;
        (void)json_get_string(body, "prompt", prompt);
        return prompt;
    }
    while (p != std::string_view::npos) {
        std::string role;
        if (json_get_string(body.substr(p), "role", role) && role == "user") {
            std::string content;
            if (json_get_string(body.substr(p), "content", content)) {
                return content;
            }
        }
        if (p == 0u) break;
        p = body.rfind("\"role\"", p - 1u);
    }
    std::string fallback;
    (void)json_get_string(body, "content", fallback);
    return fallback;
}

inline KvCacheFormat parse_kv_format(std::string_view s, bool& ok) noexcept {
    ok = true;
    if (s == "fp8" || s == "FP8" || s == "fp8_e4m3") return KvCacheFormat::FP8_E4M3;
    if (s == "k8v4" || s == "K8V4" || s == "k8v4_paged") return KvCacheFormat::K8V4_Paged;
    if (s == "bf16" || s == "BF16") return KvCacheFormat::BF16_Exact;
    ok = false;
    return KvCacheFormat::FP8_E4M3;
}

inline const char* kv_format_name(KvCacheFormat fmt) noexcept {
    switch (fmt) {
        case KvCacheFormat::FP8_E4M3:   return "fp8";
        case KvCacheFormat::K8V4_Paged: return "k8v4";
        case KvCacheFormat::BF16_Exact: return "bf16";
    }
    return "fp8";
}

// -----------------------------------------------------------------------------
// 2. `--help` & `--version`
// -----------------------------------------------------------------------------
inline void print_usage(const char* argv0) {
    std::printf(
        "strata-nemochonk %s — Strata NemoChonk-Nano-95B-A7B (.strata v1.2/v3.1) Engine\n"
        "\n"
        "Usage:\n"
        "  %s --version\n"
        "  %s --help\n"
        "  %s --doctor [--json]\n"
        "  %s --verify-pack --model FILE [--verify-sha256] [--json]\n"
        "  %s --gpu-plan [--json] [--ep 1|2|4] --model FILE [plan options]\n"
        "  %s --selftest\n"
        "  %s --bench [--json]\n"
        "  %s serve --model FILE [serve options]\n"
        "\n"
        "Plan / Diagnostics Options:\n"
        "  --model FILE                 Path to .strata v1.2/v3.1 model container\n"
        "  --dmtp5 FILE                 Optional DMTP-5 companion drafter .strata\n"
        "  --tokenizer FILE             Optional tekken.json tokenizer path\n"
        "  --verify-sha256              Verify full streaming SHA-256 digests in --verify-pack\n"
        "  --ep 1|2|4                   Disjoint Latent-768 Expert-Parallel world size (default: 1)\n"
        "  --vram-gib F                 Override probed/assumed GPU VRAM per card (GiB)\n"
        "  --ram-gib F                  Override probed/assumed host RAM (GiB)\n"
        "  --json                       Emit machine-readable JSON output\n"
        "\n"
        "Serve Options:\n"
        "  --host ADDR                  Bind address (default: 127.0.0.1)\n"
        "  --port N                     OpenAI API & metrics port (default: 8080)\n"
        "  --web-port N                 Optional secondary web status/metrics port (0=off)\n"
        "  --max-running 1..8           Max continuous-batching slots C1..C8 (default: 4)\n"
        "  --max-context N              Max KV context length in tokens (default: 131072)\n"
        "  --kv fp8|k8v4|bf16           DSA KV cache precision (default: fp8)\n"
        "  --kv-pool on|full|N          KV pool sizing policy or explicit token capacity\n"
        "  --kv-host SIZE|auto          Host RAM KV swap pool (e.g. auto, 0, 8192M, 16G)\n"
        "  --prefix-cache-mib N         Radix BF16 GDP + CoW DSA prefix cache budget MiB (default: 1024)\n"
        "  --sam-draft on|off           0-VRAM Suffix-Automaton LiteTree drafter/graft (default: on)\n"
        "  --tier auto|vram|hybrid|nvme Memory placement tier (default: auto)\n"
        "  --tier-pool on|off|auto|N    Expert swap pool policy (default: auto)\n"
        "  --vram-elastic               Enable elastic segmented VRAM cache resize\n"
        "  --peer-ampere                Enable Ampere P2P / tuned PCIe dispatch policy\n"
        "  --expert-profile-save FILE   Export STRP expert residency profile to FILE\n"
        "  --script-filter off|auto|strict  Tekken UnicodeScriptGuard mode (default: auto)\n"
        "  --thinking-max-codeblocks N  Close runaway thinking after N fenced code blocks\n"
        "  --health-loading 200|503     HTTP code returned by /health while loading (default: 503)\n",
        kStrataNemochonkVersion, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0
    );
}

// -----------------------------------------------------------------------------
// 3. `--doctor [--json]`
// -----------------------------------------------------------------------------
inline int cmd_doctor(bool as_json) {
    const unsigned int hw_threads = std::max(1u, std::thread::hardware_concurrency());
    const HostMemoryInfo mem = query_host_memory();
    const double total_gib = static_cast<double>(mem.total_bytes) / 1073741824.0;
    const double avail_gib = static_cast<double>(mem.avail_bytes) / 1073741824.0;

#if defined(NEMOCHONK_SIM_GPU)
    const TargetArchFamily arch = TargetArchFamily::HostSimGpu;
    const char* gpu_mode = "sim_gpu";
#elif defined(__CUDACC__)
    const TargetArchFamily arch = TargetArchFamily::CudaBlackwellSm100_120;
    const char* gpu_mode = "cuda";
#elif defined(__HIPCC__)
    const TargetArchFamily arch = TargetArchFamily::HipRdna4Gfx1201;
    const char* gpu_mode = "hip";
#else
    const TargetArchFamily arch = TargetArchFamily::HostSimGpu;
    const char* gpu_mode = "host_c++20";
#endif

    const bool ram_ok = (mem.total_bytes == 0ull) || (total_gib >= 16.0);
    if (as_json) {
        std::printf(
            "{\n"
            "  \"ok\": %s,\n"
            "  \"engine\": \"strata-nemochonk\",\n"
            "  \"version\": \"%s\",\n"
            "  \"target_arch\": \"%s\",\n"
            "  \"backend_mode\": \"%s\",\n"
            "  \"cpu_threads\": %u,\n"
            "  \"host_ram_total_bytes\": %llu,\n"
            "  \"host_ram_avail_bytes\": %llu,\n"
            "  \"host_ram_total_gib\": %.2f,\n"
            "  \"host_ram_avail_gib\": %.2f,\n"
            "  \"integrations\": {\n"
            "    \"file_header\": %s,\n"
            "    \"engine_header\": %s\n"
            "  },\n"
            "  \"capabilities\": {\n"
            "    \"bitplane_4b4b_minp\": true,\n"
            "    \"bitplane_6b2b_shortlist_3cta\": true,\n"
            "    \"dmtp5_conditional_graph\": true,\n"
            "    \"dynamic_32k_ctx_head\": true,\n"
            "    \"gdp_5_75mib_ring\": true,\n"
            "    \"philox_on_gpu_verify_64b\": true,\n"
            "    \"tekken_script_filter\": true,\n"
            "    \"thinking_and_tool_guard\": true,\n"
            "    \"bucketed_shortcut_moe\": true,\n"
            "    \"radix_gdp_prefix_cache\": true,\n"
            "    \"two_stage_dsa_indexer\": true,\n"
            "    \"blackwell_mxfp4_block_scale\": true,\n"
            "    \"tekken_262k_bpe_tokenizer\": true,\n"
            "    \"zero_vram_sam_drafter\": true,\n"
            "    \"stage1_json_schema_bitmask\": true,\n"
            "    \"ep2_ep4_latent768\": true,\n"
            "    \"zero_day_pack_verifier\": true,\n"
            "    \"max_running_slots\": %u\n"
            "  }\n"
            "}\n",
            ram_ok ? "true" : "false",
            kStrataNemochonkVersion,
            target_arch_name(arch),
            gpu_mode,
            hw_threads,
            static_cast<unsigned long long>(mem.total_bytes),
            static_cast<unsigned long long>(mem.avail_bytes),
            total_gib,
            avail_gib,
            STRATA_NC_HAS_FILE_HDR ? "true" : "false",
            STRATA_NC_HAS_ENGINE ? "true" : "false",
            kMaxRunningSlots
        );
    } else {
        std::printf("Strata NemoChonk Doctor (v%s)\n", kStrataNemochonkVersion);
        std::printf("  Backend Target      : %s (%s)\n", target_arch_name(arch), gpu_mode);
        std::printf("  CPU Threads         : %u\n", hw_threads);
        std::printf("  Host RAM            : %.2f GiB available / %.2f GiB total\n", avail_gib, total_gib);
        std::printf("  Bitplane Head       : Mode 1 (4b+4b min_p) & Mode 2 (6b+2b <=3 CTAs/SM)\n");
        std::printf("  Speculative Graph   : DMTP-5 Conditional Graph + LiteTree + 5.75 MiB GDP Ring\n");
        std::printf("  On-Device Verify    : Philox4x32-10 + 64 B OnGpuVerifyPacket\n");
        std::printf("  Status              : %s\n", ram_ok ? "PASS" : "WARN (low RAM)");
    }
    return 0;
}

// -----------------------------------------------------------------------------
// 4. `--gpu-plan [--json] --model FILE`
