// q36_kv_stream.cuh - three-tier KV store for the qwen35moe engine (W26, our file).
//
// Tiers: VRAM (resident layers) -> pinned mapped RAM (authoritative UVA copy of the rest) ->
// SSD file (O_DIRECT swap for layers beyond the RAM budget; profile auto-detected sata3/nvme).
// The upstream engine only calls: configure() once before alloc_session, alloc_layer() instead
// of the device allocation, and touch(li) at the top of layer().  With the flag off every call
// falls through to the stock device allocation and nothing changes.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::qwen35::kvstream {

struct Store {
    // --- configuration (set once per process, before alloc_session) ---
    bool on = false;
    int n_attn = 0;
    int n_resident = 0;      // R: layers kept in VRAM
    int n_host = 0;          // S = n_attn - R: layers whose KV lives in RAM (or on SSD)
    int n_ram_slots = 0;     // host layers that own a pinned RAM slot
    int n_ssd = 0;           // host layers served from the SSD tier through the staging slot
    size_t layer_bytes = 0;  // K+V of one layer
    bool no_graph = false;   // SSD tier needs the host hooks at every step -> graphs off
    std::string ssd_profile = "off";
    double ssd_mb_s = 0.0;
    std::string ssd_dir;

    enum Kind { NON_ATTN = 0, VRAM = 1, RAM_SLOT = 2, SSD = 3 };
    std::vector<unsigned char> kind;
    int attn_seen = 0;
    int host_seen = 0;

    struct Slot { void* host = nullptr; void* dev = nullptr; };
    std::vector<Slot> ram_slots;
    Slot staging;
    int staging_owner = -1;

#ifdef _WIN32
    HANDLE ssd_handle = INVALID_HANDLE_VALUE;
#else
    int ssd_fd = -1;
#endif

    // ---------------------------------------------------------------- helpers
    static size_t align4k(size_t v) { return (v + 4095u) & ~size_t(4095u); }

    static bool mapped_alloc(size_t bytes, Slot& out) {
        out = Slot();
        bytes = align4k(bytes);
#ifdef _WIN32
        void* host = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        if (!host) return false;
        if (cudaHostRegister(host, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable) != cudaSuccess) {
            cudaGetLastError();
            VirtualFree(host, 0, MEM_RELEASE);
            return false;
        }
#else
        void* host = nullptr;
        if (cudaHostAlloc(&host, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
#endif
        void* dev = nullptr;
        if (cudaHostGetDevicePointer(&dev, host, 0) != cudaSuccess) { cudaGetLastError(); dev = host; }
        out.host = host;
        out.dev = dev;
        return true;
    }

    static void mapped_free(Slot& s) {
        if (!s.host) return;
#ifdef _WIN32
        cudaHostUnregister(s.host);
        VirtualFree(s.host, 0, MEM_RELEASE);
#else
        cudaFreeHost(s.host);
#endif
        s = Slot();
    }

    // ------------------------------------------------------------ SSD file I/O
    bool ssd_open(const std::string& dir) {
        ssd_dir = dir;
        std::string path = dir;
        if (!path.empty() && path.back() != '/' && path.back() != '\\') path += '/';
        path += "strata-q36-kvswap.bin";
#ifdef _WIN32
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring wpath((size_t) (wlen > 0 ? wlen : 0), L'\0');
        if (wlen > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wlen);
        ssd_handle = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                                 OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH,
                                 nullptr);
        return ssd_handle != INVALID_HANDLE_VALUE;
#else
        ssd_fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0600);
        return ssd_fd >= 0;
#endif
    }

    void ssd_close() {
#ifdef _WIN32
        if (ssd_handle != INVALID_HANDLE_VALUE) { CloseHandle(ssd_handle); ssd_handle = INVALID_HANDLE_VALUE; }
#else
        if (ssd_fd >= 0) { ::close(ssd_fd); ssd_fd = -1; }
#endif
    }

    bool ssd_io(uint64_t off, void* buf, size_t len, bool write) {
        size_t alen = align4k(len);
        if (off % 4096) return false;
#ifdef _WIN32
        if (ssd_handle == INVALID_HANDLE_VALUE) return false;
        OVERLAPPED ov;
        std::memset(&ov, 0, sizeof(ov));
        uint64_t o = off;
        ov.Offset = (DWORD) (o & 0xffffffffu);
        ov.OffsetHigh = (DWORD) (o >> 32);
        DWORD done = 0;
        BOOL ok = write ? WriteFile(ssd_handle, buf, (DWORD) alen, &done, &ov)
                        : ReadFile(ssd_handle, buf, (DWORD) alen, &done, &ov);
        return ok && done == (DWORD) alen;
#else
        if (ssd_fd < 0) return false;
        ssize_t n = write ? ::pwrite(ssd_fd, buf, alen, (off_t) off) : ::pread(ssd_fd, buf, alen, (off_t) off);
        return n == (ssize_t) alen;
#endif
    }

    // Sequential probe of the device class: a 32 MiB O_DIRECT write + two reads.  The probe buffer is
    // ordinary (not pinned/mapped) memory: the mapped host buffers above measure ~6x slower under O_DIRECT
    // on this host (40 MB/s against 250 MB/s on the same SATA SSD), which would misclassify an NVMe.
    void ssd_probe() {
        if (ssd_profile != "auto") return;
        const size_t chunk = 32ull << 20;
#ifdef _WIN32
        void* raw = VirtualAlloc(nullptr, chunk, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
        void* raw = std::aligned_alloc(4096, chunk);
#endif
        if (!raw) { ssd_profile = "sata3"; return; }
        std::memset(raw, 0x5a, chunk);
        bool ok = ssd_io(0, raw, chunk, true);
        auto t1 = std::chrono::steady_clock::now();
        for (int r = 0; r < 2 && ok; ++r) ok = ssd_io(0, raw, chunk, false);
        auto t2 = std::chrono::steady_clock::now();
#ifdef _WIN32
        VirtualFree(raw, 0, MEM_RELEASE);
#else
        std::free(raw);
#endif
        if (!ok) { ssd_profile = "sata3"; return; }
        size_t done = chunk * 2;
        double secs = std::chrono::duration<double>(t2 - t1).count();
        ssd_mb_s = secs > 0 ? (double) done / secs / 1e6 : 0.0;
        ssd_profile = ssd_mb_s >= 500.0 ? "nvme" : "sata3";
    }

    // --------------------------------------------------------------- planning
    void configure(int resident_layers, int ram_mib, const std::string& profile, const std::string& dir,
                   int64_t ctx, int kv_type_int, size_t kv_b, int n_attn_, size_t free_bytes, int n_sess) {
        on = true;
        if (n_sess > 1) {
            std::fprintf(stderr, "strata-q36: --kv-stream is not supported with --batch (n_sess=%d)\n", n_sess);
            std::exit(1);
        }
        if (kv_b == 0) {
            std::fprintf(stderr, "strata-q36: --kv-stream needs a quantized KV (--kv-type fp8|q8_0|q5_1|q5_0|q4_0), not fp32\n");
            std::exit(1);
        }
        (void) kv_type_int;
        n_attn = n_attn_;
        layer_bytes = kv_b * 2;
        const size_t reserve = 1024ull << 20;   // leaves room for the 0.80 GiB prompt staging pair and buffers
        int r_auto = (free_bytes > reserve) ? (int) ((free_bytes - reserve) / layer_bytes) : 0;
        int R = resident_layers >= 0 ? resident_layers : r_auto;
        if (R > n_attn) R = n_attn;
        if (R < 0) R = 0;
        n_resident = R;
        n_host = n_attn - R;
        size_t host_bytes = (size_t) n_host * layer_bytes;
        size_t ram_bytes = ram_mib > 0 ? (size_t) ram_mib << 20 : host_bytes;
        int slots = layer_bytes ? (int) (ram_bytes / layer_bytes) : 0;
        if (slots > n_host) slots = n_host;
        if (slots < 0) slots = 0;
        n_ram_slots = slots;
        n_ssd = n_host - n_ram_slots;
        if (n_ssd > 0 && dir.empty()) {
            std::fprintf(stderr, "strata-q36: --kv-stream: %d host layers do not fit in %d MiB of RAM; "
                         "pass --kv-ssd-dir DIR (or STRATA_Q36_KV_SSD_DIR) for the SSD tier\n", n_ssd, ram_mib);
            std::exit(1);
        }
        for (int i = 0; i < n_ram_slots; ++i) {
            Slot s;
            if (!mapped_alloc(layer_bytes, s)) {
                std::fprintf(stderr, "strata-q36: --kv-stream: cannot pin %d MiB of host KV (slot %d of %d)\n",
                             (int) ((layer_bytes + (1 << 20) - 1) >> 20), i + 1, n_ram_slots);
                std::exit(1);
            }
            ram_slots.push_back(s);
        }
        if (n_ssd > 0) {
            if (!mapped_alloc(layer_bytes, staging)) {
                std::fprintf(stderr, "strata-q36: --kv-stream: cannot pin the SSD staging slot (%d MiB)\n",
                             (int) ((layer_bytes + (1 << 20) - 1) >> 20));
                std::exit(1);
            }
            if (!ssd_open(ssd_dir)) {
                std::fprintf(stderr, "strata-q36: --kv-stream: cannot open the swap file under %s (O_DIRECT)\n",
                             ssd_dir.c_str());
                std::exit(1);
            }
            ssd_profile = profile.empty() ? "auto" : profile;
            if (ssd_profile == "auto") ssd_probe();
            no_graph = true;
        }
        std::fprintf(stderr, "strata-q36: kv-stream on: units=%lld MiB/layer, VRAM %d, RAM %d, SSD %d%s%s (ctx %lld)\n",
                     (long long) ((layer_bytes + (1 << 20) - 1) >> 20), n_resident, n_ram_slots, n_ssd,
                     n_ssd > 0 ? ", profile " : "", n_ssd > 0 ? ssd_profile.c_str() : "",
                     (long long) ctx);
        if (n_ssd > 0 && ssd_mb_s > 0.0)
            std::fprintf(stderr, "strata-q36: kv-stream: ssd probe %.0f MiB/s -> %s\n", ssd_mb_s, ssd_profile.c_str());
    }

    // ------------------------------------------------------- per-layer pointers
    // Returns the device-visible K pointer for layer li; the next call for the same li returns V.
    void* alloc_layer(int li, size_t bytes) {
        if (!on) { void* p = nullptr; cudaMalloc(&p, bytes); return p; }
        size_t i = (size_t) li;
        if (kind.size() <= i) kind.resize(i + 1, NON_ATTN);
        size_t lbytes = bytes * 2;
        bool first = kind[i] == NON_ATTN;
        if (first) {
            if (layer_k.size() <= i) layer_k.resize(i + 1, nullptr);
            unsigned char k;
            if (attn_seen < n_resident) {
                k = VRAM;
                void* p = nullptr;
                if (cudaMalloc(&p, lbytes) != cudaSuccess) { cudaGetLastError(); p = nullptr; }
                if (!p) {
                    std::fprintf(stderr, "strata-q36: kv-stream: cudaMalloc of layer %d (%zu MiB) failed\n", li,
                                 lbytes >> 20);
                    std::exit(1);
                }
                kind[i] = VRAM;
                layer_k[i] = p;
                ++attn_seen;
                return p;
            }
            int hidx = host_seen++;
            if (hidx < n_ram_slots) {
                k = RAM_SLOT;
                kind[i] = k;
                layer_k[i] = ram_slots[(size_t) hidx].dev;
            } else {
                k = SSD;
                kind[i] = k;
                layer_k[i] = staging.dev;
            }
            ++attn_seen;
            return layer_k[i];
        }
        return (char*) layer_k[i] + bytes;
    }

    std::vector<void*> layer_k;

    void set_non_attn(int li) {
        size_t i = (size_t) li;
        if (kind.size() <= i) kind.resize(i + 1, NON_ATTN);
    }

    // Called at the top of layer(): SSD tier swaps the staging slot to this layer.
    void touch(int li) {
        if (!on || n_ssd == 0) return;
        size_t i = (size_t) li;
        if (i >= kind.size() || kind[i] != SSD) return;
        if (staging_owner == li) return;
        if (on_disk.size() < kind.size()) on_disk.resize(kind.size(), 0);
        if (cudaDeviceSynchronize() != cudaSuccess) cudaGetLastError();
        if (staging_owner >= 0) {
            if (!ssd_io((uint64_t) staging_owner * align4k(layer_bytes), staging.host, layer_bytes, true)) {
                std::fprintf(stderr, "strata-q36: kv-stream: SSD write of layer %d failed\n", staging_owner);
                std::exit(1);
            }
            on_disk[(size_t) staging_owner] = 1;
        }
        if (on_disk[i]) {
            if (!ssd_io((uint64_t) li * align4k(layer_bytes), staging.host, layer_bytes, false)) {
                std::fprintf(stderr, "strata-q36: kv-stream: SSD read of layer %d failed\n", li);
                std::exit(1);
            }
        }
        staging_owner = li;
    }

    std::vector<unsigned char> on_disk;

    std::string summary() const {
        if (!on) return "off";
        char buf[160];
        if (n_ssd > 0)
            std::snprintf(buf, sizeof(buf), "kv-stream: VRAM %d + RAM %d + SSD %d layers (%s, %.0f MiB/s)",
                          n_resident, n_ram_slots, n_ssd, ssd_profile.c_str(), ssd_mb_s);
        else
            std::snprintf(buf, sizeof(buf), "kv-stream: VRAM %d + pinned RAM %d layers, %d MiB per layer",
                          n_resident, n_ram_slots, (int) ((layer_bytes + (1 << 20) - 1) >> 20));
        return std::string(buf);
    }

    ~Store() {
        if (!on) return;
        for (Slot& s : ram_slots) mapped_free(s);
        mapped_free(staging);
        ssd_close();
    }
};

inline Store& store() {
    static Store s;
    return s;
}

}  // namespace strata::qwen35::kvstream
