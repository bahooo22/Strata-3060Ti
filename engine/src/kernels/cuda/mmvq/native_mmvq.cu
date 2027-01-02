// mmvq: native_mmvq
#if defined(STRATA_PAIRED_Q8_BUILD) && STRATA_VERIFY_MAX_T == 32 && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
#include "../../../backends/cuda/paired_q8.hpp"
#endif
// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h. See docs/native-mmvq.md for exact scope.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/qwen4_sm120_ops.hpp"
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include "strata/core/sm120_fill_stats.hpp"
#endif
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#endif  // STRATA_RTX30_CUDA
#include "strata/kernels/q8_tc_exact_v2_contract.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include <atomic>
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/mmvq_wide_exact.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/kqp_cuda.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/q4_opt.hpp"
#include "../common/s26_tsum.cuh"
#if !defined(STRATA_HIP_GFX906)
#include "q8_1_il.cuh"
#endif
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_tc_exact_contract.hpp"
#include "strata/kernels/grid_pad.hpp"
#if !defined(__HIPCC__)
#include "../strata_ampere_i8.cuh"
#include "../strata_pascal_dp4a.cuh"
#endif

#include <atomic>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "../ad102_qsa.cuh"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include "strata/kernels/t32_dense_exact_contract.hpp"
#include <limits>
#include <stdexcept>
#include <type_traits>
#include "strata/kernels/q8_tc_exact_w32_contract.hpp"
#include "strata/program/batch_window_planner.hpp"
#include <string>
#include <unordered_map>
#include <cstdio>
#include <vector>
#include <atomic>
#include "strata/kernels/q6k_tc_exact_contract.hpp"

namespace strata::kernels {

bool rdna_q6k_enabled();
bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q80_dpp_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);

namespace {
#include "native_mmvq_blocks.cuh"
#include "native_mmvq_kernels_k.cuh"
#include "native_mmvq_traits.cuh"
#include "native_mmvq_multi.cuh"
#include "native_mmvq_variants.cuh"

} // namespace

bool native_q8_0_packed_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q8_PACKED");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled || q8_sm60_on();
}

bool native_q8_0_packed_eligible(int n_in, int n_out) {
    if (q8_sm60_on()) return n_in >= 128 && n_in % 32 == 0 && n_out > 0;   // the Pascal kernel takes any of them
    if (native_q8_0_soa_sm120_enabled() && native_q8_0_soa_sm120_eligible(n_in, n_out)) return true;
    if (q8_inplace_on() && native_q8_0_inplace_eligible(n_in, n_out)) return true;
    return q8_packed_shape(n_in, n_out);
}

bool native_q8_0_inplace_enabled() {
    return q8_inplace_on();
}

bool native_q8_0_inplace_eligible(int n_in, int n_out) {
#if defined(__HIPCC__)
    // HIP has no q8sm60 kernel: in place takes exactly the shapes STRATA_Q8_PACKED=1 copies, which
    // native_q8_0_packed_kernel runs for every column count
    return q8_packed_shape(n_in, n_out);
#else
    return n_in >= 128 && n_in % 32 == 0 && n_out >= q8_inplace_min_out() &&
           q8sm60::smem_bytes(q8sm60::MAX_COLS, n_in) <= q8sm60::device_max_smem();
#endif
}

bool native_q8_0_is_inplace(const void* weights) {
    const auto& reg = q8_packed_registry();
    if (reg.empty() || !weights) return false;
    const auto it = reg.find(weights);
    return it != reg.end() && static_cast<const void*>(it->second.qs) == weights;
}

bool native_q8_0_packed_lookup(const void* gguf_weights, const int8_t** qs, const void** d_half,
                               int* n_in, int* n_out) {
    auto& reg = q8_packed_registry();
    if (reg.empty() || !gguf_weights) return false;
    const auto it = reg.find(gguf_weights);
    if (it == reg.end()) return false;
    if (qs) *qs = it->second.qs;
    if (d_half) *d_half = it->second.d;
    if (n_in) *n_in = it->second.n_in;
    if (n_out) *n_out = it->second.n_out;
    return true;
}

namespace {
// packed copies made here (the head), freed by release; null: packed in place (release only unregisters it)
std::unordered_map<const void*, void*>& q8_sm60_owned() {
    static std::unordered_map<const void*, void*> owned;
    return owned;
}
bool q8_sm60_pack_impl(const void* weights, int n_in, int n_out, const char* what, bool quiet);
} // namespace

bool native_q8_0_sm60_pack(const void* weights, int n_in, int n_out, const char* what) {
    return q8_sm60_pack_impl(weights, n_in, n_out, what, false);
}
bool native_q8_0_sm60_pack_quiet(const void* weights, int n_in, int n_out, const char* what) {
    return q8_sm60_pack_impl(weights, n_in, n_out, what, true);
}

namespace {
bool q8_sm60_pack_impl(const void* weights, int n_in, int n_out, const char* what, bool quiet) {
#if defined(__HIPCC__)
    (void) weights; (void) n_in; (void) n_out; (void) what; (void) quiet;
    return false;
#else
    if (!q8_sm60_on() || !weights || !native_q8_0_packed_eligible(n_in, n_out)) return false;
    if (q8_packed_registry().count(weights)) return true;
    const std::size_t count = std::size_t(n_in / 32) * std::size_t(n_out);
    const std::size_t bytes = count * 34;
    void* packed = nullptr;
    if (cudaMalloc(&packed, bytes) != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "strata q8 sm60: no VRAM for the packed %s (%.0f MiB); it keeps the GGUF layout\n", what,
                     double(bytes) / 1048576.0);
        return false;
    }
    auto* qs = static_cast<int8_t*>(packed);
    auto* d = reinterpret_cast<half*>(qs + std::size_t(n_in) * n_out);
    q8sm60::pack_kernel<<<unsigned((count + 255) / 256), 256>>>(static_cast<const Q80Block*>(weights), qs, d, count);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaGetLastError();
        cudaFree(packed);
        std::fprintf(stderr, "strata q8 sm60: packing the %s failed; it keeps the GGUF layout\n", what);
        return false;
    }
    q8_packed_registry()[weights] = Q8Packed{qs, d, n_in, n_out};
    q8_sm60_owned()[weights] = packed;
    if (!quiet)
        std::fprintf(stderr, "strata q8 sm60: packed %s (%d x %d, %.0f MiB more VRAM)\n", what, n_out, n_in,
                     double(bytes) / 1048576.0);
    return true;
#endif
}
} // namespace

void native_q8_0_sm60_release(const void* weights) {
    auto& owned = q8_sm60_owned();
    const auto it = owned.find(weights);
    if (it == owned.end()) return;
    q8_packed_registry().erase(weights);
    if (it->second) cudaFree(it->second);
    owned.erase(it);
}

void native_q8_0_pack_host(const void* gguf_blocks, void* out, int n_in, int n_out) {
    const auto* blocks = static_cast<const Q80Block*>(gguf_blocks);
    auto* qs = static_cast<int8_t*>(out);
    auto* d = reinterpret_cast<half*>(qs + std::size_t(n_in) * n_out);
    const std::size_t count = std::size_t(n_in / 32) * n_out;
    for (std::size_t b = 0; b < count; ++b) {
        std::memcpy(qs + b * 32, blocks[b].qs, 32);
        std::memcpy(d + b, &blocks[b].d, sizeof(half));
    }
}

void native_q8_0_packed_register(const void* gguf_weights, const void* packed, int n_in, int n_out) {
    validate_pointer(gguf_weights);
    validate_pointer(packed);
    if (!native_q8_0_packed_eligible(n_in, n_out)) throw std::invalid_argument("Q8_0 packed: ineligible shape");
    const auto* qs = static_cast<const int8_t*>(packed);
    q8_packed_registry()[gguf_weights] =
        Q8Packed{qs, reinterpret_cast<const half*>(qs + std::size_t(n_in) * n_out), n_in, n_out};
}

void native_q8_0_packed_unregister(const void* gguf_weights) { q8_packed_registry().erase(gguf_weights); }

bool native_q8_0_sm60_pack_in_place(void* weights, int n_in, int n_out, const char* what) {
#if defined(__HIPCC__)
    (void) weights; (void) n_in; (void) n_out; (void) what;
    return false;
#else
    if (!q8_sm60_on() || !weights || !native_q8_0_packed_eligible(n_in, n_out)) return false;
    if (q8_packed_registry().count(weights)) return true;
    // The GGUF blocks are gone afterwards, so only where q8_packed_mmvq can never fall back to the GGUF-layout kernels
    // (every column count fits the kernel's shared-memory planes) and its 16-byte weight loads stay aligned
    if (q8sm60::smem_bytes(q8sm60::MAX_COLS, n_in) > q8sm60::MAX_SMEM || reinterpret_cast<std::uintptr_t>(weights) % 16 != 0)
        return native_q8_0_sm60_pack(weights, n_in, n_out, what);
    const std::size_t bytes = std::size_t(n_in / 32) * std::size_t(n_out) * 34;   // both layouts: 34 bytes per 32
    std::vector<uint8_t> blocks(bytes), planes(bytes);
    if (cudaMemcpy(blocks.data(), weights, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        std::fprintf(stderr, "strata q8 sm60: reading the %s failed; it keeps the GGUF layout\n", what);
        return false;
    }
    native_q8_0_pack_host(blocks.data(), planes.data(), n_in, n_out);
    if (cudaMemcpy(weights, planes.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        // a partial write leaves neither layout: put the blocks back
        const bool restored = cudaMemcpy(weights, blocks.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess;
        cudaGetLastError();
        std::fprintf(stderr, "strata q8 sm60: writing the packed %s failed; %s\n", what,
                     restored ? "it keeps the GGUF layout" : "its GGUF blocks could not be restored either");
        return false;
    }
    native_q8_0_packed_register(weights, weights, n_in, n_out);
    q8_sm60_owned()[weights] = nullptr;
    return true;   // the caller says what it packed
#endif
}

bool native_q6_k_packed_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q6_PACKED");
        if (v != nullptr && v[0] != '\0') return v[0] == '1' && v[1] == '\0';
#if !defined(__HIPCC__)
        if (!strata::qwen_defaults_026() && strata::sm121_series()) {
            int dev = 0, maj = 0, mnr = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                strata::is_sm121(maj, mnr)) {
                return true;
            }
            cudaGetLastError();
        }
#endif
        return false;
    }();
    return enabled;
}

std::size_t native_q6_k_packed_bytes(int n_in, int n_out) {
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + nb * 64 + 255) & ~std::size_t(255);
    const std::size_t o_d = (o_sc + nb * 16 + 255) & ~std::size_t(255);
    return o_d + nb * 2;
}

void native_q6_k_pack_host(const void* gguf_blocks, void* out, int n_in, int n_out) {
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + nb * 64 + 255) & ~std::size_t(255);
    const std::size_t o_d = (o_sc + nb * 16 + 255) & ~std::size_t(255);
    const auto* src = static_cast<const Q6KBlock*>(gguf_blocks);
    auto* dst = static_cast<uint8_t*>(out);
    std::memset(dst + nb * 128, 0, o_qh - nb * 128);
    std::memset(dst + o_qh + nb * 64, 0, o_sc - (o_qh + nb * 64));
    std::memset(dst + o_sc + nb * 16, 0, o_d - (o_sc + nb * 16));
    for (std::size_t b = 0; b < nb; ++b) {
        std::memcpy(dst + b * 128, src[b].ql, 128);
        std::memcpy(dst + o_qh + b * 64, src[b].qh, 64);
        std::memcpy(dst + o_sc + b * 16, src[b].scales, 16);
        std::memcpy(dst + o_d + b * 2, &src[b].d, 2);
    }
}

void native_q6_k_packed_register(const void* gguf_weights, const void* packed, int n_in, int n_out) {
    if (!gguf_weights || !packed || n_in <= 0 || n_in % 256 != 0 || n_out <= 0) return;
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + nb * 64 + 255) & ~std::size_t(255);
    const std::size_t o_d = (o_sc + nb * 16 + 255) & ~std::size_t(255);
    const auto* base = static_cast<const uint8_t*>(packed);
    q6_packed_registry()[gguf_weights] = Q6Packed{nullptr, reinterpret_cast<const int*>(base),
                                                  reinterpret_cast<const int*>(base + o_qh),
                                                  reinterpret_cast<const int8_t*>(base + o_sc),
                                                  reinterpret_cast<const half*>(base + o_d), n_in, n_out};
}

void native_q6_k_packed_unregister(const void* gguf_weights) {
    auto& registry = q6_packed_registry();
    const auto found = registry.find(gguf_weights);
    if (found == registry.end()) return;
    if (found->second.base != nullptr) cudaFree(found->second.base);
    registry.erase(found);
}

bool native_q6_k_pack(const void* weights, int n_in, int n_out, const char* what) {
    if (!weights || n_in <= 0 || n_in % 256 || n_in / 256 < WARPS * WARP / 32 || n_out < 2048) return false;
    if (q6_packed_registry().count(weights)) return true;
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const std::size_t bytes = nb * sizeof(Q6KBlock);
    std::vector<Q6KBlock> host(nb);
    if (cudaMemcpy(host.data(), weights, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) { cudaGetLastError(); return false; }
    // planes: ql | qh | scales | d, each 256-byte aligned
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + nb * 64 + 255) & ~std::size_t(255);
    const std::size_t o_d = (o_sc + nb * 16 + 255) & ~std::size_t(255);
    const std::size_t total = o_d + nb * 2;
    std::vector<uint8_t> packed(total, 0);
    for (std::size_t b = 0; b < nb; ++b) {
        std::memcpy(packed.data() + b * 128, host[b].ql, 128);
        std::memcpy(packed.data() + o_qh + b * 64, host[b].qh, 64);
        std::memcpy(packed.data() + o_sc + b * 16, host[b].scales, 16);
        std::memcpy(packed.data() + o_d + b * 2, &host[b].d, 2);
    }
    void* dev = nullptr;
    if (cudaMalloc(&dev, total) != cudaSuccess) { cudaGetLastError(); return false; }
    if (cudaMemcpy(dev, packed.data(), total, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dev); cudaGetLastError(); return false;
    }
    auto* base = static_cast<uint8_t*>(dev);
    q6_packed_registry()[weights] = Q6Packed{dev, reinterpret_cast<const int*>(base),
                                             reinterpret_cast<const int*>(base + o_qh),
                                             reinterpret_cast<const int8_t*>(base + o_sc),
                                             reinterpret_cast<const half*>(base + o_d), n_in, n_out};
    std::fprintf(stderr, "strata: STRATA_Q6_PACKED=1 packed the %s (%d x %d, +%.1f MiB)\n", what, n_out, n_in,
                 total / 1048576.0);
    // STRATA_Q6P_SELFTEST=1: bitwise check against the GGUF-layout kernels (1..4 columns) and paired timings
    if (const char* v = std::getenv("STRATA_Q6P_SELFTEST"); v && (v[0] == '1' || v[0] == '2')) {
        cudaStream_t s = nullptr;
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        const int nq = n_in / Q8K;
        std::vector<Q81Block> hx(std::size_t(4) * nq);
        uint32_t r = 12345u;
        for (auto& blk : hx) {
            for (auto& q : blk.qs) { r = r * 1664525u + 1013904223u; q = int8_t(int((r >> 24) & 255u) - 128); }
            r = r * 1664525u + 1013904223u;
            blk.ds = __floats2half2_rn(0.001f + float(r >> 8) * 1e-9f, 0.0f);
        }
        void *dx = nullptr, *ya = nullptr, *yb = nullptr;
        cudaMalloc(&dx, hx.size() * sizeof(Q81Block));
        cudaMalloc(&ya, std::size_t(4) * n_out * 4);
        cudaMalloc(&yb, std::size_t(4) * n_out * 4);
        cudaMemcpy(dx, hx.data(), hx.size() * sizeof(Q81Block), cudaMemcpyHostToDevice);
        std::vector<float> a(std::size_t(4) * n_out), c(std::size_t(4) * n_out);
        bool same = true;
        for (int nc = 1; nc <= 4; ++nc) {
            g_q6_bypass = true;
            native_q6_k_mmvq(weights, dx, (float*) ya, n_in, n_out, nc, s);
            g_q6_bypass = false;
            native_q6_k_mmvq(weights, dx, (float*) yb, n_in, n_out, nc, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(a.data(), ya, std::size_t(nc) * n_out * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(c.data(), yb, std::size_t(nc) * n_out * 4, cudaMemcpyDeviceToHost);
            same = same && std::memcmp(a.data(), c.data(), std::size_t(nc) * n_out * 4) == 0;
        }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int nc : {1, 2, 4}) {
            std::vector<float> tb, tc;
            for (int k = 0; k < 11; ++k) {
                for (int pass = 0; pass < 2; ++pass) {
                    const bool cand = (pass == 0) == (k % 2 == 1);
                    g_q6_bypass = !cand;
                    cudaEventRecord(e0, s);
                    for (int it = 0; it < 5; ++it) native_q6_k_mmvq(weights, dx, (float*) (cand ? yb : ya), n_in, n_out, nc, s);
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                    (cand ? tc : tb).push_back(ms * 1000.0f / 5);
                }
            }
            g_q6_bypass = false;
            std::sort(tb.begin(), tb.end()); std::sort(tc.begin(), tc.end());
            std::fprintf(stderr, "strata: Q6_K packed self-test %s ncols %d: GGUF %.1f us (%.1f-%.1f), packed %.1f us "
                         "(%.1f-%.1f), 11 paired samples\n", what, nc, tb[5], tb[0], tb[10], tc[5], tc[0], tc[10]);
        }
        std::fprintf(stderr, "strata: Q6_K packed self-test %s: outputs %s (1-4 columns)\n", what,
                     same ? "BITWISE EQUAL" : "DIFFER");
        if (v[0] == '2') {   // grid sweep of the packed kernel
            for (int grid : {160, 320, 640, 1280, 2560, 5120, 20480}) {
                g_q6p_grid_override = grid;
                for (int nc : {1, 2, 4}) {
                    std::vector<float> tc;
                    for (int k = 0; k < 7; ++k) {
                        cudaEventRecord(e0, s);
                        for (int it = 0; it < 5; ++it) native_q6_k_mmvq(weights, dx, (float*) yb, n_in, n_out, nc, s);
                        cudaEventRecord(e1, s);
                        cudaEventSynchronize(e1);
                        float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
                        tc.push_back(ms * 1000.0f / 5);
                    }
                    std::sort(tc.begin(), tc.end());
                    std::fprintf(stderr, "strata: Q6_K packed grid sweep %s grid %d ncols %d: %.1f us (%.1f-%.1f)\n",
                                 what, grid, nc, tc[3], tc[0], tc[6]);
                }
            }
            g_q6p_grid_override = 0;
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaFree(dx); cudaFree(ya); cudaFree(yb);
        cudaStreamDestroy(s);
        if (!same) { native_q6_k_unpack(weights); return false; }
    }
    return true;
}

void native_q6_k_unpack(const void* weights) {
    auto& registry = q6_packed_registry();
    const auto found = registry.find(weights);
    if (found == registry.end()) return;
    if (found->second.base != nullptr) cudaFree(found->second.base);
    registry.erase(found);
}

bool native_q45_k_packed_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_Q45_PACKED");
        if (v != nullptr && v[0] != '\0') return v[0] == '1' && v[1] == '\0';
#if !defined(__HIPCC__)
        if (!strata::qwen_defaults_026() && strata::sm121_series()) {
            int dev = 0, maj = 0, mnr = 0;
            if (cudaGetDevice(&dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                strata::is_sm121(maj, mnr)) {
                return true;
            }
            cudaGetLastError();
        }
#endif
        return false;
    }();
    return enabled;
}

std::size_t native_q45_k_packed_bytes(int ggml_type, int n_in, int n_out) {
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    if (ggml_type == 23) {
        const std::size_t o_meta = (nb * 128 + 255) & ~std::size_t(255);
        return o_meta + nb * 8;
    }
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + (ggml_type == 13 ? nb * 32 : 0) + 255) & ~std::size_t(255);
    const std::size_t o_dm = (o_sc + nb * 12 + 255) & ~std::size_t(255);
    return o_dm + nb * 4;
}

void native_q45_k_pack_host(int ggml_type, const void* gguf_blocks, void* out, int n_in, int n_out) {
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    auto* dst = static_cast<uint8_t*>(out);
    if (ggml_type == 23) {
        const std::size_t o_meta = (nb * 128 + 255) & ~std::size_t(255);
        std::memset(dst, 0, o_meta + nb * 8);
        auto* qs_out = reinterpret_cast<uint4*>(dst);
        auto* meta_out = reinterpret_cast<uint2*>(dst + o_meta);
        const auto* src = static_cast<const IQ4XSBlock*>(gguf_blocks);
        for (std::size_t b = 0; b < nb; ++b) {
            std::memcpy(qs_out + b * 8, src[b].qs, 128);
            std::memcpy(meta_out + b, &src[b], 8);   // {half d, uint16_t scales_h, uint8_t scales_l[4]}
        }
        return;
    }
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + (ggml_type == 13 ? nb * 32 : 0) + 255) & ~std::size_t(255);
    const std::size_t o_dm = (o_sc + nb * 12 + 255) & ~std::size_t(255);
    std::memset(dst, 0, o_dm + nb * 4);
    auto* qs_out = reinterpret_cast<uint2*>(dst);
    auto* qh_out = reinterpret_cast<uint32_t*>(dst + o_qh);
    auto* sc_out = reinterpret_cast<uint32_t*>(dst + o_sc);
    auto* dm_out = reinterpret_cast<uint32_t*>(dst + o_dm);
    if (ggml_type == 13) {
        const auto* src = static_cast<const Q5KBlock*>(gguf_blocks);
        for (std::size_t b = 0; b < nb; ++b) {
            const auto* ql = reinterpret_cast<const uint32_t*>(src[b].qs);
            for (int l16 = 0; l16 < 16; ++l16) {
                const int bq8_off = 2 * (l16 >> 2), qp = l16 & 3;
                qs_out[b * 16 + l16] = make_uint2(ql[4 * bq8_off + qp], ql[4 * bq8_off + qp + 4]);
            }
            std::memcpy(qh_out + b * 8, src[b].qh, 32);
            std::memcpy(sc_out + b * 3, src[b].scales, 12);
            std::memcpy(dm_out + b, &src[b].dm, 4);
        }
    } else if (ggml_type == 12) {
        const auto* src = static_cast<const Q4KBlock*>(gguf_blocks);
        for (std::size_t b = 0; b < nb; ++b) {
            const auto* ql = reinterpret_cast<const uint32_t*>(src[b].qs);
            for (int l16 = 0; l16 < 16; ++l16) {
                const int bq8_off = 2 * (l16 >> 2), qp = l16 & 3;
                qs_out[b * 16 + l16] = make_uint2(ql[4 * bq8_off + qp], ql[4 * bq8_off + qp + 4]);
            }
            std::memcpy(sc_out + b * 3, src[b].scales, 12);
            std::memcpy(dm_out + b, &src[b].dm, 4);
        }
    }
}

void native_q45_k_packed_register(int ggml_type, const void* gguf_weights, const void* packed, int n_in, int n_out) {
#if !defined(__HIPCC__)
    if (!gguf_weights || !packed || (ggml_type != 12 && ggml_type != 13 && ggml_type != 23) || n_in <= 0 || n_in % 256 != 0 || n_out <= 0) return;
    const std::size_t nb = std::size_t(n_in / 256) * std::size_t(n_out);
    const auto* base = static_cast<const uint8_t*>(packed);
    if (ggml_type == 23) {
        const std::size_t o_meta = (nb * 128 + 255) & ~std::size_t(255);
        q45_packed_registry()[gguf_weights] = Q45Packed{
            23,
            reinterpret_cast<const uint2*>(base),
            nullptr,
            reinterpret_cast<const uint32_t*>(base + o_meta),
            nullptr,
            n_in, n_out};
        return;
    }
    const std::size_t o_qh = (nb * 128 + 255) & ~std::size_t(255);
    const std::size_t o_sc = (o_qh + (ggml_type == 13 ? nb * 32 : 0) + 255) & ~std::size_t(255);
    const std::size_t o_dm = (o_sc + nb * 12 + 255) & ~std::size_t(255);
    q45_packed_registry()[gguf_weights] = Q45Packed{
        ggml_type,
        reinterpret_cast<const uint2*>(base),
        ggml_type == 13 ? reinterpret_cast<const uint32_t*>(base + o_qh) : nullptr,
        reinterpret_cast<const uint32_t*>(base + o_sc),
        reinterpret_cast<const uint32_t*>(base + o_dm),
        n_in, n_out};
#else
    (void) ggml_type; (void) gguf_weights; (void) packed; (void) n_in; (void) n_out;
#endif
}

void native_q45_k_packed_unregister(const void* gguf_weights) {
#if !defined(__HIPCC__)
    q45_packed_registry().erase(gguf_weights);
#else
    (void) gguf_weights;
#endif
}

void native_mmvq_set_multi_exact(bool exact) { g_multi_exact = exact; }
bool native_mmvq_multi_exact() { return g_multi_exact; }
void native_mmvq_set_b6_rows(int mode) { g_b6_rows = mode; }
int native_mmvq_b6_rows() { return b6_rows_mode(); }

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols, Q8K, STRATA_VERIFY_MAX_T);
    return std::size_t(ncols) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
bool ad102_qsa_gate_quantize(const float* a, const float* q, void* dst, int rows, int nh, int hd, void* stream) {
    if (nh != 16 || hd != 256 || rows < 1 || rows > 6 || rows > STRATA_VERIFY_MAX_T ||
        !ad102_qsa_enabled()) return false;
    validate_pointer(a); validate_pointer(q); validate_pointer(dst); validate_stream(stream);
    const int length = rows * nh * hd;
    ad102_qsa_gate_quant_kernel<<<(length + QUANT_THREADS - 1) / QUANT_THREADS, QUANT_THREADS, 0,
                                   static_cast<cudaStream_t>(stream)>>>(a, q, static_cast<Q81Block*>(dst), length);
    launch_check();
    return true;
}
#endif

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols, Q8K, STRATA_VERIFY_MAX_T);
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    // Columns are contiguous and n_in is a multiple of 32, so ncols columns quantize as one vector of
    // ncols * n_in elements: every 32-element block stays inside one column.
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    launch_pdl(native_quantize_q8_1_kernel, dim3(blocks), dim3(QUANT_THREADS), 0, static_cast<cudaStream_t>(stream), x,
               static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols, Q8K, STRATA_VERIFY_MAX_T);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    native_swiglu_quantize_q8_1_kernel<<<blocks, QUANT_THREADS, 0,
                                         static_cast<cudaStream_t>(stream)>>>(
        gate, up, static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
#if !defined(__HIPCC__)
    if (q45_packed_mmvq_dispatch<true>(weights, x_q8_1, nullptr, y, n_in, n_out, ncols, stream)) return;
#ifdef STRATA_Q4_LITE
    if (qwen4_sm120_ops_enabled() &&
        qwen4_sm120_try_dense_q5_k(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        return;
    }
#endif
#endif
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (rdna_kq_mmvq(13, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    STRATA_WAVE_MMVQ(Q5KTraits)
    if (ncols > 1) {
        launch_multi<Q5KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q5KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / QK < VDR * WARPS * WARP / QI) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q5_k_mmvq_kernel<true><<<grid_pad(blocks, WARP * WARPS), threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q5_k_mmvq_kernel<false><<<grid_pad(unsigned(n_out), WARP * WARPS), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    // Validate all outputs before enqueueing the first operation.
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q5_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

namespace {
// Turing: Q2_0 one to four columns with one warp per RPW rows.  The exact layout gives each row four warps, a chunk of
// a 64-weight block per thread and a cross-warp reduction; at the engine's 2560 inputs (40 blocks a row) 48 of the 128
// threads have no chunk and the reduction is most of the time (QSA attn_q 2560x12288 at 3 columns: 80 us, 110 GB/s on
// an RTX 2080 Ti).  Here lane l runs the chunks of the exact kernel's threads l, 32+l, 64+l and 96+l in their loop
// order, adds the four sums as warp 0 adds the other warps' partials, then the same warp_sum: every output is bit for
// bit native_q2_0_mmvq_kernel's (one column) and launch_multi's exact layout (two to four).  80 -> 31 us at three
// columns, 37 -> 25 us at one.  STRATA_Q2_WARP=0 keeps the old kernels; =1 takes this one on any CUDA card.
constexpr int kQ20WarpRows = 4;
template <int NCOLS>
__global__ void __launch_bounds__(WARPS * WARP) q2_0_warp_rows_kernel(const Q20Block* __restrict__ w,
                                                                      const Q81Block* __restrict__ x,
                                                                      float* __restrict__ y, int n_in, int n_out) {
    using F = Q20Traits;
    constexpr int RPW = kQ20WarpRows;
    static_assert(F::T == 2 && F::BPI == WARPS * WARP / 2, "the lanes play the exact layout's threads");
    const int lane = int(threadIdx.x) & (WARP - 1);
    const int row0 = (int(blockIdx.x) * WARPS + int(threadIdx.x) / WARP) * RPW;
    if (row0 >= n_out) return;
    const int bpr = n_in / F::DIV, x_stride = n_in / Q8K;
    float acc[NCOLS][RPW];
#pragma unroll
    for (int v = 0; v < WARPS; ++v) {   // the exact kernel's thread WARP * v + lane
        const int tid = WARP * v + lane;
        const int kqs = F::kqs(tid);
        float tmp[NCOLS][RPW] = {};
        for (int kbx = tid / F::T; kbx < bpr; kbx += F::BPI) {
            const int kby = kbx * F::KBY;
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                if (row0 + i < n_out) {
                    const F::W wv = F::load(w + std::size_t(row0 + i) * bpr + kbx, kqs);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < RPW; ++i) acc[j][i] = v == 0 ? tmp[j][i] : acc[j][i] + tmp[j][i];
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const float sum = warp_sum(acc[j][i]);
            if (lane == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = sum;
        }
}
bool q2_0_warp_rows_on() {
    static int on[16] = {};   // by device ordinal: 0 unknown, 1 yes, -1 no
    static const int env = [] { const char* v = std::getenv("STRATA_Q2_WARP"); return v ? (v[0] == '0' ? 0 : 1) : -1; }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (on[dev] == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        on[dev] = ok && strata::sm75_default(maj, mnr) ? 1 : -1;   // Turing only, with STRATA_SM75_PERF=1
    }
    return on[dev] > 0;
}
}  // namespace

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(Q20Traits)
#if !defined(__HIPCC__)
    // one column always (bitwise the single-column kernel); two to four only where the exact layout is the one in use
    if (ncols <= 4 && (ncols == 1 || g_multi_exact) && q2_0_warp_rows_on()) {
        const auto* w = static_cast<const Q20Block*>(weights);
        const auto* x = static_cast<const Q81Block*>(x_q8_1);
        const auto s = static_cast<cudaStream_t>(stream);
        const int warps = (n_out + kQ20WarpRows - 1) / kQ20WarpRows;
        const unsigned blocks = unsigned((warps + WARPS - 1) / WARPS);
        switch (ncols) {
            case 1: q2_0_warp_rows_kernel<1><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
            case 2: q2_0_warp_rows_kernel<2><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
            case 3: q2_0_warp_rows_kernel<3><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
            default: q2_0_warp_rows_kernel<4><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
        }
        launch_check();
        return;
    }
#endif
    if (ncols > 1) {
        launch_multi<Q20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q20Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 64 < WARPS * WARP / 2) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q2_0_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q2_0_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q2_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    STRATA_WAVE_MMVQ(Q3KTraits)
    if (ncols > 1) {
        launch_multi<Q3KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q3KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q3_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q3_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q3_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q3_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
#if !defined(__HIPCC__)
    if (iq4_xs_packed_mmvq_dispatch(weights, x_q8_1, nullptr, y, n_in, n_out, ncols, stream)) return;
#ifdef STRATA_Q4_LITE
    if (qwen4_sm120_ops_enabled() &&
        qwen4_sm120_try_dense_iq4_xs(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        return;
    }
#endif
#endif
    if (rdna_kq_mmvq(23, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    STRATA_WAVE_MMVQ(IQ4XSTraits)
    if (ncols > 1) {
        launch_multi<IQ4XSTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const IQ4XSBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < 4 * WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_iq4_xs_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_iq4_xs_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_iq4_xs_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_iq4_xs_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
#if !defined(__HIPCC__)
#ifdef STRATA_Q4_LITE
    if (q45_packed_mmvq_dispatch<false>(weights, x_q8_1, nullptr, y, n_in, n_out, ncols, stream)) return;
    if (qwen4_sm120_ops_enabled() &&
        qwen4_sm120_try_dense_q4_k(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        return;
    }
#else
    if (qwen4_sm120_ops_enabled() &&
        qwen4_sm120_try_dense_q4_k(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        return;
    }
    if (q45_packed_mmvq_dispatch<false>(weights, x_q8_1, nullptr, y, n_in, n_out, ncols, stream)) return;
#endif
    {
        static strata::core::PerDeviceFlag<> is_pascal;
        int dev = 0;
        if (ncols >= 1 && ncols <= 4 && cudaGetDevice(&dev) == cudaSuccess &&
            is_pascal.get(dev, [](int d) {
                int mj = 0, mn = 0;
                const bool ok = cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                                cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess;
                if (!ok) (void) cudaGetLastError();
                const int cc = ok ? strata::cc_of(mj, mn) : 0;
                return cc == 60 || cc == 61;
            }) &&
            pascal_dp4a::launch_pascal_q4k(weights, x_q8_1, y, n_in, n_out, ncols, static_cast<cudaStream_t>(stream))) {
            launch_check();
            return;
        }
    }
#endif
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (rdna_kq_mmvq(12, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    STRATA_WAVE_MMVQ(Q4KTraits)
    if (ncols > 1) {
        launch_multi<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q4KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q4_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q4_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q4_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q4_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

#include "../q6k_tc_exact.cuh"

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (strata::core::halo_q4_fast() && rdna_q6k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
#endif
    if (q6_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q6_PACKED=1 heads
#if !defined(__HIPCC__) && defined(STRATA_Q4_LITE)
    if (qwen4_sm120_ops_enabled() &&
        qwen4_sm120_try_dense_q6_k(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        return;
    }
#endif
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (q6k_tc_exact_launch(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q6K_TC_EXACT=1|2 (0-ULP)
    if (rdna_q6k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    STRATA_WAVE_MMVQ(Q6KTraits)
    if (ncols > 1) {
        launch_multi<Q6KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q6_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q6_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q6_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q6_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q40Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q4_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q40Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q50Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<Q50Block, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

#include "../q8_tc_exact_v2.cuh"

bool native_q8_0_soa_sm120_enabled() noexcept {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
    if (q8_soa_sm120_mode() == 0) return false;
    int dev = -1;
    return q8_soa_sm120_arch_ok(dev, nullptr);
#else
    return false;
#endif
}

bool native_q8_0_soa_sm120_eligible(int n_in, int n_out) noexcept {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
    return q8_soa_sm120_shape_eligible(n_in, n_out);
#else
    (void) n_in;
    (void) n_out;
    return false;
#endif
}

bool native_q8_0_soa_sm120_multi(const void* x_q8_1, int n_in, int ncols,
                                 const void* w0, float* y0, int n0,
                                 const void* w1, float* y1, int n1,
                                 const void* w2, float* y2, int n2,
                                 void* stream) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
    if (!q8_soa_sm120_launch_impl(x_q8_1, n_in, ncols, w0, y0, n0, w1, y1, n1, w2, y2, n2, stream)) {
        return false;
    }
    strata::dispatch::kernel(strata::dispatch::kDense, 0, 8, n_in, n0 + n1 + n2, ncols);
    return true;
#else
    (void) x_q8_1; (void) n_in; (void) ncols;
    (void) w0; (void) y0; (void) n0;
    (void) w1; (void) y1; (void) n1;
    (void) w2; (void) y2; (void) n2;
    (void) stream;
    return false;
#endif
}


#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
bool native_q8w_multi(const void* x, int n_in, int T, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* w2, float* y2, int n2,
                      void* stream);   // gdn_wide.cu
#endif
bool native_q8_0_tc_exact_v2_multi(const void* x_q8_1, int n_in, int ncols,
                                   const void* w0, float* y0, int n0,
                                   const void* w1, float* y1, int n1,
                                   const void* w2, float* y2, int n2,
                                   void* stream) {
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (native_q8w_multi(x_q8_1, n_in, ncols, w0, y0, n0, w1, y1, n1, w2, y2, n2, stream)) return true;   // STRATA_DENSE_WIDE (gdn_wide.cu)
#endif
    if (!q8_tc_exact_v2_launch_impl(x_q8_1, n_in, ncols, w0, y0, n0, w1, y1, n1, w2, y2, n2, stream)) {
        return false;
    }
    strata::dispatch::kernel(strata::dispatch::kDense, 0, 8, n_in, n0 + n1 + n2, ncols);
    return true;
}

void native_q8_0_tc_exact_v2_prepare(void* stream) {
    q8_tc_exact_v2_prepare_impl(stream);
}

bool native_q8_0_tc_exact_v2_head(const void* weights, const void* x_q8_1, float* y,
                                  int n_in, int n_out, int ncols, void* stream) {
    if (!q8_tc_exact_v2_launch_impl(x_q8_1, n_in, ncols, weights, y, n_out,
                                    nullptr, nullptr, 0, nullptr, nullptr, 0, stream,
                                    /*mode_override=*/1)) {
        return false;
    }
    strata::dispatch::kernel(strata::dispatch::kDense, 0, 8, n_in, n_out, ncols);
    return true;
}

template<int NCOLS>
void q8_0_pair_launch(const Q80Block* w1, const Q80Block* w2, const Q81Block* x, float* y1, float* y2, int n_in, int n_out,
                      cudaStream_t s) {
    using F = SmallTraits<Q80Block, 8>;
    const dim3 threads(WARP, WARPS);
    const unsigned grid = grid_pad(unsigned(2 * n_out), WARP * WARPS);
    if (s26_tsum_on())
        native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true, true><<<grid, threads, 0, s>>>(
            w1, x, y1, n_in, n_out, w2, y2);
    else
        native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, true><<<grid, threads, 0, s>>>(
            w1, x, y1, n_in, n_out, w2, y2);
}

bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int ncols, void* stream) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
    if (ggml_type == 8 && q8_soa_sm120_mode() > 0 &&
        q8_soa_sm120_launch_impl(x_q8_1, n_in, ncols, w1, y1, n_out, w2, y2, n_out,
                                 nullptr, nullptr, 0, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 0, 8, n_in, 2 * n_out, ncols);
        return true;
    }
    if (ggml_type == 8 && q8_tc_op_m16n8k32_mode() > 0 &&
        q8_tc_op_m16n8k32_launch_impl(x_q8_1, n_in, ncols, w1, y1, n_out, w2, y2, n_out,
                                      nullptr, nullptr, 0, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 0, 8, n_in, 2 * n_out, ncols);
        return true;
    }
#endif
    using F = SmallTraits<Q80Block, 8>;
    // only where both calls would run native_mmvq_multi_kernel<F, ncols, WARPS, 1> (exact layout, not packed)
    const int max_pair =
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
        strata::core::kqp_amd_wmma_dense() ? 128 :
        ((strata::core::r9700_q4_mmvq_wide() || strata::core::kqp_amd_dec()) ? 16 : 8);
#else
        8;
#endif
    const int min_pair =
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
        (strata::core::r9700_q4_mmvq_lds() || strata::core::kqp_amd_dec()) ? 1 : 2;
#else
        2;
#endif
    if (ggml_type != 8 || !g_multi_exact || ncols < min_pair || ncols > max_pair || n_out <= 0 || n_in <= 0 || n_in % 32 != 0 ||
        n_in / F::DIV < F::BPI || !w1 || !w2 || !x_q8_1 || !y1 || !y2 || !stream)
        return false;
    const auto& reg = q8_packed_registry();
    if (reg.count(w1) || reg.count(w2)) return false;
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (ncols >= 4 && strata::core::kqp_amd_wmma_dense()) {
        if (dense_i8_tc_mmvq_pair_exact_r97(ggml_type, w1, w2, x_q8_1, y1, y2, n_in, n_out, ncols, stream)) {
            launch_check();
            return true;
        }
    }
    if (ncols > 16) return false;
#endif
    const auto* a = static_cast<const Q80Block*>(w1);
    const auto* b = static_cast<const Q80Block*>(w2);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    const bool r97_lds = strata::core::r9700_q4_mmvq_lds() || strata::core::kqp_amd_dec();
    if ((ncols == 1 || ncols == 16) && r97_lds) {
        const unsigned grid = unsigned(2 * ((n_out + 3) / 4));
        if (ncols == 1)
            native_mmvq_q8_0_grp_lds_r97_kernel<1,  true><<<grid, 256, 0, s>>>(a, x, y1, n_in, n_out, b, y2);
        else
            native_mmvq_q8_0_grp_lds_r97_kernel<16, true><<<grid, 256, 0, s>>>(a, x, y1, n_in, n_out, b, y2);
        launch_check();
        return true;
    }
    if (ncols >= 4 && ncols <= 15 && r97_lds) {
        const unsigned grid = unsigned(2 * ((n_out + 1) / 2));
        const dim3 threads(WARP, WARPS);
        switch (ncols) {
            case 4:  native_mmvq_r97_lds_kernel<F, 4,  true><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
            case 5:  native_mmvq_r97_lds_kernel<F, 5,  true><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
            case 6:  native_mmvq_r97_lds_kernel<F, 6,  true><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
            case 7:  native_mmvq_r97_lds_kernel<F, 7,  true><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
            case 8:  native_mmvq_r97_lds_kernel<F, 8,  true><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
            case 9:  native_mmvq_r97_lds_kernel<F, 9,  true><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
            case 10: native_mmvq_r97_lds_kernel<F, 10, true><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
            case 11: native_mmvq_r97_lds_kernel<F, 11, true><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
            case 12: native_mmvq_r97_lds_kernel<F, 12, true><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
            case 13: native_mmvq_r97_lds_kernel<F, 13, true><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
            case 14: native_mmvq_r97_lds_kernel<F, 14, true><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
            case 15: native_mmvq_r97_lds_kernel<F, 15, true><<<grid, threads, 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
        }
        launch_check();
        return true;
    }
#endif
#if !defined(__HIPCC__)
    switch (ncols) {   // the unrolled kernel (q8_v70_on; sm_86 only), bitwise this one
        case 2: if (q8_v70_pair_launch<2>(a, b, x, y1, y2, n_in, n_out, s)) { launch_check(); return true; } break;
        case 3: if (q8_v70_pair_launch<3>(a, b, x, y1, y2, n_in, n_out, s)) { launch_check(); return true; } break;
        case 4: if (q8_v70_pair_launch<4>(a, b, x, y1, y2, n_in, n_out, s)) { launch_check(); return true; } break;
        default: break;
    }
#endif
    switch (ncols) {
        case 2: q8_0_pair_launch<2>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 3: q8_0_pair_launch<3>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 4: q8_0_pair_launch<4>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 5: q8_0_pair_launch<5>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 6: q8_0_pair_launch<6>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 7: q8_0_pair_launch<7>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 8: q8_0_pair_launch<8>(a, b, x, y1, y2, n_in, n_out, s); break;
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
        case 9:  native_mmvq_r97_wide_kernel<F, 9,  true><<<unsigned(2 * n_out), dim3(WARP, WARPS), 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
        case 10: native_mmvq_r97_wide_kernel<F, 10, true><<<unsigned(2 * n_out), dim3(WARP, WARPS), 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
        case 11: native_mmvq_r97_wide_kernel<F, 11, true><<<unsigned(2 * n_out), dim3(WARP, WARPS), 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
        case 12: native_mmvq_r97_wide_kernel<F, 12, true><<<unsigned(2 * n_out), dim3(WARP, WARPS), 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
        case 13: native_mmvq_r97_wide_kernel<F, 13, true><<<unsigned(2 * n_out), dim3(WARP, WARPS), 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
        case 14: native_mmvq_r97_wide_kernel<F, 14, true><<<unsigned(2 * n_out), dim3(WARP, WARPS), 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
        case 15: native_mmvq_r97_wide_kernel<F, 15, true><<<unsigned(2 * n_out), dim3(WARP, WARPS), 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
        case 16: native_mmvq_r97_wide_kernel<F, 16, true><<<unsigned(2 * n_out), dim3(WARP, WARPS), 0, s>>>(a, x, y1, n_in, n_out, b, y2); break;
#endif
        default: q8_0_pair_launch<8>(a, b, x, y1, y2, n_in, n_out, s); break;
    }
    launch_check();
    return true;
}

#include "../q8_tc_exact.cuh"
void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
    if (qwen4_sm120_ops_enabled() && !native_q8_0_is_inplace(weights) &&
        qwen4_sm120_try_dense_q8_0(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        return;
    }
    if (q8_soa_sm120_mode() > 0 &&
        q8_soa_sm120_launch_single(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        return;
    }
    if (q8_tc_op_m16n8k32_mode() > 0 &&
        q8_tc_op_m16n8k32_launch(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        return;
    }
#endif
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (strata::core::halo_q4_fast() && !native_q8_0_is_inplace(weights)) {   // (these read the GGUF blocks)
        if (ncols >= 8 && rdna_q80_wmma_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
        if (ncols >= 1 && ncols <= 7 && rdna_q80_dpp_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    }
#endif
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (strata::core::r9700_q4_active() && !strata::core::r9700_q4_exact() && !native_q8_0_is_inplace(weights)) {
        if (ncols >= 4 && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_Q8_WMMA", false) &&
            rdna_q80_wmma_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
        if (ncols >= 1 && ncols <= 3 && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_Q8_DPP", false) &&
            rdna_q80_dpp_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    }
#endif
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && (STRATA_VERIFY_MAX_T > 16)
    if (ncols > 16 && ncols <= 32 &&
        native_t32_dense_exact_q8_multi(x_q8_1, n_in, ncols, weights, y, n_out,
                                        nullptr, nullptr, 0, nullptr, nullptr, 0, stream)) {
        return;
    }
#endif
    if (ncols >= 8 && rdna_q80_wmma_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    if (ncols > MAX_NCOLS) {
        validate_shape(n_in, ncols, 32, ncols);
        if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        validate_pointer(weights);
        validate_pointer(x_q8_1);
        validate_pointer(y);
        validate_stream(stream);
        const std::size_t col_blocks = std::size_t(n_in / Q8K);
        for (int j = 0; j < ncols; j += MAX_NCOLS) {
            const int nj = (ncols - j < MAX_NCOLS) ? (ncols - j) : MAX_NCOLS;
            native_q8_0_mmvq(weights, static_cast<const Q81Block*>(x_q8_1) + std::size_t(j) * col_blocks,
                             y + std::size_t(j) * std::size_t(n_out), n_in, n_out, nj, stream);
        }
        return;
    }
    if (q8_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q8_PACKED=1 tensors
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (ncols == 1 && n_in == 512 && n_out > 0 && (strata::core::r9700_q4_mmvq_lds() || strata::core::kqp_amd_dec() || strata::core::rdna23_active())) {
        const auto* w = static_cast<const Q80Block*>(weights);
        const auto* x = static_cast<const Q81Block*>(x_q8_1);
        const unsigned grid = unsigned((n_out + 7) / 8);
        native_mmvq_q8_0_k512_r97_kernel<1><<<dim3(grid), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(w, x, y, n_in, n_out);
        launch_check();
        return;
    }
#endif
    if (q8_tc_exact_launch(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q8_TC_EXACT=1|2 (0-ULP)
    small_mmvq<Q80Block, 8>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
    if (q8_soa_sm120_mode() > 0 && !q8_packed_registry().empty() && q8_packed_registry().count(weights) &&
        ncols >= 1 && ncols <= STRATA_VERIFY_MAX_T && q8_soa_sm120_shape_eligible(n_in, n_out)) {
        validate_shape(n_in, ncols, 32, STRATA_VERIFY_MAX_T);
        if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        validate_pointer(weights);
        validate_pointer(x);
        validate_pointer(scratch_q8_1);
        validate_pointer(y);
        validate_stream(stream);
        native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
        native_q8_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
    if (const int op_m = q8_tc_op_m16n8k32_mode();
        op_m > 0 && ncols >= (op_m == 1 ? 9 : 1) && ncols <= 64 && ncols <= STRATA_VERIFY_MAX_T &&
        n_in >= 256 && (n_in % 256) == 0) {
        validate_shape(n_in, ncols, 32, STRATA_VERIFY_MAX_T);
        if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        validate_pointer(weights);
        validate_pointer(x);
        validate_pointer(scratch_q8_1);
        validate_pointer(y);
        validate_stream(stream);
        native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
        native_q8_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
#endif
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (strata::core::halo_q4_fast()) {
        validate_shape(n_in, ncols, 32);
        if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        validate_pointer(weights);
        validate_pointer(x);
        validate_pointer(scratch_q8_1);
        validate_pointer(y);
        validate_stream(stream);
        native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
        native_q8_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
#endif
    static const bool t32_q8_on = t32_dense_exact::q8_enabled(
        t32_dense_exact::parse_mode(std::getenv("STRATA_T32_DENSE_EXACT")));
    if (t32_q8_on && STRATA_VERIFY_MAX_T > 16 && ncols > 16 && ncols <= 32 && ncols <= STRATA_VERIFY_MAX_T) {
        validate_shape(n_in, ncols, 32, STRATA_VERIFY_MAX_T);
        if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        validate_pointer(weights);
        validate_pointer(x);
        validate_pointer(scratch_q8_1);
        validate_pointer(y);
        validate_stream(stream);
        native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
        native_q8_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
    if (ncols > MAX_NCOLS) {
        validate_shape(n_in, ncols, 32, ncols);
        if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        validate_pointer(weights);
        validate_pointer(x);
        validate_pointer(scratch_q8_1);
        validate_pointer(y);
        validate_stream(stream);
        for (int j = 0; j < ncols; j += MAX_NCOLS) {
            const int nj = (ncols - j < MAX_NCOLS) ? (ncols - j) : MAX_NCOLS;
            native_q8_0_f32(weights, x + std::size_t(j) * std::size_t(n_in), scratch_q8_1,
                            y + std::size_t(j) * std::size_t(n_out), n_in, n_out, nj, stream);
        }
        return;
    }
    if ((!q8_packed_registry().empty() && q8_packed_registry().count(weights)) ||
        (q8_tc_exact_mode() > 0 && ncols > 8 && ncols <= q8_tc_exact::kTileCols)) {
        validate_shape(n_in, ncols, 32);
        if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
        validate_pointer(weights);
        validate_pointer(x);
        validate_pointer(scratch_q8_1);
        validate_pointer(y);
        validate_stream(stream);
        native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
        native_q8_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
    small_f32<Q80Block, 8>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

#if defined(STRATA_PAIRED_Q8_BUILD) && STRATA_VERIFY_MAX_T == 32 && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)
#include "../paired.cuh"
static thread_local bool paired_active=false;
bool set_paired_capture(bool enable) {
    const bool previous=paired_active;
    if(enable) {
        // Qualified for one physical device and one process-owned context.
        static thread_local const bool ready=paired_q8::prepare<2048>() && paired_q8::prepare<4096>();
        enable=ready;
    }
    paired_active=enable;
    return previous;
}
#endif
#include "../q8_tc_exact_w32.cuh"

bool native_q8_0_tc_exact_w32_multi(const void* x_q8_1, int n_in, int ncols,
                                    const void* w0, float* y0, int n0,
                                    const void* w1, float* y1, int n1,
                                    const void* w2, float* y2, int n2,
                                    void* stream) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
    if (q8_soa_sm120_mode() > 0 &&
        q8_soa_sm120_launch_impl(x_q8_1, n_in, ncols, w0, y0, n0, w1, y1, n1, w2, y2, n2, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 0, 8, n_in, n0 + n1 + n2, ncols);
        return true;
    }
    if (q8_tc_op_m16n8k32_mode() > 0 &&
        q8_tc_op_m16n8k32_launch_impl(x_q8_1, n_in, ncols, w0, y0, n0, w1, y1, n1, w2, y2, n2, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 0, 8, n_in, n0 + n1 + n2, ncols);
        return true;
    }
#endif
    return q8_tc_exact_w32_launch_impl(x_q8_1, n_in, ncols, w0, y0, n0, w1, y1, n1, w2, y2, n2, stream);
}

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<IQ4NLBlock, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_f32(const void* weights, const float* x, void* scratch_q8_1,
                      float* y, int n_in, int n_out, int ncols, void* stream) {
    small_f32<IQ4NLBlock, 4>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

#include "../t32_dense_exact.cuh"

bool native_t32_dense_exact_q8_multi(const void* x_q8_1, int n_in, int ncols,
                                     const void* w0, float* y0, int n0,
                                     const void* w1, float* y1, int n1,
                                     const void* w2, float* y2, int n2,
                                     void* stream) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
    if (q8_soa_sm120_mode() > 0 &&
        q8_soa_sm120_launch_impl(x_q8_1, n_in, ncols, w0, y0, n0, w1, y1, n1, w2, y2, n2, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 0, 8, n_in, n0 + n1 + n2, ncols);
        return true;
    }
    if (q8_tc_op_m16n8k32_mode() > 0 &&
        q8_tc_op_m16n8k32_launch_impl(x_q8_1, n_in, ncols, w0, y0, n0, w1, y1, n1, w2, y2, n2, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 0, 8, n_in, n0 + n1 + n2, ncols);
        return true;
    }
#endif
    return t32_dense_exact_q8_multi_impl(x_q8_1, n_in, ncols, w0, y0, n0, w1, y1, n1, w2, y2, n2, stream);
}

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 2 || ggml_type == 6 || ggml_type == 7 || ggml_type == 8 || ggml_type == 11 ||
           ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 20 ||
           ggml_type == 23 || ggml_type == 42 || ggml_type == 16 || ggml_type == 17 || ggml_type == 18 ||
           ggml_type == 21 || ggml_type == 22 || ggml_type == 29;
}

std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    int block_elems, block_bytes;
    switch (ggml_type) {
    case 2: block_elems = 32; block_bytes = 18; break;
    case 6: block_elems = 32; block_bytes = 22; break;
    case 7: block_elems = 32; block_bytes = 24; break;
    case 8: block_elems = 32; block_bytes = 34; break;
    case 20: block_elems = 32; block_bytes = 18; break;
    case 11: block_elems = 256; block_bytes = 110; break;
    case 12: block_elems = 256; block_bytes = 144; break;
    case 13: block_elems = 256; block_bytes = 176; break;
    case 14: block_elems = 256; block_bytes = 210; break;
    case 23: block_elems = 256; block_bytes = 136; break;
    case 42: block_elems = 64; block_bytes = 18; break;
    case 16: case 17: case 18: case 19: case 21: case 22: case 29:
        block_elems = 256; block_bytes = (int) iq_row_bytes(ggml_type, 256); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
    validate_shape(n_in, 1, block_elems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    const std::size_t row_bytes = std::size_t(n_in / block_elems) * block_bytes;
    if (row_bytes > std::numeric_limits<std::size_t>::max() / std::size_t(n_out)) {
        throw std::length_error("native MMVQ weight byte count overflows size_t");
    }
    return row_bytes * std::size_t(n_out);
}

static int dense_i8_tc_min_t() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_TC_MIN_T");
        if (e != nullptr && e[0] != '\0') return std::max(1, std::atoi(e));
        return -1;
    }();
    if (v > 0) return v;
#if defined(__HIPCC__)
    if (strata::core::r9700_q4_dense_wmma()) return strata::core::r9700_q4_dense_wmma_min_t();
#endif
    return 9;
}

static bool dense_i8_tc_q8_only_allow(int ggml_type, int n_out, int ncols) {
    if (q8_tc_exact_v2::blocks_dense_tc(q8_tc_exact_v2_mode(), g_multi_exact, ggml_type, n_out, ncols, MAX_NCOLS)) {
        return false;
    }
    static const bool q8_only = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_TC_Q8_ONLY");
        return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
    }();
    if (!q8_only || ncols > 8) return true;
    return ggml_type == 8 || (ggml_type == 14 && n_out >= 16384);
}

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
bool native_q8x_launch(const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream);   // q8x_exact.cu, STRATA_Q8X=1
bool native_q8w_launch(const void* w, const void* x, float* y, int n_in, int n_out, int T, void* stream);          // gdn_wide.cu, STRATA_DENSE_WIDE
#endif
void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream) {
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    if (ggml_type == 8 && ncols <= 32 && g_multi_exact && native_q8w_launch(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;
    if (ggml_type == 8 && ncols <= 8 && g_multi_exact && native_q8x_launch(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        strata::core::sm120_fill::hit(strata::core::sm120_fill::kQ8x);
        strata::dispatch::kernel(strata::dispatch::kDense, 0, ggml_type, n_in, n_out, ncols);
        return;
    }
#endif
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
    if (ggml_type == 8 && q8_soa_sm120_mode() > 0 &&
        q8_soa_sm120_launch_single(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 0, ggml_type, n_in, n_out, ncols);
        return;
    }
    if (ggml_type == 8 && q8_tc_op_m16n8k32_mode() > 0 &&
        q8_tc_op_m16n8k32_launch(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 0, ggml_type, n_in, n_out, ncols);
        return;
    }
#endif
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && (STRATA_VERIFY_MAX_T > 16)
    if (ncols > 16 && ncols <= 32 && (ggml_type == 8 || ggml_type == 14) &&
        t32_dense_exact_try_single(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 33, ggml_type, n_in, n_out, ncols);
        return;
    }
#endif
    // Opt-in 0-ULP Q6_K INT8 Tensor Core wide path (STRATA_Q6K_TC_EXACT=1|2, ncols=9..16):
    // tried directly before non-0-ULP dense_i8_tc so any declined shape (mode=2 n_out<1024,
    // !g_multi_exact, sm_75, host-pinned ptrs, unaligned x) falls through cleanly without a gap.
    if (q6k_tc_exact::blocks_dense_tc(q6k_tc_exact_mode(), g_multi_exact, ggml_type, n_out, ncols, MAX_NCOLS) &&
        (q6_packed_registry().empty() || g_q6_bypass || q6_packed_registry().find(weights) == q6_packed_registry().end()) &&
        q6k_tc_exact_launch(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 0, ggml_type, n_in, n_out, ncols);
        return;
    }
#if !defined(__HIPCC__)
    // Allow opt-in 0-ULP q8_tc_exact_v2 (STRATA_Q8_TC_EXACT_V2=1|2) to run ahead of kqp_exact
    // so T=8..16 is not shadowed by dense_i8_tc_mmvq_exact_cuda; returns false when unset/0.
    if (ggml_type == 8 && ncols <= MAX_NCOLS &&
        q8_tc_exact_v2_launch(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 0, ggml_type, n_in, n_out, ncols);
        return;
    }
    // 0.000000-ULP exact CUDA path under STRATA_KQP_CUDA=1 / STRATA_KQP_PARALLEL=1:
    // handles Q8_0 (dense/trunk/HC) and Q6_K (LM head) across T=8..128 bit-identically to T=1 DP4A,
    // preserving 100% lossless bit-exact speculative parity across T=1..17 even when STRATA_KQP_CUDA_FAST=1 is active.
    const bool kqp_exact = strata::core::kqp_cuda_active() || strata::core::kqp_parallel_exact();
    if (kqp_exact) {
        if (n_out >= 256 && ncols >= 8 && ncols <= 128 &&
            (ggml_type == 8 || ggml_type == 14) && dense_i8_tc_decode_enabled()) {
            const int8_t* qs = nullptr;
            const bool inplace = ggml_type == 8 && native_q8_0_packed_lookup(weights, &qs, nullptr, nullptr, nullptr) &&
                                 qs == weights;
            if (!inplace && dense_i8_tc_mmvq_exact_cuda(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
                strata::dispatch::kernel(strata::dispatch::kDense, 30, ggml_type, n_in, n_out, ncols);
                return;
            }
        }
    } else
#endif
    // Clean-room MIT coalesced INT8 Tensor Core path (sm_80+: RTX 3090 & RTX 5090):
    // Evaluates T >= min_t (default 3; STRATA_DENSE_I8_TC=0 disables; STRATA_DENSE_I8_TC_MIN_T overrides)
    // up to T=16 in a single coalesced smem-staged weight pass using mma.m16n8k32/k16.
    if (n_out >= 256 && ncols >= dense_i8_tc_min_t() && ncols <= 64 &&
        dense_i8_tc_type_ok(ggml_type) && dense_i8_tc_decode_enabled() &&
        dense_i8_tc_q8_only_allow(ggml_type, n_out, ncols) &&
        !q8_tc_exact::blocks_dense_tc(q8_tc_exact_mode(), ggml_type, ncols, MAX_NCOLS) &&
        !(ggml_type == 8 && native_q8_0_is_inplace(weights))) {   // an in-place Q8_0 matrix has no GGUF blocks for the TC reader
        if (dense_i8_tc_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
            strata::dispatch::kernel(strata::dispatch::kDense, 30, ggml_type, n_in, n_out, ncols);
            return;
        }
    }
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (n_out >= 256 && ncols <= 128 &&
        ((strata::core::kqp_amd_wmma_dense() && ncols >= 4) ||
         (strata::core::r9700_q4_dense_exact_wmma() && ncols >= strata::core::r9700_q4_dense_wmma_min_t() && ncols <= 64)) &&
        !(ggml_type == 8 && native_q8_0_is_inplace(weights))) {
        if (dense_i8_tc_mmvq_exact_r97(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
            strata::dispatch::kernel(strata::dispatch::kDense, 30, ggml_type, n_in, n_out, ncols);
            return;
        }
    }
    if (ggml_type == 14 && ncols > 16 && ncols <= 128 && (strata::core::r9700_q4_q6p_r97() || strata::core::kqp_amd_dec())) {
        if (q6_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
            strata::dispatch::kernel(strata::dispatch::kDense, 0, ggml_type, n_in, n_out, ncols);
            return;
        }
    }
#endif
    // W=128 (ncols in 65..128): run ceil(ncols / 64) passes of dense_i8_tc_mmvq(64) instead of falling through to MAX_NCOLS=16.
    if (ncols > 64 && n_out >= 256 && dense_i8_tc_type_ok(ggml_type) && dense_i8_tc_decode_enabled() &&
        dense_i8_tc_q8_only_allow(ggml_type, n_out, 64) &&
        !(ggml_type == 8 && native_q8_0_is_inplace(weights))) {
        const std::size_t col_blocks = std::size_t(n_in / Q8K);
        for (int j = 0; j < ncols; j += 64) {
            const int nj = (ncols - j < 64) ? (ncols - j) : 64;
            native_mmvq(ggml_type, weights, static_cast<const Q81Block*>(x_q8_1) + std::size_t(j) * col_blocks,
                        y + std::size_t(j) * std::size_t(n_out), n_in, n_out, nj, stream);
        }
        return;
    }
    // more columns than one launch takes: ceil(ncols / MAX_NCOLS) passes over the same weights.  Every column of a
    // multi-column pass is bitwise the single-column result (bench/micro/native_mmvq_multi.cpp), so the split changes no
    // arithmetic.  Column j starts at activation block j * (n_in / Q8K) and writes y + j * n_out.  (Never reached by a
    // window of up to 16 rows in a wide build, nor of up to 8 in a narrow one: a guard for a caller that asks for more.)
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION) && (STRATA_VERIFY_MAX_T > 16)
    if (ggml_type == 8 && ncols > 16 && ncols <= 32 &&
        q8_tc_exact_w32_try_single(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
        strata::dispatch::kernel(strata::dispatch::kDense, 32, ggml_type, n_in, n_out, ncols);
        return;
    }
#endif
    if (ncols > MAX_NCOLS) {
        const std::size_t col_blocks = std::size_t(n_in / Q8K);
        for (int j = 0; j < ncols; j += MAX_NCOLS) {
            const int nj = (ncols - j < MAX_NCOLS) ? (ncols - j) : MAX_NCOLS;
            native_mmvq(ggml_type, weights, static_cast<const Q81Block*>(x_q8_1) + std::size_t(j) * col_blocks,
                        y + std::size_t(j) * std::size_t(n_out), n_in, n_out, nj, stream);
        }
        return;
    }
    strata::dispatch::kernel(strata::dispatch::kDense, 0, ggml_type, n_in, n_out, ncols);   // BW-MEASURE: the multi-column MMVQ kernels
    switch (ggml_type) {
    case 2: native_q4_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 6: native_q5_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 7: iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 8:
        if (q8_tc_exact_v2_launch(weights, x_q8_1, y, n_in, n_out, ncols, stream)) break;
        native_q8_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        break;
    case 20: native_iq4_nl_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 11: native_q3_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 12: native_q4_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 13: native_q5_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 14: native_q6_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 23: native_iq4_xs_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 42: native_q2_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 21:
        if (rdna_kq_mmvq(21, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); break; }
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 16: case 17: case 18: case 19: case 22: case 29:
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
}

#if !defined(STRATA_HIP_GFX906)
std::size_t native_q8_1_il_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols, Q8K, STRATA_VERIFY_MAX_T);
    return std::size_t(n_in / Q8K) * std::size_t(native_q8_1_il_cp(ncols)) * (16 * sizeof(int) + sizeof(float));
}

#include "native_mmvq_quantize_il.cuh"
#include "native_mmvq_il_pf_86_q4.cuh"
#include "native_mmvq_mmvq_il.cuh"
#else  // STRATA_HIP_GFX906: no interleaved path
std::size_t native_q8_1_il_bytes(int n_in, int ncols) { return native_q8_1_bytes(n_in, ncols) * 2; }
void native_quantize_q8_1_il(const float*, void*, void*, int, int, void*) {
    throw std::invalid_argument("native_quantize_q8_1_il is CUDA only");
}
void native_q8_1_interleave(const void*, void*, int, int, void*) {
    throw std::invalid_argument("native_q8_1_interleave is CUDA only");
}
bool native_mmvq_il_supported(int, int, int) { return false; }
int native_mmvq_il_rows_for(int, int, int, int) { return 0; }
void native_mmvq_il(int ggml_type, const void* weights, const void* x_q8_1, const void*, float* y, int n_in, int n_out,
                    int ncols, void* stream) {
    native_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream);
}
void native_mmvq_il_tune(int) {}
bool native_mmvq_set_q8_unroll(int) { return false; }
void native_mmvq_il_pf(int) {}
#endif  // !STRATA_HIP_GFX906

} // namespace strata::kernels
