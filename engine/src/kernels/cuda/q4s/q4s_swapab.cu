// q4s_swapab.cu - B-side port of the q4lite monomoe_swapab kernel (Q4S / qwen4exp, env-gated).
// The kernel body lives in q4s_swapab.cuh (ported read-only from engine/src/q4lite/q4_monomoe_swapab.cuh);
// this TU adapts the B-side inputs (Q4sBlobHeader blobs) to the ported API and exposes q4s_swapab_grouped.
#include "q4s_swapab.cuh"
#include "strata/kernels/q4s_swapab.hpp"
#include "strata/core/q4s_header.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::kernels {
namespace {

constexpr int kSwapabMaxDevices = 64;
constexpr int kSwapabMaxExp = 256;

struct SwapabTables {
    q4s_swapab::SwapabDesc* desc = nullptr;   // [n_exp]
    const uint8_t** slab = nullptr;               // [n_exp] -> body (header + 256)
    uint32_t* e8p = nullptr;
    uint32_t* trit = nullptr;
    int n_exp = 0;
};

SwapabTables g_sw[kSwapabMaxDevices];
std::mutex g_sw_mu;

bool swapab_tables(int dev, int n_exp, SwapabTables*& out) {
    const int slot = dev & (kSwapabMaxDevices - 1);
    if (g_sw[slot].desc && g_sw[slot].slab && g_sw[slot].e8p && g_sw[slot].n_exp >= n_exp) {
        out = &g_sw[slot];
        return true;
    }
    std::lock_guard<std::mutex> lk(g_sw_mu);
    if (g_sw[slot].desc && g_sw[slot].slab && g_sw[slot].e8p && g_sw[slot].n_exp >= n_exp) {
        out = &g_sw[slot];
        return true;
    }
    SwapabTables t;
    t.n_exp = n_exp;
    bool ok = (cudaMalloc(reinterpret_cast<void**>(&t.desc), (size_t) n_exp * sizeof(q4s_swapab::SwapabDesc)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&t.slab), (size_t) n_exp * sizeof(const uint8_t*)) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&t.e8p), 2048) == cudaSuccess) &&
              (cudaMalloc(reinterpret_cast<void**>(&t.trit), 2048) == cudaSuccess);
    if (ok) {
        ok = (cudaMemset(t.desc, 0, (size_t) n_exp * sizeof(q4s_swapab::SwapabDesc)) == cudaSuccess) &&
             (cudaMemset(t.slab, 0, (size_t) n_exp * sizeof(const uint8_t*)) == cudaSuccess);
    }
    if (ok) {
        uint8_t e8p_host[2048];
        strata::q4lite::build_e8p_codebook(e8p_host);
        uint32_t trit_host[512] = {};
        for (int b = 0; b < 243; ++b) {
            int x = b;
            uint32_t lo = 0;
            for (int j = 0; j < 4; ++j) {
                lo |= static_cast<uint32_t>(((x % 3) - 1) & 0xFF) << (8 * j);
                x /= 3;
            }
            trit_host[2 * b] = lo;
            trit_host[2 * b + 1] = static_cast<uint32_t>(((x % 3) - 1) & 0xFF);
        }
        ok = (cudaMemcpy(t.e8p, e8p_host, 2048, cudaMemcpyHostToDevice) == cudaSuccess) &&
             (cudaMemcpy(t.trit, trit_host, 2048, cudaMemcpyHostToDevice) == cudaSuccess);
    }
    if (!ok) {
        cudaFree(t.desc); cudaFree(t.slab); cudaFree(t.e8p); cudaFree(t.trit);
        (void) cudaGetLastError();
        return false;
    }
    g_sw[slot] = t;
    out = &g_sw[slot];
    return true;
}

// Fill desc[e] / slab[e] for the experts present in the plan (blob_ptr[g] -> Q4sBlobHeader).
__global__ void k_swapab_prep(const unsigned long long* blob_ptr, const int32_t* n_groups_dev, int cap_groups,
                              q4s_swapab::SwapabDesc* desc, const uint8_t** slab) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    int ng = cap_groups;
    if (n_groups_dev) ng = *n_groups_dev;
    if (g >= ng) return;
    const strata::core::Q4sBlobHeader* h = reinterpret_cast<const strata::core::Q4sBlobHeader*>(blob_ptr[g]);
    if (!h) return;
    const int e = (int) h->expert;
    if (e < 0 || e >= kSwapabMaxExp) return;
    q4s_swapab::SwapabDesc d;   // {uint64_t off; int gu_code, dn_code, dn_off, body_bytes;}
    d.off = 0;
    d.gu_code = (int) h->gu_code;
    d.dn_code = (int) h->dn_code;
    d.dn_off = (int) h->dn_off;
    d.body_bytes = (int) h->body_bytes;
    d.sxd_off = (int) h->sxd_off;
    d.gu_off = (int) h->gu_off;
    desc[e] = d;
    slab[e] = reinterpret_cast<const uint8_t*>(h) + strata::core::kQ4sHeaderBytes;
}

}  // namespace

bool q4s_swapab_on() {
    const char* e = std::getenv("STRATA_Q4S_SWAPAB");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
}

bool q4s_swapab_exact() {
    const char* e = std::getenv("STRATA_Q4S_SWAPAB_EXACT");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
}

bool q4s_swapab_grouped(const unsigned long long* blob_ptr, const int32_t* n_groups_dev, int cap_groups,
                        const int32_t* ids, const float* rw, const float* xr_f32,
                        int M, int top_k, int n_embd, int n_ff, int n_exp,
                        float* y_out, int device, void* stream) {
    if (!q4s_swapab_on()) return false;
    if (M < 1 || M > 8 || top_k < 1 || top_k > 8 || n_exp < 1 || n_exp > kSwapabMaxExp ||
        n_embd < 256 || n_embd > 2048 || n_ff < 256 || n_ff > 512 ||
        (n_embd & 255) != 0 || (n_ff & 255) != 0) {
        return false;
    }
    if (blob_ptr == nullptr || ids == nullptr || rw == nullptr || xr_f32 == nullptr || y_out == nullptr) return false;
    {
        static bool s_reported = false;
        if (!s_reported) {
            s_reported = true;
            std::fprintf(stderr, "[q4s_swapab] first call: M=%d top_k=%d D=%d I=%d n_exp=%d exact=%d\n",
                         M, top_k, n_embd, n_ff, n_exp, (int) q4s_swapab_exact());
        }
    }
    const int dev = (device >= 0) ? device : 0;
    SwapabTables* t = nullptr;
    if (!swapab_tables(dev, n_exp, t)) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int ng = (n_groups_dev ? cap_groups : cap_groups);
    if (ng > 0) {
        const int threads = 128;
        k_swapab_prep<<<(ng + threads - 1) / threads, threads, 0, s>>>(blob_ptr, n_groups_dev, cap_groups, t->desc, t->slab);
    }
    if (!q4s_swapab::monomoe_swapab_init(dev)) return false;
    q4s_swapab::MonoMoeSharedMat no_shared{};
    return q4s_swapab::monomoe_swapab_run(nullptr, t->desc, 0, n_exp, t->slab, no_shared,
                                         ids, rw, nullptr, xr_f32, M, top_k, n_embd, n_ff,
                                         y_out, t->e8p, q4s_swapab_exact(), dev, s);
}

}  // namespace strata::kernels

namespace strata::kernels {
namespace {
__global__ void k_swapab_add_shared(float* __restrict__ y, const float* __restrict__ sh, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += sh[i];
}
}  // namespace

void q4s_swapab_add_shared(float* y, const float* shared, int M, int n_embd, void* stream) {
    if (M <= 0 || n_embd <= 0 || y == nullptr || shared == nullptr) return;
    const int64_t n = (int64_t) M * n_embd;
    const int threads = 256;
    k_swapab_add_shared<<<(unsigned) ((n + threads - 1) / threads), threads, 0, static_cast<cudaStream_t>(stream)>>>(y, shared, n);
}
}  // namespace strata::kernels
