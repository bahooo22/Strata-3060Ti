// pack: nemochonk_bitplane_head_impl.cuh - part 01 of the nemochonk_bitplane_head split. ProgressiveBitplaneLmHead and bitplane pass kernels
// =============================================================================
// engine/src/nemochonk/nemochonk_bitplane_head.cu
//
// Progressive Split Bit-Plane `CODEC_S8_K` LM Head Implementation:
//   - Mode 1: Split `4-Bit + 4-Bit` Hi/Lo Cauchy-Schwarz `min_p`-Lossless Screen
//   - Mode 2: Exact `6-Bit + 2-Bit` Short-List Screen (<= 3 CTAs/SM producer cap)
//   - Row Gather Helper (`extract_exact_vocab_row_fp32`)
//   - `certify_zero_false_negatives` Oracle Verifier
//
// Compiles both under `g++ -x c++ -DNEMOCHONK_SIM_GPU=1 -std=c++20 -O3` and
// native CUDA (`nvcc`) / HIP (`hipcc`).
// =============================================================================

#include "strata/nemochonk/nemochonk_bitplane_head.hpp"
#include "strata/nemochonk/nemochonk_sim_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if !defined(NEMOCHONK_SIM_GPU) && (defined(__CUDACC__) || defined(__HIPCC__))
#define STRATA_NC_BITPLANE_GPU 1
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define sncMalloc             hipMalloc
#define sncFree               hipFree
#define sncMemcpy             hipMemcpy
#define sncMemcpyAsync        hipMemcpyAsync
#define sncMemsetAsync        hipMemsetAsync
#define sncStreamSynchronize  hipStreamSynchronize
#define sncDeviceGetAttribute hipDeviceGetAttribute
#define sncGetDevice          hipGetDevice
#define sncMemcpyH2D          hipMemcpyHostToDevice
#define sncMemcpyD2H          hipMemcpyDeviceToHost
#define sncAttrSmCount        hipDeviceAttributeMultiprocessorCount
#define sncStream_t           hipStream_t
#define sncError_t            hipError_t
#define sncSuccess            hipSuccess
#define sncGetLastError       hipGetLastError
#else
#include <cuda_runtime.h>
#define sncMalloc             cudaMalloc
#define sncFree               cudaFree
#define sncMemcpy             cudaMemcpy
#define sncMemcpyAsync        cudaMemcpyAsync
#define sncMemsetAsync        cudaMemsetAsync
#define sncStreamSynchronize  cudaStreamSynchronize
#define sncDeviceGetAttribute cudaDeviceGetAttribute
#define sncGetDevice          cudaGetDevice
#define sncMemcpyH2D          cudaMemcpyHostToDevice
#define sncMemcpyD2H          cudaMemcpyDeviceToHost
#define sncAttrSmCount        cudaDevAttrMultiProcessorCount
#define sncStream_t           cudaStream_t
#define sncError_t            cudaError_t
#define sncSuccess            cudaSuccess
#define sncGetLastError       cudaGetLastError
#endif
#else
#define STRATA_NC_BITPLANE_GPU 0
#endif

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// DeviceState PIMPL (CUDA / HIP or HostSimGpu)
// -----------------------------------------------------------------------------
struct ProgressiveBitplaneLmHead::DeviceState {
    void*    stream         = nullptr;
    bool     device_ready   = false;
    uint32_t hw_sm_count    = kDefaultSimSmCount;

#if STRATA_NC_BITPLANE_GPU
    float*   d_eff_scales   = nullptr;
    uint8_t* d_hi4          = nullptr;
    uint8_t* d_mid2         = nullptr;
    uint8_t* d_lo2          = nullptr;
    float*   d_h            = nullptr;
    float*   d_h_sum        = nullptr;
    float*   d_h_l1         = nullptr;
    float*   d_y_hi         = nullptr;
    float*   d_ub           = nullptr;
    float*   d_logits       = nullptr;
    uint8_t* d_mask         = nullptr;
    uint32_t* d_pass2_cnt   = nullptr;
    float*   d_lb_max       = nullptr;
    size_t   cap_vocab      = 0;
    size_t   cap_dim        = 0;
#endif

    void release() noexcept {
#if STRATA_NC_BITPLANE_GPU
        auto free_ptr = [](auto*& p) {
            if (p != nullptr) {
                (void)sncFree(p);
                p = nullptr;
            }
        };
        free_ptr(d_eff_scales);
        free_ptr(d_hi4);
        free_ptr(d_mid2);
        free_ptr(d_lo2);
        free_ptr(d_h);
        free_ptr(d_h_sum);
        free_ptr(d_h_l1);
        free_ptr(d_y_hi);
        free_ptr(d_ub);
        free_ptr(d_logits);
        free_ptr(d_mask);
        free_ptr(d_pass2_cnt);
        free_ptr(d_lb_max);
        cap_vocab = 0;
        cap_dim   = 0;
#endif
        device_ready = false;
    }

    ~DeviceState() { release(); }
};

#if STRATA_NC_BITPLANE_GPU
namespace {

__device__ __forceinline__ float atomicMaxFloat(float* addr, float val) {
    int* addr_as_i = reinterpret_cast<int*>(addr);
    int old = *addr_as_i;
    int assumed;
    do {
        assumed = old;
        if (__int_as_float(assumed) >= val) break;
        old = atomicCAS(addr_as_i, assumed, __float_as_int(val));
    } while (assumed != old);
    return __int_as_float(old);
}

__global__ void k_compute_h_stats(
    const float* __restrict__ h,
    size_t num_groups,
    float* __restrict__ h_sum,
    float* __restrict__ h_l1
) {
    const size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= num_groups) return;
    const float* hg = h + g * kSubgroupWeights;
    float s = 0.0f;
    float l1 = 0.0f;
    for (size_t j = 0; j < kSubgroupWeights; ++j) {
        const float v = hg[j];
        s  += v;
        l1 += fabsf(v);
    }
    h_sum[g] = s;
    h_l1[g]  = l1;
}

__global__ void k_bitplane_pass1_4b4b(
    const float*   __restrict__ eff_scales,
    const uint8_t* __restrict__ q_hi4,
    const float*   __restrict__ h,
    const float*   __restrict__ h_sum,
    const float*   __restrict__ h_l1,
    size_t vocab_size,
    size_t num_groups,
    size_t half_k,
    float* __restrict__ y_hi,
    float* __restrict__ ub,
    float* __restrict__ lb_max_out
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float local_lb = -1e38f;

    for (size_t v = tid; v < vocab_size; v += stride) {
        const float*   eff_v = eff_scales + v * num_groups;
        const uint8_t* hi_v  = q_hi4 + v * half_k;
        float acc_hi = 0.0f;
        float acc_ub = 0.0f;
        for (size_t g = 0; g < num_groups; ++g) {
            const float*   hg   = h + g * kSubgroupWeights;
            const uint8_t* hi_g = hi_v + g * 32u;
            float dot_hi = 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                const uint8_t b = hi_g[j];
                const float qh0 = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
                const float qh1 = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
                dot_hi += qh0 * hg[2u * j + 0u] + qh1 * hg[2u * j + 1u];
            }
            const float e_g = eff_v[g];
            acc_hi += e_g * (16.0f * dot_hi + 7.5f * h_sum[g]);
            acc_ub += e_g * h_l1[g];
        }
        acc_ub *= 7.5f;
        y_hi[v] = acc_hi;
        ub[v]   = acc_ub;
        local_lb = fmaxf(local_lb, acc_hi - acc_ub);
    }
    if (local_lb > -1e37f) {
        atomicMaxFloat(lb_max_out, local_lb);
    }
}

__global__ void k_bitplane_pass2_4b4b(
    const float*   __restrict__ eff_scales,
    const uint8_t* __restrict__ q_mid2,
    const uint8_t* __restrict__ q_lo2,
    const float*   __restrict__ h,
    const float*   __restrict__ y_hi,
    const float*   __restrict__ ub,
    const float*   __restrict__ lb_max_ptr,
    float          log_minp_shift,
    size_t         vocab_size,
    size_t         num_groups,
    size_t         quarter_k,
    float*         __restrict__ out_logits,
    uint8_t*       __restrict__ pass2_mask,
    uint32_t*      __restrict__ pass2_cnt
) {
    const float thresh = (*lb_max_ptr) + log_minp_shift - 1e-5f;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t local_cnt = 0u;

    for (size_t v = tid; v < vocab_size; v += stride) {
        if (y_hi[v] + ub[v] >= thresh) {
            pass2_mask[v] = 1u;
            ++local_cnt;
            const float*   eff_v = eff_scales + v * num_groups;
            const uint8_t* m2_v  = q_mid2 + v * quarter_k;
            const uint8_t* l2_v  = q_lo2  + v * quarter_k;
            float acc_lo = 0.0f;
            for (size_t g = 0; g < num_groups; ++g) {
                const float*   hg   = h + g * kSubgroupWeights;
                const uint8_t* m2_g = m2_v + g * 16u;
                const uint8_t* l2_g = l2_v + g * 16u;
                float dot_lo = 0.0f;
                for (size_t k = 0; k < 16u; ++k) {
                    const uint8_t mb = m2_g[k];
                    const uint8_t lb = l2_g[k];
                    for (size_t c = 0; c < 4u; ++c) {
                        const uint32_t q_lo4 = (((mb >> (2u * c)) & 0x03u) << 2) |
                                                ((lb >> (2u * c)) & 0x03u);
                        dot_lo += (static_cast<float>(q_lo4) - 7.5f) * hg[4u * k + c];
                    }
                }
                acc_lo += eff_v[g] * dot_lo;
            }
            out_logits[v] = y_hi[v] + acc_lo;
        } else {
            pass2_mask[v] = 0u;
            out_logits[v] = y_hi[v];
        }
    }
    if (local_cnt > 0u) {
        atomicAdd(pass2_cnt, local_cnt);
    }
}

__global__ void k_bitplane_pass1_6b2b(
    const float*   __restrict__ eff_scales,
    const uint8_t* __restrict__ q_hi4,
    const uint8_t* __restrict__ q_mid2,
    const float*   __restrict__ h,
    const float*   __restrict__ h_sum,
    const float*   __restrict__ h_l1,
    size_t vocab_size,
    size_t num_groups,
    size_t half_k,
    size_t quarter_k,
    float* __restrict__ y_hi,
    float* __restrict__ ub,
    float* __restrict__ lb_max_out
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    float local_lb = -1e38f;

    for (size_t v = tid; v < vocab_size; v += stride) {
        const float*   eff_v = eff_scales + v * num_groups;
        const uint8_t* hi_v  = q_hi4  + v * half_k;
        const uint8_t* m2_v  = q_mid2 + v * quarter_k;
        float acc_hi = 0.0f;
        float acc_ub = 0.0f;
        for (size_t g = 0; g < num_groups; ++g) {
            const float*   hg   = h + g * kSubgroupWeights;
            const uint8_t* hi_g = hi_v + g * 32u;
            const uint8_t* m2_g = m2_v + g * 16u;
            float dot_hi6 = 0.0f;
            for (size_t k = 0; k < 16u; ++k) {
                const uint8_t hb0 = hi_g[2u * k + 0u];
                const uint8_t hb1 = hi_g[2u * k + 1u];
                const uint8_t mb  = m2_g[k];
                const int qh4_0 = static_cast<int>(hb0 & 0x0Fu) - 8;
                const int qh4_1 = static_cast<int>((hb0 >> 4) & 0x0Fu) - 8;
                const int qh4_2 = static_cast<int>(hb1 & 0x0Fu) - 8;
                const int qh4_3 = static_cast<int>((hb1 >> 4) & 0x0Fu) - 8;
                const int qh6_0 = (qh4_0 << 2) | static_cast<int>(mb & 0x03u);
                const int qh6_1 = (qh4_1 << 2) | static_cast<int>((mb >> 2) & 0x03u);
                const int qh6_2 = (qh4_2 << 2) | static_cast<int>((mb >> 4) & 0x03u);
                const int qh6_3 = (qh4_3 << 2) | static_cast<int>((mb >> 6) & 0x03u);
                dot_hi6 += static_cast<float>(qh6_0) * hg[4u * k + 0u]
                         + static_cast<float>(qh6_1) * hg[4u * k + 1u]
                         + static_cast<float>(qh6_2) * hg[4u * k + 2u]
                         + static_cast<float>(qh6_3) * hg[4u * k + 3u];
            }
            const float e_g = eff_v[g];
            acc_hi += e_g * (4.0f * dot_hi6 + 1.5f * h_sum[g]);
            acc_ub += e_g * h_l1[g];
        }
        acc_ub *= 1.5f;
        y_hi[v] = acc_hi;
        ub[v]   = acc_ub;
        local_lb = fmaxf(local_lb, acc_hi - acc_ub);
    }
    if (local_lb > -1e37f) {
        atomicMaxFloat(lb_max_out, local_lb);
    }
}

__global__ void k_bitplane_pass2_6b2b(
    const float*   __restrict__ eff_scales,
    const uint8_t* __restrict__ q_lo2,
    const float*   __restrict__ h,
    const float*   __restrict__ y_hi,
    const float*   __restrict__ ub,
    const float*   __restrict__ lb_max_ptr,
    float          log_minp_shift,
    size_t         vocab_size,
    size_t         num_groups,
    size_t         quarter_k,
    float*         __restrict__ out_logits,
    uint8_t*       __restrict__ pass2_mask,
    uint32_t*      __restrict__ pass2_cnt
) {
    const float thresh = (*lb_max_ptr) + log_minp_shift - 1e-5f;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t local_cnt = 0u;

    for (size_t v = tid; v < vocab_size; v += stride) {
        if (y_hi[v] + ub[v] >= thresh) {
            pass2_mask[v] = 1u;
            ++local_cnt;
            const float*   eff_v = eff_scales + v * num_groups;
            const uint8_t* l2_v  = q_lo2 + v * quarter_k;
            float acc_lo2 = 0.0f;
            for (size_t g = 0; g < num_groups; ++g) {
                const float*   hg   = h + g * kSubgroupWeights;
                const uint8_t* l2_g = l2_v + g * 16u;
                float dot_lo2 = 0.0f;
                for (size_t k = 0; k < 16u; ++k) {
                    const uint8_t lb = l2_g[k];
                    dot_lo2 += (static_cast<float>(lb & 0x03u) - 1.5f) * hg[4u * k + 0u]
                             + (static_cast<float>((lb >> 2) & 0x03u) - 1.5f) * hg[4u * k + 1u]
                             + (static_cast<float>((lb >> 4) & 0x03u) - 1.5f) * hg[4u * k + 2u]
                             + (static_cast<float>((lb >> 6) & 0x03u) - 1.5f) * hg[4u * k + 3u];
                }
                acc_lo2 += eff_v[g] * dot_lo2;
            }
            out_logits[v] = y_hi[v] + acc_lo2;
        } else {
            pass2_mask[v] = 0u;
            out_logits[v] = y_hi[v];
        }
    }
    if (local_cnt > 0u) {
        atomicAdd(pass2_cnt, local_cnt);
    }
}

} // namespace
#endif // STRATA_NC_BITPLANE_GPU

// -----------------------------------------------------------------------------
// ProgressiveBitplaneLmHead Lifecycle & Setup
// -----------------------------------------------------------------------------
ProgressiveBitplaneLmHead::ProgressiveBitplaneLmHead()
    : dev_(std::make_unique<DeviceState>()) {}

ProgressiveBitplaneLmHead::~ProgressiveBitplaneLmHead() = default;
ProgressiveBitplaneLmHead::ProgressiveBitplaneLmHead(ProgressiveBitplaneLmHead&&) noexcept = default;
ProgressiveBitplaneLmHead& ProgressiveBitplaneLmHead::operator=(ProgressiveBitplaneLmHead&&) noexcept = default;

void ProgressiveBitplaneLmHead::clear() noexcept {
    if (dev_) dev_->release();
    vocab_size_ = 0;
    hidden_dim_ = 0;
    num_sb_row_ = 0;
    num_groups_ = 0;
    eff_scales_.clear();
    q_hi4_packed_.clear();
    q_mid2_packed_.clear();
    q_lo2_packed_.clear();
}

void ProgressiveBitplaneLmHead::set_native_stream(void* stream) noexcept {
    if (dev_) dev_->stream = stream;
}

void ProgressiveBitplaneLmHead::set_simulated_sm_count(uint32_t sm_count) noexcept {
    sim_sm_count_ = (sm_count > 0u) ? sm_count : 1u;
    if (dev_) dev_->hw_sm_count = sim_sm_count_;
}

bool ProgressiveBitplaneLmHead::init_from_s8k_bytes(
    const uint8_t* s8k_raw,
    size_t         vocab_size,
    size_t         hidden_dim,
    bool           upload_device
) {
    clear();
    if (s8k_raw == nullptr || vocab_size == 0u || hidden_dim == 0u ||
        (hidden_dim % kSuperblockWeights) != 0u) {
        return false;
    }

    vocab_size_ = vocab_size;
    hidden_dim_ = hidden_dim;
    num_sb_row_ = hidden_dim / kSuperblockWeights;
    num_groups_ = hidden_dim / kSubgroupWeights;

    const size_t half_k    = hidden_dim_ / 2u;
    const size_t quarter_k = hidden_dim_ / 4u;

    eff_scales_.resize(vocab_size_ * num_groups_);
    q_hi4_packed_.resize(vocab_size_ * half_k);
    q_mid2_packed_.resize(vocab_size_ * quarter_k);
    q_lo2_packed_.resize(vocab_size_ * quarter_k);

    const size_t row_s8k_bytes = num_sb_row_ * 262u;
    for (size_t v = 0; v < vocab_size_; ++v) {
        const uint8_t* row_ptr = s8k_raw + v * row_s8k_bytes;
        float*         eff_dst = eff_scales_.data() + v * num_groups_;
        uint8_t*       hi4_dst = q_hi4_packed_.data() + v * half_k;
        uint8_t*       m2_dst  = q_mid2_packed_.data() + v * quarter_k;
        uint8_t*       l2_dst  = q_lo2_packed_.data() + v * quarter_k;

        for (size_t sb = 0; sb < num_sb_row_; ++sb) {
            const uint8_t* bp = row_ptr + sb * 262u;
            uint16_t d_f16 = 0u;
            std::memcpy(&d_f16, bp, sizeof(uint16_t));
            const float d_eff = bitplane_detail::fp16_to_fp32(d_f16);
            for (size_t g = 0; g < 4u; ++g) {
                eff_dst[sb * 4u + g] = d_eff * (static_cast<float>(bp[2u + g]) / 255.0f);
            }

            const int8_t* q = reinterpret_cast<const int8_t*>(bp + 6u);
            uint8_t* hi4_sb = hi4_dst + sb * 128u;
            uint8_t* m2_sb  = m2_dst  + sb * 64u;
            uint8_t* l2_sb  = l2_dst  + sb * 64u;

            for (size_t j = 0; j < 128u; ++j) {
                const int8_t  q0    = q[2u * j + 0u];
                const int8_t  q1    = q[2u * j + 1u];
                const int8_t  q0_hi = static_cast<int8_t>(q0 >> 4);
                const int8_t  q1_hi = static_cast<int8_t>(q1 >> 4);
                const uint8_t n0_hi = static_cast<uint8_t>(q0_hi + 8) & 0x0Fu;
                const uint8_t n1_hi = static_cast<uint8_t>(q1_hi + 8) & 0x0Fu;
                hi4_sb[j] = static_cast<uint8_t>(n0_hi | (n1_hi << 4));
            }

            for (size_t k = 0; k < 64u; ++k) {
                uint8_t mb = 0u;
                uint8_t lb = 0u;
                for (size_t c = 0; c < 4u; ++c) {
                    const uint8_t qu = static_cast<uint8_t>(q[4u * k + c]);
                    const uint8_t m2 = (qu >> 2) & 0x03u;
                    const uint8_t l2 = qu & 0x03u;
                    mb |= static_cast<uint8_t>(m2 << (2u * c));
                    lb |= static_cast<uint8_t>(l2 << (2u * c));
                }
                m2_sb[k] = mb;
                l2_sb[k] = lb;
            }
        }
    }

#if STRATA_NC_BITPLANE_GPU
    if (upload_device) {
        int dev_id = 0;
        int sm_cnt = static_cast<int>(kDefaultSimSmCount);
        if (sncGetDevice(&dev_id) == sncSuccess) {
            (void)sncDeviceGetAttribute(&sm_cnt, sncAttrSmCount, dev_id);
        }
        dev_->hw_sm_count = (sm_cnt > 0) ? static_cast<uint32_t>(sm_cnt) : kDefaultSimSmCount;

        bool ok =
            sncMalloc(reinterpret_cast<void**>(&dev_->d_eff_scales), eff_scales_.size() * sizeof(float)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_hi4), q_hi4_packed_.size()) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_mid2), q_mid2_packed_.size()) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_lo2), q_lo2_packed_.size()) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_h), hidden_dim_ * sizeof(float)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_h_sum), num_groups_ * sizeof(float)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_h_l1), num_groups_ * sizeof(float)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_y_hi), vocab_size_ * sizeof(float)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_ub), vocab_size_ * sizeof(float)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_logits), vocab_size_ * sizeof(float)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_mask), vocab_size_ * sizeof(uint8_t)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_pass2_cnt), sizeof(uint32_t)) == sncSuccess &&
            sncMalloc(reinterpret_cast<void**>(&dev_->d_lb_max), sizeof(float)) == sncSuccess;

        if (ok) {
            ok =
                sncMemcpy(dev_->d_eff_scales, eff_scales_.data(), eff_scales_.size() * sizeof(float), sncMemcpyH2D) == sncSuccess &&
                sncMemcpy(dev_->d_hi4, q_hi4_packed_.data(), q_hi4_packed_.size(), sncMemcpyH2D) == sncSuccess &&
                sncMemcpy(dev_->d_mid2, q_mid2_packed_.data(), q_mid2_packed_.size(), sncMemcpyH2D) == sncSuccess &&
                sncMemcpy(dev_->d_lo2, q_lo2_packed_.data(), q_lo2_packed_.size(), sncMemcpyH2D) == sncSuccess;
        }
        if (ok) {
            dev_->cap_vocab    = vocab_size_;
            dev_->cap_dim      = hidden_dim_;
            dev_->device_ready = true;
        } else {
            dev_->release();
        }
    }
#else
    (void)upload_device;
    if (dev_) dev_->hw_sm_count = sim_sm_count_;
#endif
    return true;
}

bool ProgressiveBitplaneLmHead::init_from_fp32_weights(
    const float* w_fp32,
    size_t       vocab_size,
    size_t       hidden_dim,
    bool         upload_device
) {
    if (w_fp32 == nullptr || vocab_size == 0u || hidden_dim == 0u ||
        (hidden_dim % kSuperblockWeights) != 0u) {
        return false;
    }
    const size_t row_s8k_bytes = (hidden_dim / kSuperblockWeights) * 262u;
    std::vector<uint8_t> s8k_buf(vocab_size * row_s8k_bytes);
    for (size_t v = 0; v < vocab_size; ++v) {
        pack_s8k_row_from_fp32(w_fp32 + v * hidden_dim, hidden_dim, s8k_buf.data() + v * row_s8k_bytes);
    }
    return init_from_s8k_bytes(s8k_buf.data(), vocab_size, hidden_dim, upload_device);
}

namespace {

inline float compute_log_minp_shift(float min_p, float temperature) noexcept {
    if (min_p <= 0.0f) return -std::numeric_limits<float>::infinity();
    if (temperature <= 1e-7f || min_p >= 1.0f) return 0.0f;
    return temperature * std::log(min_p);
}

inline void compute_host_h_stats(
    const float* h,
    size_t       num_groups,
    float*       h_sum,
    float*       h_l1
) noexcept {
    for (size_t g = 0; g < num_groups; ++g) {
        const float* hg = h + g * kSubgroupWeights;
        float s  = 0.0f;
        float l1 = 0.0f;
        for (size_t j = 0; j < kSubgroupWeights; ++j) {
            const float x = hg[j];
            s  += x;
            l1 += std::fabs(x);
        }
        h_sum[g] = s;
        h_l1[g]  = l1;
    }
}

} // namespace

// -----------------------------------------------------------------------------
// Mode 1: Split `4-Bit + 4-Bit` Hi/Lo Cauchy-Schwarz `min_p`-Lossless Screen
