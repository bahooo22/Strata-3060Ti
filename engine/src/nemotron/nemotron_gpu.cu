// src/nemotron/nemotron_gpu.cu - the first CUDA decode path for Nemotron 3.5 Lightning (see nemotron_gpu.hpp).
// The arithmetic matches the CPU reference (nemotron_forward.cpp); quantized matvecs use the strata_kernels
// native_mmvq family (IQ4_NL / IQ4_XS / Q8_0 via q8_1 activations), attention is three small kernels over an fp16
// K/V cache; Mamba-2 conv/scan and RMSNorm stay on the CPU.
#include "nemotron_gpu.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "nemotron_tensor.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/types.hpp"

namespace strata::nemotron {

namespace {

inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float softplus_f(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }
inline float relu_sqr_f(float x) { return x > 0.0f ? x * x : 0.0f; }

void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemotron gpu: ") + what + ": " + cudaGetErrorString(e));
}

const float* f32_ptr(const GgufFile& f, const TensorInfo& t) {
    if (t.type != (uint32_t)strata::quant::Type::F32)
        throw std::runtime_error("nemotron: tensor " + t.name + " expected F32");
    return reinterpret_cast<const float*>(f.tensor_data(t));
}

// ---------------------------------------------------------------- kernels
__global__ void k_kv_store(const float* k, const float* v, __half* kc, __half* vc, int kv_dim) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < kv_dim) {
        kc[i] = __float2half(k[i]);
        vc[i] = __float2half(v[i]);
    }
}

__global__ void k_attn_scores(const float* q, const __half* kc, float* scores, int n_head, int kvh, int klen,
                              int n_pos, float scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= n_pos) return;
    const int kv = h / (n_head / kvh);
    const float* qh = q + h * klen;
    const __half* kt = kc + ((size_t)t * kvh + kv) * klen;
    float s = 0.0f;
    for (int d = 0; d < klen; ++d) s += qh[d] * __half2float(kt[d]);
    scores[(size_t)h * n_pos + t] = s * scale;
}

__global__ void k_attn_softmax(float* scores, int n_pos, int n_head) {
    const int h = blockIdx.x;
    float* s = scores + (size_t)h * n_pos;
    __shared__ float red[256];
    const int tid = threadIdx.x;
    float mx = -INFINITY;
    for (int t = tid; t < n_pos; t += blockDim.x) mx = fmaxf(mx, s[t]);
    red[tid] = mx;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    const float m = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int t = tid; t < n_pos; t += blockDim.x) {
        const float e = __expf(s[t] - m);
        s[t] = e;
        sum += e;
    }
    red[tid] = sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float inv = 1.0f / red[0];
    __syncthreads();
    for (int t = tid; t < n_pos; t += blockDim.x) s[t] *= inv;
}

__global__ void k_attn_out(const float* scores, const __half* vc, float* out, int n_head, int kvh, int vlen, int n_pos) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= vlen) return;
    const int kv = h / (n_head / kvh);
    const float* p = scores + (size_t)h * n_pos;
    const size_t stride = (size_t)kvh * vlen;
    const __half* v = vc + (size_t)kv * vlen + d;
    float acc = 0.0f;
    for (int t = 0; t < n_pos; ++t) acc += p[t] * __half2float(v[(size_t)t * stride]);
    out[h * vlen + d] = acc;
}

__global__ void k_relu_sqr(float* x, int n) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) {
        const float v = x[i];
        x[i] = v > 0.0f ? v * v : 0.0f;
    }
}

}  // namespace

// ---------------------------------------------------------------- Impl
struct GpuForward::Impl {
    struct Mat {
        const void* w = nullptr;
        int type = 0;
        int n_in = 0;
        int n_out = 0;
    };
    struct Layer {
        Mat ssm_in, ssm_out;
        Mat aq, ak, av, ao;
        Mat up_shexp, down_shexp;
        int mamba_slot = -1;
        int attn_slot = -1;
    };

    const Geometry* g = nullptr;
    const Weights* w = nullptr;
    const GgufFile* f = nullptr;
    int64_t max_ctx = 0;
    int64_t pos = 0;
    cudaStream_t st = nullptr;

    std::vector<Layer> layers;
    Mat head;                 // lm_head in VRAM (Q8_0)
    Matrix embed_cpu;         // token_embd (host dequant_row)

    // device scratch
    float* d_x = nullptr;     // n_embd (max n_in)
    void* d_xq = nullptr;     // q8_1 blocks for n_embd / d_inner
    void* d_xq2 = nullptr;    // q8_1 blocks for expert ff / shared_ff / d_inner
    float* d_y = nullptr;     // max n_out (n_vocab)
    float* d_ff = nullptr;    // expert ff / shared_ff scratch
    float* d_q = nullptr;     // n_head * klen
    float* d_k = nullptr;     // kv_dim
    float* d_v = nullptr;     // kv_dim
    float* d_attn = nullptr;  // n_head * vlen
    float* d_scores = nullptr; // n_head * max_ctx
    float* d_moe_out = nullptr; // 8 * n_embd (one row per active expert + shared)

    __half* d_kc = nullptr;   // n_attn * max_ctx * kv_dim
    __half* d_vc = nullptr;
    int64_t kv_dim = 0;
    int64_t kv_stride = 0;    // max_ctx * kv_dim

    uint8_t* d_slots = nullptr;
    int64_t slot_bytes = 0;
    int64_t n_slots = 0;
    int64_t n_loaded = 0;
    std::vector<int> slot_key;
    std::vector<uint64_t> slot_stamp;
    std::unordered_map<int, int> slot_map;
    uint64_t tick = 0;

    size_t dense_bytes = 0;
    size_t kv_bytes = 0;
    size_t slots_bytes = 0;
    size_t slices_free_b = 0, slices_total_b = 0;

    // host state / scratch
    std::vector<float> x_, xn_, proj_, xbc_, y_, hff_, tmp_, out_, router_, probs_;
    std::vector<int> top_idx_;
    std::vector<std::vector<float>> conv_state_, ssm_state_;
    uint64_t hits = 0, misses = 0;

    // helpers ------------------------------------------------------------
    void upload(void** dst, const void* src, size_t bytes) {
        if (bytes == 0) return;
        cu(cudaMalloc(dst, bytes), "cudaMalloc");
        cu(cudaMemcpy(*dst, src, bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
        dense_bytes += bytes;
    }
    Mat upload_mat(const TensorInfo& t) {
        Mat m;
        m.type = (int)t.type;
        m.n_in = (int)t.shape[0];
        m.n_out = 1;
        for (size_t i = 1; i < t.shape.size(); ++i) m.n_out *= (int)t.shape[i];
        const size_t bytes = t.type == 0 ? (size_t)t.elements() * sizeof(float)
                                         : (size_t)strata::quant::row_bytes(m.type, m.n_in) * (size_t)m.n_out;
        void* p = nullptr;
        upload(&p, f->tensor_data(t), bytes);
        m.w = p;
        return m;
    }
    void rmsnorm(const float* x, const float* wgt, float* outv, float eps) const {
        const int64_t n = (int64_t)g->n_embd;
        double ss = 0.0;
        for (int64_t i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
        const float sc = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
        for (int64_t i = 0; i < n; ++i) outv[i] = x[i] * sc * wgt[i];
    }
    void quant_from_host(const void* xh, int n) {
        cu(cudaMemcpyAsync(d_x, xh, (size_t)n * sizeof(float), cudaMemcpyHostToDevice, st), "x h2d");
        strata::kernels::native_quantize_q8_1(d_x, d_xq, n, 1, st);
    }
    void mmvq_q1(const Mat& m, float* ydev) const {
        strata::kernels::native_mmvq(m.type, m.w, d_xq, ydev, m.n_in, m.n_out, 1, st);
    }
    void d2h(float* dst, const float* src, int n) const {
        cu(cudaMemcpyAsync(dst, src, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h");
    }
    void sync() const { cu(cudaStreamSynchronize(st), "sync"); }

    int expert_slot(uint64_t il, int ex);
    void mamba(uint64_t il);
    void attn(uint64_t il);
    void moe(uint64_t il);
};

int GpuForward::Impl::expert_slot(uint64_t il, int ex) {
    const int key = (int)il * (int)g->n_expert + ex;
    auto it = slot_map.find(key);
    if (it != slot_map.end()) {
        ++hits;
        slot_stamp[(size_t)it->second] = ++tick;
        return it->second;
    }
    ++misses;
    if (n_slots <= 0) throw std::runtime_error("nemotron gpu: no expert slots (VRAM budget too small)");
    int s;
    if (n_loaded < n_slots) {
        s = (int)n_loaded++;
    } else {
        s = (int)(std::min_element(slot_stamp.begin(), slot_stamp.end()) - slot_stamp.begin());
        slot_map.erase(slot_key[(size_t)s]);
    }
    const LayerWeights& lw = w->layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t ff = (int64_t)g->expert_ff;
    const size_t up_row = strata::quant::row_bytes((int)lw.ffn_up_exps->type, e);
    const size_t dn_row = strata::quant::row_bytes((int)lw.ffn_down_exps->type, ff);
    if ((int64_t)up_row * ff + (int64_t)dn_row * e != slot_bytes)
        throw std::runtime_error("nemotron gpu: expert slot size mismatch in layer " + std::to_string(il));
    const uint8_t* up = f->tensor_data(*lw.ffn_up_exps) + (size_t)ex * (size_t)ff * up_row;
    const uint8_t* dn = f->tensor_data(*lw.ffn_down_exps) + (size_t)ex * (size_t)e * dn_row;
    uint8_t* dst = d_slots + (size_t)s * (size_t)slot_bytes;
    cu(cudaMemcpyAsync(dst, up, (size_t)ff * up_row, cudaMemcpyHostToDevice, st), "slot up h2d");
    cu(cudaMemcpyAsync(dst + (size_t)ff * up_row, dn, (size_t)e * dn_row, cudaMemcpyHostToDevice, st), "slot down h2d");
    slot_key[(size_t)s] = key;
    slot_map[key] = s;
    slot_stamp[(size_t)s] = ++tick;
    return s;
}

void GpuForward::Impl::mamba(uint64_t il) {
    const Layer& L = layers[(size_t)il];
    const LayerWeights& lw = w->layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t d_inner = (int64_t)g->ssm_inner;
    const int64_t d_state = (int64_t)g->ssm_state;
    const int64_t n_group = (int64_t)g->ssm_group;
    const int64_t n_head = (int64_t)g->ssm_dt_rank;
    const int64_t d_conv = (int64_t)g->ssm_conv;
    const int64_t head_dim = d_inner / n_head;
    const int64_t conv_dim = d_inner + 2 * n_group * d_state;
    const int64_t d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_head;

    quant_from_host(xn_.data(), (int)e);
    mmvq_q1(L.ssm_in, d_y);
    d2h(proj_.data(), d_y, (int)d_in_proj);
    sync();

    // conv1d + scan on the CPU (same arithmetic as the reference)
    const float* cw = f32_ptr(*f, *lw.ssm_conv1d);
    const float* cb = f32_ptr(*f, *lw.ssm_conv1d_b);
    float* stt = conv_state_[(size_t)L.mamba_slot].data();
    for (int64_t c = 0; c < conv_dim; ++c) {
        float acc = cb[c];
        for (int64_t k = 0; k < d_conv - 1; ++k) acc += stt[k * conv_dim + c] * cw[c * d_conv + k];
        const float cur = proj_[(size_t)(d_inner + c)];
        acc += cur * cw[c * d_conv + (d_conv - 1)];
        for (int64_t k = 0; k + 1 < d_conv - 1; ++k) stt[k * conv_dim + c] = stt[(k + 1) * conv_dim + c];
        stt[(d_conv - 2) * conv_dim + c] = cur;
        xbc_[(size_t)c] = silu_f(acc);
    }
    const float* dt_b = f32_ptr(*f, *lw.ssm_dt_b);
    const float* A = f32_ptr(*f, *lw.ssm_a);
    const float* D = f32_ptr(*f, *lw.ssm_d);
    float* ss = ssm_state_[(size_t)L.mamba_slot].data();
    const int64_t heads_per_group = n_head / n_group;
    const float* dt_raw = proj_.data() + d_inner + conv_dim;
    for (int64_t h = 0; h < n_head; ++h) {
        const float dt_sp = softplus_f(dt_raw[h] + dt_b[h]);
        const float dA = std::exp(dt_sp * A[h]);
        const int64_t grp = h / heads_per_group;
        const float* B = xbc_.data() + d_inner + grp * d_state;
        const float* C = xbc_.data() + d_inner + n_group * d_state + grp * d_state;
        for (int64_t d = 0; d < head_dim; ++d) {
            const int64_t i = h * head_dim + d;
            const float xd = xbc_[(size_t)i] * dt_sp;
            float* srow = ss + i * d_state;
            float sum = 0.0f;
            for (int64_t s = 0; s < d_state; ++s) {
                const float val = srow[s] * dA + xd * B[s];
                srow[s] = val;
                sum += val * C[s];
            }
            y_[(size_t)i] = sum + xbc_[(size_t)i] * D[h];
        }
    }
    for (int64_t i = 0; i < d_inner; ++i) y_[(size_t)i] = silu_f(proj_[(size_t)i]) * y_[(size_t)i];
    const float* nw = f32_ptr(*f, *lw.ssm_norm);
    const int64_t gs = d_inner / n_group;
    for (int64_t grp = 0; grp < n_group; ++grp) {
        double ssq = 0.0;
        for (int64_t j = 0; j < gs; ++j) {
            const float v = y_[(size_t)(grp * gs + j)];
            ssq += (double)v * (double)v;
        }
        const float inv = 1.0f / std::sqrt((float)(ssq / (double)gs) + (float)g->eps);
        for (int64_t j = 0; j < gs; ++j) y_[(size_t)(grp * gs + j)] = y_[(size_t)(grp * gs + j)] * inv * nw[grp * gs + j];
    }

    quant_from_host(y_.data(), (int)d_inner);
    mmvq_q1(L.ssm_out, d_y);
    d2h(out_.data(), d_y, (int)e);
    sync();
}

void GpuForward::Impl::attn(uint64_t il) {
    const Layer& L = layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t n_head = (int64_t)g->n_head;
    const int64_t kvh = (int64_t)g->kv_heads[(size_t)il];
    const int64_t klen = (int64_t)g->key_len;
    const int64_t vlen = (int64_t)g->value_len;
    const int64_t kvd = kvh * klen;
    const int64_t n_pos = pos + 1;
    __half* kc = d_kc + (size_t)L.attn_slot * (size_t)kv_stride;
    __half* vc = d_vc + (size_t)L.attn_slot * (size_t)kv_stride;
    __half* kc_pos = kc + (size_t)pos * (size_t)kvd;
    __half* vc_pos = vc + (size_t)pos * (size_t)kvd;

    quant_from_host(xn_.data(), (int)e);
    mmvq_q1(L.aq, d_q);
    mmvq_q1(L.ak, d_k);
    mmvq_q1(L.av, d_v);
    k_kv_store<<<(unsigned int)((kvd + 255) / 256), 256, 0, st>>>(d_k, d_v, kc_pos, vc_pos, (int)kvd);
    const float kq_scale = 1.0f / std::sqrt((float)klen);
    const unsigned int tb = (unsigned int)((n_pos + 127) / 128);
    k_attn_scores<<<dim3((unsigned int)n_head, tb), 128, 0, st>>>(d_q, kc, d_scores, (int)n_head, (int)kvh, (int)klen,
                                                                 (int)n_pos, kq_scale);
    k_attn_softmax<<<(unsigned int)n_head, 256, 0, st>>>(d_scores, (int)n_pos, (int)n_head);
    k_attn_out<<<(unsigned int)n_head, (unsigned int)vlen, 0, st>>>(d_scores, vc, d_attn, (int)n_head, (int)kvh,
                                                                  (int)vlen, (int)n_pos);
    strata::kernels::native_quantize_q8_1(d_attn, d_xq, (int)(n_head * vlen), 1, st);
    strata::kernels::native_mmvq(L.ao.type, L.ao.w, d_xq, d_y, (int)L.ao.n_in, (int)L.ao.n_out, 1, st);
    d2h(out_.data(), d_y, (int)e);
    sync();
}

void GpuForward::Impl::moe(uint64_t il) {
    const Layer& L = layers[(size_t)il];
    const LayerWeights& lw = w->layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t n_exp = (int64_t)g->n_expert;
    const int64_t used = (int64_t)g->n_expert_used;
    const int64_t ff = (int64_t)g->expert_ff;
    const int64_t sff = (int64_t)g->shared_ff;

    // router on the CPU (F32 gate: 128 x 2688)
    const float* gate = f32_ptr(*f, *lw.ffn_gate_inp);
    for (int64_t r = 0; r < n_exp; ++r) {
        const float* row = gate + r * e;
        float s = 0.0f;
        for (int64_t j = 0; j < e; ++j) s += row[j] * xn_[(size_t)j];
        router_[(size_t)r] = s;
    }
    const float* bias = f32_ptr(*f, *lw.exp_probs_b);
    for (int64_t i = 0; i < n_exp; ++i) probs_[(size_t)i] = sigmoid_f(router_[(size_t)i]);
    std::iota(top_idx_.begin(), top_idx_.end(), 0);
    std::partial_sort(top_idx_.begin(), top_idx_.begin() + used, top_idx_.end(),
                      [&](int a, int b) { return probs_[(size_t)a] + bias[a] > probs_[(size_t)b] + bias[b]; });
    float wsum = 0.0f;
    for (int64_t i = 0; i < used; ++i) wsum += probs_[(size_t)top_idx_[(size_t)i]];
    if (g->expert_weights_norm) wsum = std::max(wsum, 6.103515625e-5f);
    else wsum = 1.0f;
    const float wscale = (float)g->expert_weights_scale;

    quant_from_host(xn_.data(), (int)e);

    // expert slices: up -> relu^2 -> down, one row of d_moe_out per selected expert
    const size_t up_rb = strata::quant::row_bytes((int)lw.ffn_up_exps->type, e);
    for (int64_t i = 0; i < used; ++i) {
        const int ex = top_idx_[(size_t)i];
        const int s = expert_slot(il, ex);
        const uint8_t* slot = d_slots + (size_t)s * (size_t)slot_bytes;
        const uint8_t* up = slot;
        const uint8_t* dn_ptr = slot + (size_t)ff * up_rb;
        strata::kernels::native_mmvq((int)lw.ffn_up_exps->type, up, d_xq, d_ff, (int)e, (int)ff, 1, st);
        const int nblk = (int)((ff + 255) / 256);
        k_relu_sqr<<<nblk, 256, 0, st>>>(d_ff, (int)ff);
        strata::kernels::native_quantize_q8_1(d_ff, d_xq2, (int)ff, 1, st);
        strata::kernels::native_mmvq((int)lw.ffn_down_exps->type, dn_ptr, d_xq2, d_moe_out + (size_t)i * (size_t)e,
                                     (int)ff, (int)e, 1, st);
    }
    // shared expert: up_shexp -> relu^2 -> down_shexp
    strata::kernels::native_mmvq(L.up_shexp.type, L.up_shexp.w, d_xq, d_ff, (int)e, (int)sff, 1, st);
    k_relu_sqr<<<((int)(sff + 255) / 256), 256, 0, st>>>(d_ff, (int)sff);
    strata::kernels::native_quantize_q8_1(d_ff, d_xq2, (int)sff, 1, st);
    strata::kernels::native_mmvq(L.down_shexp.type, L.down_shexp.w, d_xq2, d_moe_out + (size_t)used * (size_t)e,
                                 (int)sff, (int)e, 1, st);
    d2h(tmp_.data(), d_moe_out, (int)((used + 1) * e));
    sync();

    std::fill(out_.begin(), out_.end(), 0.0f);
    const float mul = wscale / wsum;
    for (int64_t i = 0; i < used; ++i) {
        const float wgt = probs_[(size_t)top_idx_[(size_t)i]] * mul;
        const float* row = tmp_.data() + i * e;
        for (int64_t j = 0; j < e; ++j) out_[(size_t)j] += wgt * row[j];
    }
    const float* srow = tmp_.data() + used * e;
    for (int64_t j = 0; j < e; ++j) out_[(size_t)j] += srow[j];
}

// ---------------------------------------------------------------- GpuForward
GpuForward::GpuForward() = default;
GpuForward::~GpuForward() {
    if (impl_) {
        Impl& I = *impl_;
        if (I.d_kc) cudaFree(I.d_kc);
        if (I.d_vc) cudaFree(I.d_vc);
        if (I.d_slots) cudaFree(I.d_slots);
        if (I.d_scores) cudaFree(I.d_scores);
        if (I.d_moe_out) cudaFree(I.d_moe_out);
        if (I.d_x) cudaFree(I.d_x);
        if (I.d_xq) cudaFree(I.d_xq);
        if (I.d_xq2) cudaFree(I.d_xq2);
        if (I.d_y) cudaFree(I.d_y);
        if (I.d_ff) cudaFree(I.d_ff);
        if (I.d_q) cudaFree(I.d_q);
        if (I.d_k) cudaFree(I.d_k);
        if (I.d_v) cudaFree(I.d_v);
        if (I.d_attn) cudaFree(I.d_attn);
        if (I.st) cudaStreamDestroy(I.st);
        delete impl_;
        impl_ = nullptr;
    }
}

bool GpuForward::init(const Geometry& g, const Weights& w, int64_t max_ctx, double vram_fraction, std::string& err) {
    try {
        if (impl_) { delete impl_; impl_ = nullptr; }
        impl_ = new Impl();
        Impl& I = *impl_;
        I.g = &g;
        I.w = &w;
        I.f = w.file;
        I.max_ctx = max_ctx;
        cu(cudaStreamCreate(&I.st), "stream create");

        const int64_t e = (int64_t)g.n_embd;
        I.embed_cpu = matrix_of(*w.file, *w.token_embd);
        I.head = I.upload_mat(*w.output);

        // verify uniform kv heads and supported types
        int64_t kvh0 = -1;
        for (uint64_t il = 0; il < g.n_trunk; ++il) {
            const LayerWeights& lw = w.layers[(size_t)il];
            if (lw.is_attn) {
                if (kvh0 < 0) kvh0 = (int64_t)g.kv_heads[(size_t)il];
                if ((int64_t)g.kv_heads[(size_t)il] != kvh0) { err = "nemotron gpu: per-layer kv heads differ"; return false; }
            }
        }
        I.kv_dim = kvh0 * (int64_t)g.key_len;
        I.kv_stride = max_ctx * I.kv_dim;

        I.layers.resize((size_t)g.n_trunk);
        int mamba_slot = 0, attn_slot = 0;
        const int64_t ff = (int64_t)g.expert_ff;
        size_t slot_bytes = 0;
        for (uint64_t il = 0; il < g.n_trunk; ++il) {
            const LayerWeights& lw = w.layers[(size_t)il];
            Impl::Layer& L = I.layers[(size_t)il];
            if (lw.is_mamba) {
                L.mamba_slot = mamba_slot++;
                L.ssm_in = I.upload_mat(*lw.ssm_in);
                L.ssm_out = I.upload_mat(*lw.ssm_out);
                if (!strata::kernels::native_mmvq_supported(L.ssm_in.type) ||
                    !strata::kernels::native_mmvq_supported(L.ssm_out.type)) {
                    err = "nemotron gpu: unsupported quant type in mamba layer " + std::to_string(il);
                    return false;
                }
            } else if (lw.is_attn) {
                L.attn_slot = attn_slot++;
                L.aq = I.upload_mat(*lw.attn_q);
                L.ak = I.upload_mat(*lw.attn_k);
                L.av = I.upload_mat(*lw.attn_v);
                L.ao = I.upload_mat(*lw.attn_output);
                if (!strata::kernels::native_mmvq_supported(L.aq.type) || !strata::kernels::native_mmvq_supported(L.ak.type) ||
                    !strata::kernels::native_mmvq_supported(L.av.type) || !strata::kernels::native_mmvq_supported(L.ao.type)) {
                    err = "nemotron gpu: unsupported quant type in attention layer " + std::to_string(il);
                    return false;
                }
            } else {
                L.up_shexp = I.upload_mat(*lw.ffn_up_shexp);
                L.down_shexp = I.upload_mat(*lw.ffn_down_shexp);
                if (slot_bytes == 0) {
                    slot_bytes = (size_t)ff * strata::quant::row_bytes((int)lw.ffn_up_exps->type, e) +
                                 (size_t)e * strata::quant::row_bytes((int)lw.ffn_down_exps->type, ff);
                } else {
                    const size_t sb = (size_t)ff * strata::quant::row_bytes((int)lw.ffn_up_exps->type, e) +
                                      (size_t)e * strata::quant::row_bytes((int)lw.ffn_down_exps->type, ff);
                    if (sb != slot_bytes) { err = "nemotron gpu: mixed expert slot sizes are not supported"; return false; }
                }
                if (!strata::kernels::native_mmvq_supported(L.up_shexp.type) ||
                    !strata::kernels::native_mmvq_supported(L.down_shexp.type)) {
                    err = "nemotron gpu: unsupported quant type in moe layer " + std::to_string(il);
                    return false;
                }
            }
        }
        I.slot_bytes = (int64_t)slot_bytes;

        // scratch
        const int64_t max_in = std::max<int64_t>({e, (int64_t)g.ssm_inner, (int64_t)g.n_head * (int64_t)g.key_len,
                                                  (int64_t)g.shared_ff});
        cu(cudaMalloc((void**)&I.d_x, (size_t)max_in * sizeof(float)), "d_x");
        cu(cudaMalloc((void**)&I.d_xq, (size_t)strata::kernels::native_q8_1_bytes((int)max_in, 1)), "d_xq");
        cu(cudaMalloc((void**)&I.d_xq2, (size_t)strata::kernels::native_q8_1_bytes((int)max_in, 1)), "d_xq2");
        cu(cudaMalloc((void**)&I.d_y, (size_t)g.n_vocab * sizeof(float)), "d_y");
        cu(cudaMalloc((void**)&I.d_ff, (size_t)std::max(g.expert_ff, g.shared_ff) * sizeof(float)), "d_ff");
        cu(cudaMalloc((void**)&I.d_q, (size_t)(g.n_head * g.key_len) * sizeof(float)), "d_q");
        cu(cudaMalloc((void**)&I.d_k, (size_t)I.kv_dim * sizeof(float)), "d_k");
        cu(cudaMalloc((void**)&I.d_v, (size_t)I.kv_dim * sizeof(float)), "d_v");
        cu(cudaMalloc((void**)&I.d_attn, (size_t)(g.n_head * g.value_len) * sizeof(float)), "d_attn");
        cu(cudaMalloc((void**)&I.d_scores, (size_t)g.n_head * (size_t)max_ctx * sizeof(float)), "d_scores");
        cu(cudaMalloc((void**)&I.d_moe_out, (size_t)(g.n_expert_used + 1) * (size_t)e * sizeof(float)), "d_moe_out");
        I.kv_bytes = (size_t)attn_slot * (size_t)I.kv_stride * sizeof(__half) * 2;
        cu(cudaMalloc((void**)&I.d_kc, I.kv_bytes / 2), "d_kc");
        cu(cudaMalloc((void**)&I.d_vc, I.kv_bytes / 2), "d_vc");

        // expert slots from the free VRAM
        size_t free_b = 0, total_b = 0;
        cu(cudaMemGetInfo(&free_b, &total_b), "mem info");
        const size_t reserve = (size_t)(256ull << 20);
        const size_t budget = free_b > reserve ? (size_t)(vram_fraction * (double)(free_b - reserve)) : 0;
        I.n_slots = slot_bytes ? (int64_t)(budget / slot_bytes) : 0;
        I.slices_free_b = free_b;
        I.slices_total_b = total_b;
        if (I.n_slots > 0) {
            cu(cudaMalloc((void**)&I.d_slots, (size_t)I.n_slots * slot_bytes), "d_slots");
            I.slots_bytes = (size_t)I.n_slots * slot_bytes;
        }
        I.slot_key.assign((size_t)I.n_slots, -1);
        I.slot_stamp.assign((size_t)I.n_slots, 0);
        slots_ = (uint64_t)I.n_slots;

        // host state
        I.x_.assign((size_t)e, 0.0f);
        I.xn_.assign((size_t)e, 0.0f);
        I.out_.assign((size_t)e, 0.0f);
        I.tmp_.assign((size_t)((g.n_expert_used + 1) * e), 0.0f);
        I.proj_.assign((size_t)(2 * (int64_t)g.ssm_inner + 2 * (int64_t)g.ssm_group * (int64_t)g.ssm_state + (int64_t)g.ssm_dt_rank), 0.0f);
        I.xbc_.assign((size_t)((int64_t)g.ssm_inner + 2 * (int64_t)g.ssm_group * (int64_t)g.ssm_state), 0.0f);
        I.y_.assign((size_t)g.ssm_inner, 0.0f);
        I.router_.assign((size_t)g.n_expert, 0.0f);
        I.probs_.assign((size_t)g.n_expert, 0.0f);
        I.top_idx_.assign((size_t)g.n_expert, 0);
        I.conv_state_.assign((size_t)mamba_slot, {});
        I.ssm_state_.assign((size_t)mamba_slot, {});
        const int64_t conv_dim = (int64_t)g.ssm_inner + 2 * (int64_t)g.ssm_group * (int64_t)g.ssm_state;
        const int64_t head_dim = (int64_t)g.ssm_inner / (int64_t)g.ssm_dt_rank;
        for (uint64_t il = 0; il < g.n_trunk; ++il) {
            const int ms = I.layers[(size_t)il].mamba_slot;
            if (ms >= 0) {
                I.conv_state_[(size_t)ms].assign((size_t)((int64_t)g.ssm_conv - 1) * (size_t)conv_dim, 0.0f);
                I.ssm_state_[(size_t)ms].assign((size_t)(head_dim * (int64_t)g.ssm_dt_rank * (int64_t)g.ssm_state), 0.0f);
            }
        }
        logits_.assign((size_t)g.n_vocab, 0.0f);

        // warm the kernels' lazy bits once
        cu(cudaStreamSynchronize(I.st), "sync after init");
        (void)e;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        if (impl_) { delete impl_; impl_ = nullptr; }
        return false;
    }
}

void GpuForward::reset() {
    pos_ = 0;
    if (!impl_) return;
    Impl& I = *impl_;
    for (auto& c : I.conv_state_) std::fill(c.begin(), c.end(), 0.0f);
    for (auto& c : I.ssm_state_) std::fill(c.begin(), c.end(), 0.0f);
    I.slot_map.clear();
    I.n_loaded = 0;
    std::fill(I.slot_key.begin(), I.slot_key.end(), -1);
    std::fill(I.slot_stamp.begin(), I.slot_stamp.end(), 0);
    I.tick = 0;
    I.hits = 0;
    I.misses = 0;
    hits_ = misses_ = 0;
}

void GpuForward::step(int32_t token) {
    Impl& I = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    const Geometry& g = *I.g;
    const Weights& w = *I.w;
    const GgufFile& f = *w.file;
    I.pos = pos_;
    dequant_row_to(I.embed_cpu, token, I.x_.data());
    for (uint64_t il = 0; il < g.n_trunk; ++il) {
        const LayerWeights& lw = w.layers[(size_t)il];
        I.rmsnorm(I.x_.data(), f32_ptr(f, *lw.attn_norm), I.xn_.data(), (float)g.eps);
        if (lw.is_mamba) I.mamba(il);
        else if (lw.is_attn) I.attn(il);
        else I.moe(il);
        for (uint64_t j = 0; j < g.n_embd; ++j) I.x_[(size_t)j] += I.out_[(size_t)j];
    }
    I.rmsnorm(I.x_.data(), f32_ptr(f, *w.output_norm), I.xn_.data(), (float)g.eps);
    I.quant_from_host(I.xn_.data(), (int)g.n_embd);
    strata::kernels::native_mmvq(I.head.type, I.head.w, I.d_xq, I.d_y, (int)I.head.n_in, (int)I.head.n_out, 1, I.st);
    I.d2h(logits_.data(), I.d_y, (int)g.n_vocab);
    I.sync();
    ++pos_;
    hits_ = I.hits;
    misses_ = I.misses;
    last_step_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

const std::vector<float>& GpuForward::hidden() const {
    static const std::vector<float> empty;
    return impl_ ? impl_->x_ : empty;
}

std::string GpuForward::vram_report() const {    if (!impl_) return "";
    const Impl& I = *impl_;
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "gpu: dense %.1f MiB, kv %.1f MiB (max_ctx %lld), slots %lld x %.2f MiB = %.1f MiB; free at init %.0f MiB of %.0f MiB; hits %llu misses %llu",
                  I.dense_bytes / 1048576.0, I.kv_bytes / 1048576.0, (long long)I.max_ctx, (long long)I.n_slots,
                  I.slot_bytes / 1048576.0, I.slots_bytes / 1048576.0, I.slices_free_b / 1048576.0,
                  I.slices_total_b / 1048576.0, (unsigned long long)I.hits, (unsigned long long)I.misses);
    return buf;
}

}  // namespace strata::nemotron
