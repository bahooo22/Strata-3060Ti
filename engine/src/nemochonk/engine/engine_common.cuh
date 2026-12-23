// engine: engine_common.cuh - part 01 of the engine split. common includes, tc/SM probe and host bf16/fp8 converters
// engine/src/nemochonk/nc_engine.cu - Native Strata 1x/2x GPU Layer-Split + Shortcut MoE Overlap Engine
// Supports Mistral 5 NemoChonk-Nano-95B AND NemoChonk-Flash-422B (BF16 + FP8-E4M3 block-32 dense,
// MXFP4 + Strata S4_K/S3_K/S2_K routed experts, GDP, DSA MQA, Wide Residual, MTP).
#include "engine.hpp"
#include "split_policy.hpp"
#include "live_cache.hpp"
#include "kernels/dense_lowbit_sm86.cuh"
#include "tp/transport.cuh"
#include "tp/rsag.cuh"
#include "kernels/butterfly_sm86.cuh"
#include <atomic>
#include <mutex>
#include <map>
#include <condition_variable>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif
#include "kernels/mqa_fast_sm86.cuh"
#include "kernels/mxfp4_decode_sm86.cuh"
#include "kernels/gdp_wy_sm86.cuh"
#include <cuda_fp8.h>
#include "gguf/gguf.hpp"
#include "disk_experts.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include "elastic.hpp"
#define NC_MMPROJ_STB_IMPL
#include "mmproj/mmproj.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <thread>
#include "kernels/prefetch_sm86.cuh"
#include <unordered_map>
#include <unordered_set>

namespace strata::nemochonk {

// Tensor-core (nvcuda::wmma) kernels exist only for NVIDIA sm_80+. HIP reports gfx906 as "sm_90" (major 9), so a plain
// sm_version >= 80 check would select kernels that are compiled out (empty bodies) on HIP: always false there.
static inline bool nc_tc_ok(int sm) {
#if defined(STRATA_USE_HIP)
    (void)sm; return false;
#else
    return sm >= 80;
#endif
}


#define NC_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("CUDA error at ") + __FILE__ + ":" +              \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)

// The max is already available from argmax. Return just the ID and probability
// in the existing 33-entry-per-row argmax workspace.
static __global__ void draft_sum(const float* logits, int n, float* val) {
    __shared__ float warp[8];
    float x = 0;
    for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256)
        x += __expf(logits[i]-val[0]);
    for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);
    if(!(threadIdx.x&31))warp[threadIdx.x/32]=x;
    __syncthreads();
    if(threadIdx.x<32){
        x=threadIdx.x<8 ? warp[threadIdx.x] : 0;
        for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);
        if(threadIdx.x==0)val[blockIdx.x+1]=x;
    }
}
static __global__ void draft_probability(const float* val, int* ids) {
    float x=val[threadIdx.x+1];
    for(int d=16;d;d>>=1)x+=__shfl_down_sync(0xffffffff,x,d);
    if(threadIdx.x==0)ids[1]=__float_as_int(1.f/x);
}

__global__ void pack_dense(const __nv_bfloat16* in, int8_t* q, __half* scales,
                           uint8_t* fp, uint8_t* ue, const float* official, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return; // n multiple of 32
    float x = __bfloat162float(in[i]);
    int b = i / 32;
    if (fp) {
        float d = official[b];
        if (!(i & 31)) ue[b] = (__float_as_uint(d) >> 23) & 255;
        fp[i] = __nv_cvt_float_to_fp8(x / d, __NV_SATFINITE, __NV_E4M3);
    } else {
        float a = fabsf(x);
        for (int s=16; s; s>>=1) a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,s));
        float d = a/127.f;
        if (!(i & 31)) scales[b] = __float2half(d);
        q[i] = d > 0 ? max(-127,min(127,__float2int_rn(x/d))) : 0;
    }
}


__global__ void prepare_tasks(const uint8_t* pool, size_t stride, size_t s1, size_t w2, size_t s2,
                              const int* ids, int K, int count, const uint8_t** a,const uint8_t** b,
                              const uint8_t** c, const uint8_t** d, int* tok) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<count){
        const uint8_t* p=pool+stride*ids[i];
        a[i]=p; b[i]=p+s1; c[i]=p+w2; d[i]=p+s2; tok[i]=i/K;
    }
}
__global__ void ordered_sum(const float* partial, float* out, const int* tok,
                            int n,int L,int K) {
    int t=blockIdx.y,h=blockIdx.x*blockDim.x+threadIdx.x;
    if(h>=L)return;
    float sum=0;
    if(K){
        for(int i=t*K;i<(t+1)*K;i++)sum+=partial[i*L+h];
    }else{
        for(int i=0;i<n;i++)if(tok[i]==t)sum+=partial[i*L+h];
    }
    out[t*L+h]=sum;
}


__global__ void write_probe(volatile unsigned* out, unsigned salt) {
    for(int i=0;i<1536;i++)out[i]=i^salt;
    __threadfence_system();
}

static bool probe_direction(int src,int dst,unsigned* a,unsigned* b) {
    unsigned h[1536];
    if(cudaSetDevice(src)!=cudaSuccess)return false;
    for(unsigned i=0;i<1536;i++)h[i]=i^0x701513u;
    if(cudaMemcpy(a,h,sizeof(h),cudaMemcpyHostToDevice)!=cudaSuccess ||
       cudaMemcpyPeer(b,dst,a,src,sizeof(h))!=cudaSuccess)return false;
    for(int pass=0;pass<2;pass++){
        if(pass){
            if(cudaSetDevice(src)!=cudaSuccess)return false;
            write_probe<<<1,1>>>(b,0x175925u);
            if(cudaDeviceSynchronize()!=cudaSuccess)return false;
        }
        if(cudaSetDevice(dst)!=cudaSuccess ||
           cudaMemcpy(h,b,sizeof(h),cudaMemcpyDeviceToHost)!=cudaSuccess)return false;
        for(unsigned i=0;i<1536;i++) if(h[i]!=(i^(pass?0x175925u:0x701513u)))return false;
    }
    return true;
}


__global__ void gather_emb(const __nv_bfloat16* table,const int* ids,__nv_bfloat16* out,int H){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<H)out[blockIdx.y*H+i]=table[size_t(ids[blockIdx.y])*H+i];
}

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float host_e4m3fn_roundtrip(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = u & 0x80000000u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) {
        return sign ? -448.0f : 448.0f;
    }
    uint32_t au = u & 0x7FFFFFFFu;
    int exp_unbiased = (int)(au >> 23) - 127;
    if (exp_unbiased < -6) {
        float r = std::nearbyintf(ax * 512.0f) * (1.0f / 512.0f);
        return sign ? -r : r;
    }
    uint32_t lsb = (au >> 20) & 1u;
    au += 0x7FFFFu + lsb;
    au &= ~0xFFFFFu;
    uint32_t out_u = sign | au;
    float r = 0.0f;
    std::memcpy(&r, &out_u, sizeof(r));
    if (r > 448.0f) r = 448.0f;
    if (r < -448.0f) r = -448.0f;
    return r;
}

struct ExpertBytes {
    size_t w1_packed = 0; // 16-byte aligned slot stride for w1
    size_t w1_scale  = 0; // MXFP4 w1 scales (0 for K-quant)
    size_t w2_packed = 0; // 16-byte aligned slot stride for w2
    size_t w2_scale  = 0; // MXFP4 w2 scales (0 for K-quant)
    size_t raw_w1    = 0; // exact unpadded file bytes for w1
    size_t raw_w2    = 0; // exact unpadded file bytes for w2
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
};

struct WideConnWeights {
    float* d_read_logit = nullptr;
    float* d_write_logit = nullptr;
    float* d_ret_logit = nullptr;
};

struct GdpWeights {
    int fused_in_mode = 0;     // 6 = [q,k,v,g,d,b], 5 = [q,k,g,d,b] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo_gate, w_decay, w_beta, wo;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float*         A_log = nullptr;
    float*         dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;
};

struct DsaWeights {
    int fused_in_mode = 0;     // 5 = [q,k,v,ik,iw], 4 = [q,k,ik,iw] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo;
    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NcLinearWeight idx_wq_b, idx_wk, idx_w_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    NcLinearWeight w1, w2;
};

struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    size_t w1_off = 0, s1_off = 0, w2_off = 0, s2_off = 0;
    size_t nbytes = 0;
};

struct MoeLayerWeights {
    float*         d_shortcut_read_logit = nullptr;
    __nv_bfloat16* shortcut_pre_norm = nullptr;
    NcLinearWeight gate;
    float*         router_biases = nullptr;
    NcLinearWeight down_proj, up_proj;
    __nv_bfloat16* latent_norm = nullptr;
    NcLinearWeight shared_w1, shared_w2;

    // Per-layer expert geometry & format (MXFP4, K-quant Q4_K/Q6_K/Q5_K/Q3_K/Q8_0, or Strata S_K!)
    ExpertBytes eb;
    bool is_kquant = false;
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    std::string gguf_up_exps;
    std::string gguf_down_exps;
    const NcGgufDir* gguf_src = nullptr;

    // Disk-backed experts (--expert-disk / STRATA_NC_DISK_EXPERTS): when set, host_w1_p()/host_w2_p() read the
    // expert from the GGUF shards through the shared LRU pool instead of the RAM host_arena (which is not allocated).
    DiskExpertPool* disk_pool = nullptr;
    int disk_tag = -1;
    DiskExpertSource disk_src;

    // Variable-size contiguous host RAM arena holding experts (MXFP4, K-quant, or S4_K/S3_K/S2_K)
    std::unique_ptr<uint8_t[]> host_arena;
    size_t host_arena_bytes = 0;
    bool registered = false;
    int* device_map = nullptr;
    int* decode_map = nullptr;
    uint8_t* borrowed = nullptr;
    std::vector<int> decode_slots, refill;
    std::string ckpt_prefix;
    std::vector<HostExpertSlice> slices; // size 512
    bool pinned_mxfp4_no_host = false;

    // GPU VRAM resident pool for MXFP4 or K-quant experts (each slot = m.eb.total() bytes)
    uint8_t* d_expert_pool = nullptr;
    int vram_slots = 0;

    // Asymmetric Peer GPU VRAM resident pool (when --peer-device >= 0; permanently pinned, no host RAM copy)
    uint8_t* d_peer_expert_pool = nullptr;
    int peer_vram_slots = 0;
    std::vector<int> peer_expert_to_slot;
    std::vector<int> peer_slot_to_expert;

    std::vector<int> expert_to_slot;
    std::vector<int> slot_to_expert;
    std::vector<uint64_t> slot_last_use;
    std::vector<uint32_t> expert_hits;
    std::vector<uint64_t> profile_hits;
    uint64_t lru_clock = 0;
    std::unique_ptr<live::Policy> adaptive;
    uint64_t heat_rows = 0;

    // Async g.copy_stream LRU promotion state (zero g.stream stall; batches up to 6 hot experts/prefill chunk!)
    static constexpr int MAX_PROMO_BATCH = 6;
    bool promo_in_flight = false;
    int  promo_count = 0;
    int  promo_cands[MAX_PROMO_BATCH] = {};
    int  promo_slots[MAX_PROMO_BATCH] = {};
    cudaEvent_t promo_ev = nullptr;

    const uint8_t* host_blob(int e) const {
        return disk_pool ? disk_pool->ensure(disk_src, disk_tag, e) : host_arena.get();
    }
    const uint8_t* host_w1_p(int e) const { return host_blob(e) + slices[(size_t)e].w1_off; }
    const uint8_t* host_w1_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_blob(e) + slices[(size_t)e].s1_off) : nullptr; }
    const uint8_t* host_w2_p(int e) const { return host_blob(e) + slices[(size_t)e].w2_off; }
    const uint8_t* host_w2_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_blob(e) + slices[(size_t)e].s2_off) : nullptr; }

    uint8_t* gpu_slot_base(int slot, const ExpertBytes& eb) const { return d_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* gpu_w1_p(int slot, const ExpertBytes& eb) const { return gpu_slot_base(slot, eb); }
    const uint8_t* gpu_w1_s(int slot, const ExpertBytes& eb) const { return gpu_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* gpu_w2_p(int slot, const ExpertBytes& eb) const { return gpu_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* gpu_w2_s(int slot, const ExpertBytes& eb) const { return gpu_w2_p(slot, eb) + eb.w2_packed; }

    uint8_t* peer_slot_base(int slot, const ExpertBytes& eb) const { return d_peer_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* peer_w1_p(int slot, const ExpertBytes& eb) const { return peer_slot_base(slot, eb); }
    const uint8_t* peer_w1_s(int slot, const ExpertBytes& eb) const { return peer_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* peer_w2_p(int slot, const ExpertBytes& eb) const { return peer_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* peer_w2_s(int slot, const ExpertBytes& eb) const { return peer_w2_p(slot, eb) + eb.w2_packed; }
};

struct BlockWeights {
    int gpu_slot = 0;
    BlockSpec spec;

    // Device-local NCV1 row: rank scales followed by rank basis vectors.
    const float* d_cvec = nullptr;
    int cvec_rank = 0;
    void project_streams(float* x, int n, int H, int R, cudaStream_t stream) const {
        if (cvec_rank)
            nc_cvec_project(x, d_cvec + cvec_rank, d_cvec, cvec_rank, n, H, R, stream);
    }

    __nv_bfloat16* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    __nv_bfloat16* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeLayerWeights moe;
};

struct GdpState {
    __nv_bfloat16* q_conv = nullptr;
    __nv_bfloat16* k_conv = nullptr;
    __nv_bfloat16* v_conv = nullptr;
    float* ssm = nullptr;
    // Optional on-device history for zero-replay MTP verify rollback [4, ...]
    __nv_bfloat16* q_conv_hist = nullptr;
    __nv_bfloat16* k_conv_hist = nullptr;
    __nv_bfloat16* v_conv_hist = nullptr;
    float* ssm_hist = nullptr;
};

struct DsaCache {
    NcKvType kv_type = NcKvType::BF16;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    __nv_bfloat16* idx_k_cache = nullptr;
    NcVmmRange k_vmm;
    NcVmmRange v_vmm;
    NcVmmRange idx_vmm;
};

struct MtpWeights {
    bool loaded = false;
    int gpu_slot = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    NcLinearWeight linear;
    __nv_bfloat16* attn_norm = nullptr;
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm = nullptr;
    MoeLayerWeights moe;
    __nv_bfloat16* final_norm = nullptr;
    DsaCache cache;
    int pos = 0;
};

struct alignas(16) GpuTaskPacket {
    static constexpr int MAX_K = 16;
    const uint8_t* w1_ptrs[MAX_K];
    const uint8_t* s1_ptrs[MAX_K];
    const uint8_t* w2_ptrs[MAX_K];
    const uint8_t* s2_ptrs[MAX_K];
    int32_t        tok_idx[MAX_K];
    float          weights[MAX_K];
};

struct alignas(16) GpuGroupPacket {
    static constexpr int MAX_TASKS = 64;
    GpuExpertGroup groups[MAX_TASKS];
    int32_t        tok_idx[MAX_TASKS];
    float          weights[MAX_TASKS];
};

struct GpuCtx {
    int8_t* act=nullptr;
    // Do not alias the two readers of the wide residual. A draft catch-up
    // may also use the attention slot before the verification head runs.
    enum class Slot {Attn, Shortcut, Ffn, Latent, Gdp, Head, Relu, Count};
    static constexpr int stride=4*4096*9/8;
    int8_t* packed=nullptr;
    bool pack_relu=false;
    int8_t* slot(Slot id,int rows) const {
        if(!packed||rows>4||(id==Slot::Relu&&!pack_relu))return nullptr;
        return packed+int(id)*stride;
    }
    NcLinearWeight prepared(NcLinearWeight w,Slot id,int rows) const {
        if(auto* src=slot(id,rows);src&&w.act){
            w.act=src;
            w.prepacked=true;
        }
        return w;
    }
    static constexpr int PROMO_RING    = 8;
    static constexpr int SINGLE_D2H_MAX_T = 6;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int GROUP_PKT_RING = 32;
    static constexpr int CPU_OUT_RING  = 4;
    static constexpr int IDX_TILE      = 32;
    int dev_id = 0;
    __nv_bfloat16* table = nullptr;
    int* token_ids = nullptr;
    int slab_size = 48;
    uint8_t* slab[2]{};
    cudaEvent_t ready[2]{}, used[2]{};
    cudaEvent_t consumed = nullptr;
    int* live_pos = nullptr;
    cudaEvent_t handoff = nullptr;
    int sm_version = 80;
    bool has_bf16_tc = true;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    sm86::ahead::Packet *route_host = nullptr, *route_device = nullptr;
    cublasHandle_t cublas = nullptr;
    void* d_cublas_ws = nullptr;
    cublasHandle_t wy_handle = nullptr;
    sm86::gdp::Block* wy_blocks = nullptr;
    size_t wy_bytes = 0, arena_bytes = 0, allocated = 0;
    size_t scratch = 0, block_bytes = 0, head_bytes = 0, draft_bytes = 0;
    cudaEvent_t hot_start = nullptr, hot_end = nullptr;
    std::map<int,cudaGraphExec_t> segments;
    sm86::mx::Work mx_work{};
    std::vector<void*> allocs;

    // Reusable scratch for FP8/K-quant prefill dequant (sm_80+) OR Turing sm_75 FP16 TC prefill fallback
    __nv_bfloat16* d_fp8_deq = nullptr;
    size_t         fp8_deq_elems = 0;
    void*          d_gdp_wy = nullptr;       // Exact FP32 WY chunked GDP prefill scratch (aliased to d_fp8_deq when large enough)
    size_t         gdp_wy_bytes = 0;
    uint8_t*       d_act_q8 = nullptr;       // decode Q8_1 activation image scratch (M<=4 DP4A)
    uint8_t*       d_moe_lat_q8 = nullptr;   // MoE latent Q8_1 activation scratch
    uint8_t*       d_moe_glat_q8 = nullptr;  // MoE grouped latent Q8_1 scratch (prefill)
    uint8_t*       d_moe_inter_q8 = nullptr; // MoE intermediate Q8_1 scratch
    size_t max_fp8_elems = 0;
    size_t max_deq_elems = 0;
    size_t max_linear_elems = 0;
    size_t max_linear_io = 0;

    // Pinned host staging ring for truly non-blocking PCIe H2D LRU promotions on copy_stream
    uint8_t*    h_promo_ring[PROMO_RING] = {};
    cudaEvent_t promo_ring_ev[PROMO_RING] = {};
    int         promo_ring_cur = 0;

    // Ping-pong PCIe staging buffers for GPU prefill of cold host-RAM experts (sm_80+, auto-gated by H2D BW)
    static constexpr int COLD_STAGE_BUFS = 2;
    int             cold_stage_slots = 0;
    int             cold_stage_cur = 0;
    int             cold_stage_min_t = 512;
    uint8_t*        h_cold_stage[COLD_STAGE_BUFS] = {};
    uint8_t*        d_cold_stage[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* h_cold_groups[COLD_STAGE_BUFS] = {};
    GpuExpertGroup* d_cold_groups[COLD_STAGE_BUFS] = {};
    int32_t*        h_cold_tok[COLD_STAGE_BUFS] = {};
    int32_t*        d_cold_tok[COLD_STAGE_BUFS] = {};
    float*          h_cold_wt[COLD_STAGE_BUFS] = {};
    float*          d_cold_wt[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_copy[COLD_STAGE_BUFS] = {};
    cudaEvent_t     ev_cold_compute[COLD_STAGE_BUFS] = {};

    float* d_streams = nullptr;
    __nv_bfloat16* d_emb_in = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_in = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_routed_out = nullptr;

    __nv_bfloat16* d_gdp_fused = nullptr;
    __nv_bfloat16* d_gdp_q = nullptr;
    __nv_bfloat16* d_gdp_k = nullptr;
    __nv_bfloat16* d_gdp_v = nullptr;
    __nv_bfloat16* d_gdp_q_c = nullptr;
    __nv_bfloat16* d_gdp_k_c = nullptr;
    __nv_bfloat16* d_gdp_v_c = nullptr;
    __nv_bfloat16* d_gdp_gate = nullptr;
    __nv_bfloat16* d_gdp_decay = nullptr;
    __nv_bfloat16* d_gdp_beta = nullptr;
    __nv_bfloat16* d_gdp_o = nullptr;
    __nv_bfloat16* d_gdp_onorm = nullptr;

    __nv_bfloat16* d_dsa_fused = nullptr;
    __nv_bfloat16* d_dsa_q = nullptr;
    __nv_bfloat16* d_dsa_k = nullptr;
    __nv_bfloat16* d_dsa_v = nullptr;
    __nv_bfloat16* d_dsa_o = nullptr;
    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_kn = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    float*         d_idx_scores = nullptr;
    uint32_t*      d_idx_topk_scratch = nullptr;
    int32_t*       d_idx_topk = nullptr;
    float*         d_attn_split_o = nullptr;
    float*         d_attn_split_ml = nullptr;

    __nv_bfloat16* d_dense_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float*         d_router_logits = nullptr;
    int32_t*       d_topk_ids = nullptr;
    float*         d_topk_wts = nullptr;
    __nv_bfloat16* d_latent_in = nullptr;
    float*         d_latent_in_f32 = nullptr;
    float*         d_partial = nullptr;
    float*         d_latent_accum = nullptr;
    float*         d_latent_cpu_in = nullptr;
    __nv_bfloat16* d_latent_normed = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;

    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t*        d_task_tok = nullptr;
    float*          d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;

    int32_t* h_topk_ids = nullptr;
    int* h_cache_map = nullptr;
    float*   h_topk_wts = nullptr;
    float*   h_latent_in = nullptr;
    float*   h_latent_cpu = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float*   h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;

    // Event-pipelined MoE dispatch (zero GPU-idle stream syncs + single D2H router & H2D task/group packet rings!)
    uint8_t*        d_router_d2h = nullptr;
    uint8_t*        h_router_d2h = nullptr;
    GpuTaskPacket*  d_task_pkt = nullptr;
    GpuTaskPacket*  h_task_pkt = nullptr;
    int             task_pkt_cur = 0;
    GpuGroupPacket* d_group_pkt = nullptr;
    GpuGroupPacket* h_group_pkt = nullptr;
    int             group_pkt_cur = 0;
    cudaEvent_t     ev_router = nullptr;

    // --cuda-graph: one executable graph per (block, T, GDP-history, q8) decode / verify segment; keys whose capture
    // failed run eagerly from then on.
    std::unordered_map<uint64_t, cudaGraphExec_t> seg_graphs;
    std::unordered_set<uint64_t> seg_graph_bad;
    // MTP verify rollback descriptors of this GPU's GDP blocks (built on the first rollback)
    NcRollbackDesc* d_rb_desc = nullptr;
    int    n_rb_desc = 0;
    size_t rb_max_bytes = 0;
    cudaEvent_t     ev_h2d_groups = nullptr;
    bool            h2d_groups_pending = false;
