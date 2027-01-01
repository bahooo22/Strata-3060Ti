// ncx: ncx_main_engine_decl_superchunk.cuh - part 01 of the ncx_main split. Superchunk

#pragma once

    void* d_pp_kv_k = nullptr;
    void* d_pp_kv_v = nullptr;
    bf16* d_pp_kv_ik = nullptr;
    int pp_kv_mirror_cells = 0;
    int pp_kv_ik_cells = 0;
    void* dsa_mir_kc = nullptr;
    void* dsa_mir_vc = nullptr;
    bf16* dsa_mir_ikc = nullptr;
    // Transient on-demand 1-layer VRAM mirror for FULL-mode or non-super-batch prefill under --kv-resident
    // (freed immediately on T <= 8 decode, reset(), or destructor; avoids zero-copy PCIe / cp.async.cg on sysmem).
    void* d_tmp_kv_k = nullptr;
    void* d_tmp_kv_v = nullptr;
    bf16* d_tmp_kv_ik = nullptr;
    int tmp_kv_cells = 0;
    int tmp_kv_ik_cells = 0;
    void release_tmp_kv_mirror() {
        if (d_tmp_kv_k) { (void)cudaFree(d_tmp_kv_k); d_tmp_kv_k = nullptr; }
        if (d_tmp_kv_v) { (void)cudaFree(d_tmp_kv_v); d_tmp_kv_v = nullptr; }
        if (d_tmp_kv_ik) { (void)cudaFree(d_tmp_kv_ik); d_tmp_kv_ik = nullptr; }
        tmp_kv_cells = 0;
        tmp_kv_ik_cells = 0;
    }
    void ensure_tmp_kv_mirror(int need_cells, size_t kv_rb, bool want_kv, bool want_ik) {
        if (need_cells <= 0) return;
        const int target = std::min(max_ctx, std::max(need_cells, (need_cells + 32767) & ~32767));
        const bool need_grow_kv = want_kv && (!d_tmp_kv_k || !d_tmp_kv_v || need_cells > tmp_kv_cells);
        const bool need_grow_ik = want_ik && (!d_tmp_kv_ik || need_cells > tmp_kv_ik_cells);
        if (!need_grow_kv && !need_grow_ik) return;
        CK(cudaStreamSynchronize(st));
        if (need_grow_kv) {
            if (d_tmp_kv_k) { (void)cudaFree(d_tmp_kv_k); d_tmp_kv_k = nullptr; }
            if (d_tmp_kv_v) { (void)cudaFree(d_tmp_kv_v); d_tmp_kv_v = nullptr; }
            tmp_kv_cells = 0;
        }
        if (need_grow_ik) {
            if (d_tmp_kv_ik) { (void)cudaFree(d_tmp_kv_ik); d_tmp_kv_ik = nullptr; }
            tmp_kv_ik_cells = 0;
        }
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        const size_t guard = 256ull << 20;
        const size_t ik_b = (size_t)target * (size_t)IDX_HD * 2u;
        const size_t kv_b = (size_t)target * kv_rb;
        if (need_grow_ik && fb > guard + ik_b) {
            if (cudaMalloc(&d_tmp_kv_ik, ik_b) == cudaSuccess) {
                tmp_kv_ik_cells = target;
                fb = (fb > ik_b) ? (fb - ik_b) : 0;
            } else {
                (void)cudaGetLastError();
                d_tmp_kv_ik = nullptr;
            }
        }
        if (need_grow_kv && fb > guard + 2u * kv_b) {
            if (cudaMalloc(&d_tmp_kv_k, kv_b) == cudaSuccess && cudaMalloc(&d_tmp_kv_v, kv_b) == cudaSuccess) {
                tmp_kv_cells = target;
            } else {
                (void)cudaGetLastError();
                if (d_tmp_kv_k) { (void)cudaFree(d_tmp_kv_k); d_tmp_kv_k = nullptr; }
                if (d_tmp_kv_v) { (void)cudaFree(d_tmp_kv_v); d_tmp_kv_v = nullptr; }
            }
        }
    }
    std::vector<PPStgGroup> pp_stg_groups;
    std::vector<int> pp_layer_g0, pp_layer_gn;
    struct SuperChunk {
        int off = 0;
        int len = 0;
        bool save_ckpt = false;
    };
    cudaEvent_t ev_super_ly[2] = {};
    float* d_lm_streams = nullptr;
    bf16* d_lm_latent = nullptr;
    double* d_lm_zacc = nullptr;
    int32_t* d_lm_ids = nullptr;
    float* d_lm_wts = nullptr;
    // P22: O(1) bucketed LRU victim lists per (size_class, moe_layer) so pick_victim checks <=28 bucket heads instead of 11K slots.
    struct VictimLru {
        static constexpr int MAX_LAYERS = 64;
        static constexpr int FREE_BUCKET = MAX_LAYERS;  // bucket index for empty slots (slot_g < 0)
        static constexpr int STRIDE = MAX_LAYERS + 1;
        bool ready = false;
        int nhot_cap = 0;
        std::vector<uint32_t> caps;      // sorted distinct hot slot_cap values
        std::vector<int> slot_ci;        // [nhot] size class index
        std::vector<int> slot_bkt;       // [nhot] current bucket id (-1 = unlinked)
        std::vector<int> prev, next;     // [nhot] intrusive doubly-linked list links
        std::vector<int> head, tail;     // [caps.size() * STRIDE]
        void clear() { ready = false; nhot_cap = 0; caps.clear(); slot_ci.clear(); slot_bkt.clear(); prev.clear(); next.clear(); head.clear(); tail.clear(); }
        void unlink(int s) {
            const int b = slot_bkt[(size_t)s];
            if (b < 0) return;
            const int p = prev[(size_t)s], n = next[(size_t)s];
            if (p >= 0) next[(size_t)p] = n; else head[(size_t)b] = n;
            if (n >= 0) prev[(size_t)n] = p; else tail[(size_t)b] = p;
            prev[(size_t)s] = next[(size_t)s] = -1;
            slot_bkt[(size_t)s] = -1;
        }
        void push_back(int s, int b) {
            const int t = tail[(size_t)b];
            prev[(size_t)s] = t;
            next[(size_t)s] = -1;
            if (t >= 0) next[(size_t)t] = s; else head[(size_t)b] = s;
            tail[(size_t)b] = s;
            slot_bkt[(size_t)s] = b;
        }
        int bucket_for(int s, int g) const {
            const int ci = slot_ci[(size_t)s];
            const int lb = (g < 0) ? FREE_BUCKET : std::min(g / NEXP, MAX_LAYERS - 1);
            return ci * STRIDE + lb;
        }
        void touch(int s, int g) {
            if (!ready || s < 0 || s >= nhot_cap) return;
            const int b = bucket_for(s, g);
            if (slot_bkt[(size_t)s] == b && tail[(size_t)b] == s) return;
            unlink(s);
            push_back(s, b);
        }
        void rebuild(int nhot_active, const std::vector<uint32_t>& slot_cap, const std::vector<int>& slot_g, const std::vector<uint64_t>& last) {
            clear();
            if (nhot_active <= 0) return;
            nhot_cap = nhot_active;
            caps.clear();
            for (int s = 0; s < nhot_active; ++s) {
                const uint32_t c = slot_cap[(size_t)s];
                if (std::find(caps.begin(), caps.end(), c) == caps.end()) caps.push_back(c);
            }
            std::sort(caps.begin(), caps.end());
            slot_ci.resize((size_t)nhot_active, 0);
            for (int s = 0; s < nhot_active; ++s) {
                const uint32_t c = slot_cap[(size_t)s];
                slot_ci[(size_t)s] = (int)(std::lower_bound(caps.begin(), caps.end(), c) - caps.begin());
            }
            slot_bkt.assign((size_t)nhot_active, -1);
            prev.assign((size_t)nhot_active, -1);
            next.assign((size_t)nhot_active, -1);
            head.assign(caps.size() * STRIDE, -1);
            tail.assign(caps.size() * STRIDE, -1);
            std::vector<int> ord((size_t)nhot_active);
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                if (last[(size_t)a] != last[(size_t)b]) return last[(size_t)a] < last[(size_t)b];
                return a < b;
            });
            for (int s : ord) push_back(s, bucket_for(s, slot_g[(size_t)s]));
            ready = true;
        }
    } vlru;
    bool is_iq2_xxs_build() const {
        if (!pack.is_gguf || pack.experts.empty()) return false;
        size_t low_b = 0;
        for (const auto& x : pack.experts) if (x.c1 >= ncx::C_IQ1_S && x.c1 <= ncx::C_IQ2_XXS) ++low_b;
        return low_b * 2 >= pack.experts.size();
    }
    template <class F> void row_ptrs(F f) {
        f(d_emb_raw); f(d_streams); f(d_ids); f(d_emb); f(d_normed); f(d_shortcut); f(d_mixer); f(d_ffn_in); f(d_ffn_out); f(d_shared_out); f(d_routed_out); f(d_shared_inter); f(d_dense_inter);
        f(d_gdp_fused); f(d_gdp_q); f(d_gdp_k); f(d_gdp_v); f(d_gdp_qc); f(d_gdp_kc); f(d_gdp_vc); f(d_gdp_gate); f(d_gdp_decay); f(d_gdp_beta); f(d_gdp_o); f(d_gdp_onorm);
        f(d_dsa_q); f(d_dsa_k); f(d_dsa_v); f(d_dsa_o); f(d_idx_qin); f(d_idx_q); f(d_idx_k); f(d_idx_kn); f(d_idx_w); f(d_idx_topk); f(d_split_o); f(d_split_ml);
        f(d_router); f(d_topk_ids); f(d_topk_wts); f(d_latent); f(d_zroute); f(d_znorm);
        f(xs.zp); f(xs.zh); f(xs.h); f(xs.a); f(xs.y); f(xs.aq); f(xs.as); f(d_final_h); f(d_pairs);
    }
    // sp-pp-pool: the borrowed prefill chunk + deferred prefill experts are measured on Ampere / Ada / Blackwell / Volta / RDNA3 pool cards; Turing / Pascal keep the old prefill unless NCX_PP_CHUNK / NCX_PP_DEFER ask
    bool pp_cls_ok(const char* env) const {
        if (std::getenv(env)) return true;
        return arch.cls == ncx::ArchClass::AMPERE || arch.cls == ncx::ArchClass::ADA || arch.cls == ncx::ArchClass::BW_SMALL || arch.cls == ncx::ArchClass::BW_BIG || arch.cls == ncx::ArchClass::TURING
               || arch.cls == ncx::ArchClass::VOLTA || arch.cls == ncx::ArchClass::RDNA4 || arch.cls == ncx::ArchClass::RDNA3 || arch.cls == ncx::ArchClass::RDNA2;
    }
    int idx_tile() const {
        // NCX_IDX_TILE=N: override the score-row tile (defaults: 8 @ >=512k ctx, 16 @ >=256k, else IDX_TILE).
        static const int ov = []() {
            const char* e = std::getenv("NCX_IDX_TILE");
            return e ? std::atoi(e) : 0;
        }();
        if (ov > 0) return ov;
        if (max_ctx >= 524288) return 8;
        if (max_ctx >= 262144) return 16;
        return IDX_TILE;
    }
    void alloc_row_scratch(size_t T);
    int pp_begin(int n_tokens, int tmax, bool allow_super = false);  // returns the chunk size the caller should use for a prefill of n_tokens rows (Tmax when the borrow is not possible / not useful)
    void pp_end();
    void fetch_experts_batch(const int* gs, const int* slots, int count, cudaStream_t cs);
    void fetch_prefill_readahead_gs(const int* gs, const int* slots, int count, cudaStream_t cs);
    bool prefill_super_chunks(const int* ids, const std::vector<SuperChunk>& chunks, bool want_last_logits,
                              std::vector<std::vector<uint8_t>>* ckpt_blobs = nullptr,
                              const std::function<bool(int, int)>& layer_cb = nullptr);
    void prefill_super(const int* ids, int M_tot, bool want_last_logits);
    void prefill_prompt(const int* ids, int n_tokens, int tmax, bool want_last_logits);
    int* h_cpidx_pin = nullptr;     // pinned CPU-expert pair indices (a pageable cudaMemcpyAsync is synchronous on HIP)
    int32_t* h_ids = nullptr;       // pinned [Tmax*10]
    size_t planned_bytes = 0, used_scratch = 0;
    double plan_total_gib = 0;
    double mtp_gib_plan = 0;     // DMTP-5 block weights + its caches (sp-draft): counted in the plan so the pool leaves room for --dmtp5
    double vision_gib_plan = 0;  // Vision pack VRAM counted in the plan (0 for Universal Dynamic Elastic GPU vision)
    bool vision_loaded_gpu = false;  // true when GPU vision is warm-kept in surplus VRAM
    bool vision_ondemand_gpu = false;  // true when Dynamic Elastic GPU vision loads on demand and immediately unloads after encoding
    bool vision_loaded_cpu = false;  // true when CPU vision encoder is loaded; preserves extra host RAM headroom (#10739)
    bool pp_aliasing = false;        // true during pp_begin() arena sizing/carving (T > 8, shortcut_overlap & pp.early are always false)
    bool keep_homeless = false;      // avoid evicting VRAM-only (HOME_PACK) experts while RAM-backed victims exist (#10665)
    bool want_golden = false;
    bool want_hist = false;
    std::vector<ncx::ExpDesc> h_tab_meta;  // per global expert: codecs, flags, w2 offset (base filled per use)
    uint8_t* d_stage = nullptr;
    size_t stage_cap = 0;
    size_t bytes_trunk = 0, bytes_experts = 0, bytes_state = 0;
    int pos = 0;
    std::string taps_dir;

    // scratch
    float* d_streams = nullptr;
    int* d_ids = nullptr;
    bf16 *d_emb = nullptr, *d_normed = nullptr, *d_shortcut = nullptr, *d_mixer = nullptr, *d_ffn_in = nullptr, *d_ffn_out = nullptr,
         *d_shared_out = nullptr, *d_routed_out = nullptr, *d_shared_inter = nullptr, *d_dense_inter = nullptr;
    bf16 *d_gdp_fused = nullptr, *d_gdp_q = nullptr, *d_gdp_k = nullptr, *d_gdp_v = nullptr, *d_gdp_qc = nullptr, *d_gdp_kc = nullptr,
         *d_gdp_vc = nullptr, *d_gdp_gate = nullptr, *d_gdp_decay = nullptr, *d_gdp_beta = nullptr, *d_gdp_o = nullptr, *d_gdp_onorm = nullptr;
    void* d_gdp_wy = nullptr;
    // sp-pp-trunk: tokens per WY-prefill call. The call costs ~0.15 ms of mostly launch / latency per 32-token chunk batch, so a 64-token workspace made a
    // 2048-token chunk 32 calls per GDP layer (20% of the 4090 prefill); a bigger workspace (9.3 MB per 32 tokens) cuts the calls. NCX_WY_SUB=<tokens> overrides.
    int wy_sub() const {
        const int default_cap = (arch_ready && arch.vram_bytes <= (size_t)(8.5 * 1073741824.0)) ? 256 : 512;
        const int cap = std::getenv("NCX_WY_SUB") ? std::atoi(std::getenv("NCX_WY_SUB")) : default_cap;
        const int t = ((std::max(Tmax, 1) + 31) / 32) * 32;
        return std::max(64, std::min(t, ((cap + 31) / 32) * 32));
    }
    size_t gdp_wy_bytes = 0;
    bf16 *d_dsa_q = nullptr, *d_dsa_k = nullptr, *d_dsa_v = nullptr, *d_dsa_o = nullptr, *d_idx_qin = nullptr, *d_idx_q = nullptr,
         *d_idx_k = nullptr, *d_idx_kn = nullptr, *d_idx_w = nullptr;
    float *d_idx_scores = nullptr, *d_split_o = nullptr, *d_split_ml = nullptr;
    size_t idx_scores_elems = 0;
    float* pp_saved_idx_scores = nullptr;
    size_t pp_saved_idx_scores_elems = 0;
    uint64_t dsa_flt_hits = 0;
    size_t split_slots_cap = 0, pp_saved_split_slots_cap = 0;
    uint32_t* d_idx_topk_scratch = nullptr;
    int32_t* d_idx_topk = nullptr;
    float* d_router = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_wts = nullptr;
    bf16 *d_latent = nullptr, *d_zroute = nullptr, *d_znorm = nullptr;
    ncx::ExpertScratch xs;
    bf16* d_final_h = nullptr;
    float* d_logits = nullptr;
    int logit_rows = 0;

    // ---- optional per-phase GPU timing (NCX_PROF=1): intervals between event marks attributed to the tag of the later mark
    bool use_graph = std::getenv("NCX_NO_GRAPH") == nullptr;
    bool use_fused = std::getenv("NCX_NO_FUSED") == nullptr;
    bool use_pp = false;  // sp-pp-trunk: INT8 tensor-core prefill GEMM for the S8_K trunk (M >= 9 rows); NCX_PP_TRUNK=0 = the dequant + cuBLAS path
    bool iq_pp_int8 = false;  // P18: direct INT8 prompt GEMM for GGUF IQ* shared trunk projections (NCX_IQ_PP_INT8=0|1)
    bool use_pp_dp4a = false, pp_dp4a_x16 = true;
    bool dp4a_ready(int M, int K) const {
        return use_pp_dp4a && M >= 32 && K % 128 == 0 && d_wscratch != nullptr &&
               ncx::pp_dp4a_bytes(M, K, pp_dp4a_x16) <= wscratch_elems * sizeof(bf16);
    }
#if defined(STRATA_USE_HIP)
    bool pp_tile = false;
#else
    bool pp_tile = [] { const char* v = std::getenv("NCX_PP_TILE"); return v ? (std::atoi(v) != 0) : true; }();  // default ON on CUDA: tile oversized M through PP workspace
#endif
    uint8_t* d_row_buf = nullptr;  // single aliased device arena for decode/prefill row scratch
    // CPU compute of pool misses (decode): threads (-1 auto, 0 off), promotion threshold, host buffers
    // decode copy overlap (Ampere class and any pool run): the routed branch is split around the mixer + shared expert so the PCIe copies of the missed experts run on a second stream while the mixer computes
    bool pool_overlap = std::getenv("NCX_POOL_OVERLAP") == nullptr || std::atoi(std::getenv("NCX_POOL_OVERLAP")) != 0;
    bool pool_heat = std::getenv("NCX_POOL_HEAT") != nullptr && std::atoi(std::getenv("NCX_POOL_HEAT")) != 0;  // opt-in heat-density bypass for GPU-copied misses (LRU + async_promo measured faster on 3070 & 5080)
    bool async_promo = std::getenv("NCX_ASYNC_PROMO") == nullptr || std::atoi(std::getenv("NCX_ASYNC_PROMO")) != 0;  // Qwen-Flash-Next style: compute misses on CPU in place, promote hot misses asynchronously on stc
    int heat_rows = 0;
    int cpu_max_pinned = 0, cpu_max_pageable = 4, promo_budget = 2;
    float admit_margin = std::getenv("NCX_ADMIT_MARGIN") ? (float)std::atof(std::getenv("NCX_ADMIT_MARGIN")) : 1.00f;
    std::vector<cudaEvent_t> ev_promo;
    std::vector<char> promo_pending;
    std::vector<uint64_t> slot_promo_gen;
    uint64_t promo_gen = 1;
    bool pool_fuse = std::getenv("NCX_POOL_FUSE") == nullptr || std::atoi(std::getenv("NCX_POOL_FUSE")) != 0;
    cudaStream_t stc = nullptr;
    cudaEvent_t ev_copy = nullptr, ev_ids = nullptr;
    cudaEvent_t ev_cp[2] = {}, ev_comp[2] = {};  // prefill pipeline: copy of group i+1 overlaps the compute of group i
    struct PoolPending { std::vector<std::vector<int>> by_e; std::vector<int> touched, grp, cpair, res_list, tmp_scratch; std::vector<ncx::NcxCpuExpertJob> cjobs; int base_g = 0; bool active = false; bool early = false; bool redo = false; } pp;
    std::unique_ptr<ncx::NcxCpuExpertPool> cpool;
    // two-GPU expert parallelism (ncx_peer): peer_dev >= 0 splits the routed experts over device 0 and peer_dev
    std::unique_ptr<ncx::PeerExperts> peer;
    int peer_dev = -1;
    // Two-GPU Tensor Parallelism (E13, --tp 2 / auto on matched 2-GPU CUDA):
    // Both GPUs run all layers concurrently with 50/50 sharded GDP (12+12h), DSA (8+8h), Dense FFN (6144+6144),
    // Shared Expert (2048+2048), Disjoint EP-2 Routed Experts, and 50/50 Sharded LM Head (131072+131072).
    int tp_size = 1;
    int tp_rank = 0;
    bool tp_staged = false;
    bool defer_setup_experts = false;
    bool keep_full_lm_head = true;
    bool tp_on() const { return tp_size == 2; }
    int gdp_heads() const { return GDP_HEADS / tp_size; }
    int gdp_dq() const { return DQ / tp_size; }
    int gdp_dk() const { return DK / tp_size; }
    int gdp_dv() const { return DV / tp_size; }
    int gdp_dg() const { return DG / tp_size; }
    int gdp_dd() const { return DD / tp_size; }
    int gdp_db() const { return DB / tp_size; }
    int gdp_fused() const { return GDP_FUSED / tp_size; }
    int att_heads() const { return ATT_HEADS / tp_size; }
    int dense_inter() const { return 12288 / tp_size; }
    int shared_inter() const { return IDIM / tp_size; }
    const uint8_t* shared_emb_host = nullptr;  // Rank 1 shares Rank 0's host embedding table
#if !defined(STRATA_USE_HIP)
    std::shared_ptr<ncx::Tp2Comm> tp_comm;
#endif
    Engine* tp_peer = nullptr;           // Rank 0 -> Rank 1 engine
    std::unique_ptr<SplitWorker> tp_w;   // Rank 0 -> dedicated worker thread pinned to dev1
    std::future<void> tp_job;
    std::vector<int> tp_ids_buf;
    std::vector<uint8_t> tp_own;         // [total_experts] -> 0 or 1 disjoint EP-2 owner
    uint8_t* d_tp_own = nullptr;
    float* d_tp_part_mix = nullptr;      // [T, H] FP32 partial mixer output before AllReduce #1
    float* d_tp_part_z = nullptr;        // [T, LAT] FP32 partial routed output before fused AllReduce #1
    float* d_tp_part_ffn = nullptr;      // [T, H] FP32 partial FFN/shared output before AllReduce #2
    cudaEvent_t ev_tp_head = nullptr;
    int32_t* h_tp_amax_id = nullptr;
    float* h_tp_amax_val = nullptr;
    float* h_tp_logits = nullptr;
    size_t h_tp_logits_cap = 0;
    void tp_drain() { if (tp_job.valid()) tp_job.get(); }
    void tp_commit(int rows, int new_pos);
    void forward_tp2_worker(const int* ids, int T, bool hist);
    bool setup_experts_tp2_full(const std::vector<uint8_t>& own);
    void setup_experts_tp2_pool(const std::vector<uint8_t>& own);
    // Layer split (--layer-split K): the front engine embeds, runs blocks [0, K) and applies the final norm and the LM head; `nxt`, on its own GPU and
    // thread, runs blocks [K, end). L keeps an empty entry for every block of the other stage, so loops over L see only this engine's blocks.
    int dev = 0;
    int stage_lb = 0, stage_le = -1;  // this engine's blocks [stage_lb, stage_end()); -1 = to the last block
    Engine* nxt = nullptr;            // front only; lives until the process ends, like the front engine
    std::unique_ptr<SplitWorker> nxt_w;
    float* h_hand[2] = {};            // pinned: the wide streams of one chunk on their way between the stages, used in turn
    int hand_b = 0;
    bool pipe_next = false;           // prefill: more of the prompt follows, so go on with it while the next stage reads this chunk
    std::future<void> nxt_job;        // the last job given to the next stage without waiting for it
    void split_drain() { if (nxt_job.valid()) nxt_job.get(); }
    // DMTP-5: the drafter reads the final hidden rows of the prompt. In a pipelined prefill they come from the next stage, one chunk later.
    uint16_t* h_fin[2] = {};          // pinned, used in turn like h_hand
    bf16* d_fin = nullptr;            // the previous chunk's rows, uploaded by split_handoff
    int fin_under_way = 0, fin_rows = 0;  // rows the next stage is computing / rows in d_fin
    size_t vram_experts() const {     // experts of this engine's blocks that sit in its VRAM
        if (!tier.full) return (size_t)std::max(0, tier.nslots - tier.nscratch);
        return (size_t)NEXP * (size_t)std::count_if(L.begin(), L.end(), [](const Layer& l) { return l.ffn == 2; });
    }
    void split_commit(int rows, int new_pos);
    size_t used_base = 0;             // device memory in use before this stage loaded: --vram-gib / --split-vram-gib cap a stage's own share
    bool split_on() const { return stage_lb > 0 || stage_le >= 0; }
    bool owns(int i) const { return i >= stage_lb && (stage_le < 0 || i < stage_le); }
    int stage_end() const { return stage_le < 0 ? (int)L.size() : stage_le; }
    bool split_handoff(int T);
    void split_run_stage(int T, float* h, bool back, uint16_t* fin);
    bool peer_staged = false, peer_pool = false;
    std::vector<uint8_t> peer_own1;
    int peer_expert_count = 0;
    double peer_share0 = -1, vram_cap1_gib = 0;
    void setup_experts_peer();
    bool ensure_kv_for(int tokens, int slot = -1);
    size_t trim_kv_for(int keep_tokens);
    void clear_slot(int slot);
    void shrink_hot_pool_for_kv(size_t want_free, const char* reason = "KV growth", int min_hot = 0);
    void restore_hot_pool_after_kv(size_t target_bytes = 0);
    void trim_slot(int i, int keep = 0, bool restore = true);
    struct VisEvict { int slot; int g; uint64_t last; };
    std::vector<VisEvict> vis_ev;
    int vis_old_nhot = 0;
    size_t budget_free_vram(size_t* raw_fb = nullptr, size_t* raw_tb = nullptr) const {
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        if (raw_fb) *raw_fb = fb;
        if (raw_tb) *raw_tb = tb;
        if (arch.integrated) return fb;
        if (vram_cap_gib > 0.0) {
            const size_t cap = std::min<size_t>(tb, (size_t)(vram_cap_gib * 1073741824.0));
            const size_t used = (tb > fb) ? (tb - fb) : 0;
            return (cap > used) ? std::min(fb, cap - used) : 0;
        }
        const size_t res = acfg.reserve_gib > 0.0 ? (size_t)(acfg.reserve_gib * 1073741824.0) : 0;
        return (fb > res) ? (fb - res) : 0;
    }
    bool vision_borrow_vram(size_t want_bytes, void** out_ptr = nullptr, size_t* out_bytes = nullptr, bool force = false);
    void vision_restore_vram();
    struct VisionElasticScope {
        Engine& e;
        NcxVision& vis;
        size_t prev_mapped = 0;
        size_t peak_vram_bytes = 0;
        bool borrowed_inplace = false;
        bool borrowed_vmm = false;
        bool entered = false;
        VisionElasticScope(Engine& eng, NcxVision& v) : e(eng), vis(v) {}
        ~VisionElasticScope() { release(); }
        void release() {
            if (!entered) return;
            entered = false;
            const size_t cur_v = vis.vram_bytes();
            if (cur_v > peak_vram_bytes) peak_vram_bytes = cur_v;
            if (borrowed_inplace || (vis.is_ondemand_gpu() && !vis.is_warm_keep())) {
                vis.unload_gpu();
            } else {
                vis.release_scratch();
            }
            if (borrowed_inplace) {
                e.vision_restore_vram();
                borrowed_inplace = false;
            }
            if (borrowed_vmm) {
                e.restore_hot_pool_after_kv(prev_mapped);
                borrowed_vmm = false;
            }
        }
    };
    bool encode_image_elastic(NcxVision& vis, const float* chw, int h, int w, std::vector<uint16_t>& out, int& gh, int& gw,
                              std::string& err, const std::function<bool()>& cancel_fn = {}, VisionElasticScope* batch_scope = nullptr);
    int cpu_threads = -1, cpu_admit = 3;
    static constexpr int CPU_SHORT_MAX_T = 128;
    static constexpr size_t CPU_SHORT_MAX_JOBS = 512;
    int cpu_short_max_t = [] { const char* v = std::getenv("NCX_CPU_SHORT_T"); return v ? std::max(0, std::min(256, std::atoi(v))) : CPU_SHORT_MAX_T; }();
    size_t cpu_jobs_cap = 8 * TOPK;
    double cpu_short_job_s = 0.0;      // measured amortized CPU wall seconds per 1-token expert in batch mode
    double cpu_short_ref_bytes = 0.0;  // mean slab bytes of the short-prefill calibration batch
    double link_gbs = 0;  // measured pinned H2D bandwidth at load (CPU-expert policy, nc-vast)
    double cpu_calib_ratio = std::getenv("NCX_CPU_CALIB_RATIO") ? std::atof(std::getenv("NCX_CPU_CALIB_RATIO")) : 1.0;
    bool cpu_calib = false;  // sp-itl: fast link, CPU experts kept only if the timed CPU path beats the copy path
    std::vector<uint16_t> h_lat;
    std::vector<float> h_zf, h_ycpu;
    bool h_lat_registered = false;
    bool h_ycpu_registered = false;
    float* d_ycpu = nullptr;
    float* h_ycpu_m = nullptr;   // sp-moe: mapped pinned CPU-expert output / pair index of decode steps (T <= 6), read by the scatter kernel in place
    float* d_ycpu_m = nullptr;
    int* h_cpidx_m = nullptr;
    int* d_cpidx_m = nullptr;
    bool cpu_mapped = std::getenv("NCX_CPU_MAPPED") == nullptr || std::atoi(std::getenv("NCX_CPU_MAPPED")) != 0;
    int* d_cpidx = nullptr;
    ncx::ArchInfo arch;
    ncx::ArchConfig acfg;
    bool arch_ready = false;
    bool img_active = false;
    std::vector<uint16_t> img_emb;  // [img_count, 3072] bf16 rows from the vision encoder
    size_t img_count = 0, img_next = 0;
    std::vector<std::pair<uint64_t, cudaGraphExec_t>> seg_graphs;
    int32_t* d_amax_id = nullptr;
    float* d_amax_val = nullptr;
    cudaEvent_t ev_emb_done = nullptr;
    bool emb_inflight = false;
    void* d_cublas_ws = nullptr;
    int argmax_row0(int row = 0) {
        nc_argmax_f32(d_logits + (size_t)row * VOCAB, VOCAB, d_amax_id, d_amax_val, st);
        int32_t r = 0;
        CK(cudaMemcpyAsync(&r, d_amax_id, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return (int)r;
    }
#if defined(_WIN32) && !defined(STRATA_USE_HIP)
    // Windows WDDM (discrete): DXGI local budget / this process's local usage, so elastic KV growth can keep away from the
    // adapter's dedicated-memory ceiling. Filling it makes WDDM page engine memory to system RAM and every kernel crawls (#11895).
    strata::platform::VramGuard wddm_probe;
    bool wddm_probe_ready = false;
    bool wddm_snapshot(strata::platform::VramSnapshot* out) {
        if (!wddm_probe_ready) return false;
        strata::platform::VramSnapshot s = wddm_probe.sample();
        if (!(s.source & strata::platform::VramSnapshot::Dxgi) || s.dxgi_usage == 0) return false;
        if (out) *out = s;
        return true;
    }
#endif
    bool prof = false;
    long w_pairs = 0, w_uniq = 0;  // sp-moe: pairs and distinct experts of decode windows (T = 2..8)
    double ht_sync = 0, ht_host = 0;
    long ht_n = 0;
    std::vector<cudaEvent_t> pev;
    std::vector<std::string> ptag;
    size_t pn = 0;
    std::vector<std::pair<std::string, double>> pacc;
    bool err_trace = std::getenv("NCX_ERR_TRACE") != nullptr;
    double hp_sync = 0, hp_logic = 0;  // host seconds in the per-layer pool sync (GPU work + D2H wait) and in the pool bookkeeping/copy issue (NCX_PROF)
    void pmark(const char* tag) {
        if (err_trace) {
            // NCX_ERR_TRACE=1: name the first phase after which the runtime reports an error (launch configuration errors are sticky)
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) std::fprintf(stderr, "[ncx] runtime error before mark '%s' (pos %d): %s\n", tag, pos, cudaGetErrorString(e));
        }
        if (!prof) return;
        if (pev.size() <= pn) { cudaEvent_t e; CK(cudaEventCreate(&e)); pev.push_back(e); ptag.emplace_back(); }
        CK(cudaEventRecord(pev[pn], st));
        ptag[pn] = tag;
        ++pn;
    }
    void pflush() {
        if (!prof || pn == 0) return;
        CK(cudaStreamSynchronize(st));
        for (size_t i = 1; i < pn; ++i) {
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, pev[i - 1], pev[i]));
            bool f = false;
            for (auto& a : pacc) if (a.first == ptag[i]) { a.second += ms; f = true; break; }
            if (!f) pacc.emplace_back(ptag[i], (double)ms);
        }
        pn = 0;
    }
    void pprint(int ntok) {
        if (!prof) return;
        double tot = 0;
        for (auto& a : pacc) tot += a.second;
        for (auto& a : pacc) std::fprintf(stderr, "[prof] %-14s %8.3f ms/token (%4.1f%%)\n", a.first.c_str(), a.second / ntok, 100.0 * a.second / tot);
        std::fprintf(stderr, "[prof] total GPU-timed %.3f ms/token\n", tot / ntok);
        if (w_pairs) std::fprintf(stderr, "[prof] windows: %ld pairs, %ld distinct experts (%.1f%% shared)\n", w_pairs, w_uniq, 100.0 * (1.0 - (double)w_uniq / (double)w_pairs));
        if (ht_n) std::fprintf(stderr, "[prof] pool layer step: D2H + sync wait for the router %.1f us, host work after the sync %.1f us (%ld steps)\n", 1e6 * ht_sync / ht_n, 1e6 * ht_host / ht_n, ht_n);
    }

    // sp-pp-pool: dmode 1 = count the bytes of the allocations (arena_used), 2 = carve them from the borrowed arena (d_arena), 0 = cudaMalloc
    int dmode = 0;
    uint8_t* d_arena = nullptr;
    size_t arena_used = 0, arena_cap = 0;
