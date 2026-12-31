// ncx: ncx_main_engine_decl.cuh - part 02 of the ncx_main split. struct Engine members: pp/borrow arena, staging, tier pointers
    size_t pp_borrow_start = 0;      // byte offset of borrowed tail in tier.d_pool
    size_t pp_arena_lo = 0, pp_arena_hi = 0;
    int pp_stg_used_hi = 0;          // max staging slot index written in [pp_old_nslots, tier.nslots)
    inline void pp_note_stg_slot(int slot) {
        if (pp_on && slot + 1 > pp_stg_used_hi) pp_stg_used_hi = slot + 1;
    }
    ncx::ExpDesc* d_pp_res_tab = nullptr;
    ncx::ExpDesc* d_pp_stg_tabs = nullptr;
    uint8_t* d_pp_r4_stg = nullptr;         // P19: reusable R4 staging buffer inside borrowed arena (unpack once per super-batch round)
    ncx::ExpDesc* d_pp_r4_tabs = nullptr;   // P19: prebuilt R4 ExpDesc tables for staged groups [n_stg * NEXP]
    size_t pp_r4_cap_slots = 0;
    // Single-layer VRAM mirror for --kv-resident streamed-KV prefill (borrowed inside pp_begin arena, 0 permanent VRAM).
    // Eliminates ~80 GB/layer of uncached zero-copy PCIe reads during long-context prefill when kv_stream_on is active.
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
    template <typename T>
    T* dalloc(size_t n, size_t* acct = nullptr) {
        if (dmode) {
            const size_t b = (n * sizeof(T) + 255) & ~(size_t)255;
            void* q = nullptr;
            if (dmode == 2) {
                if (arena_used + b > arena_cap) { std::fprintf(stderr, "[pp-pool] arena overflow (%zu + %zu > %zu)\n", arena_used, b, arena_cap); std::exit(2); }
                q = d_arena + arena_used;
            }
            arena_used += b;
            return (T*)q;
        }
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, n * sizeof(T));
        if (e != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc %.2f MiB failed: %s\n", n * sizeof(T) / 1048576.0, cudaGetErrorString(e));
            std::exit(2);
        }
        if (acct) *acct += n * sizeof(T);
        return (T*)p;
    }

    // KV buffers: plain device memory, or (HIP, VMM available, NCX_ELASTIC_KV=1) a reserved address range whose physical memory follows the context
#if defined(STRATA_USE_HIP)
    std::vector<ncx::ElasticBuf> ekv;
    std::vector<size_t> ekv_bpt;  // bytes per token of each elastic buffer
    bool elastic_kv = false;
    bool hip_dyn_kv = false;      // #11860: dynamic 8K->max_ctx hipMalloc KV with elastic pool-tail borrow (0 static idle reserve)
    int kv_cap_ctx = 0;
    bool hip_dyn_kv_borrowed = false;
    int kv_old_nhot = 0;
    size_t kv_pool_end = 0;
    size_t kv_pool_lo = 0;
    std::vector<VisEvict> kv_ev;
    size_t ekv_logged = 0;
#endif
    uint8_t* kv_alloc_bytes(size_t total_bytes, size_t per_token_bytes, size_t* acct) {
#if defined(STRATA_USE_HIP)
        if (elastic_kv) {
            ncx::ElasticBuf b;
            if (b.reserve(0, total_bytes)) {
                *acct += total_bytes;
                ekv_bpt.push_back(per_token_bytes);
                ekv.push_back(b);
                if (std::getenv("NCX_EKV_LOG")) std::fprintf(stderr, "[ekv] buffer %zu base %p reserved %zu\n", ekv.size() - 1, (void*)b.base(), b.reserved_bytes());
                return reinterpret_cast<uint8_t*>(b.base());
            }
            std::fprintf(stderr, "[ncx] elastic KV reserve failed, falling back to plain allocations\n");
            elastic_kv = false;
        }
#endif
        (void)per_token_bytes;
        uint8_t* pk = dalloc<uint8_t>(total_bytes, acct);
        if (const char* kf = std::getenv("NCX_KV_FILL")) CK(cudaMemset(pk, std::atoi(kf), total_bytes));
        return pk;
    }
    bf16* kv_alloc(size_t n, int per_token_elems, size_t* acct) {
        return reinterpret_cast<bf16*>(kv_alloc_bytes(n * sizeof(bf16), (size_t)per_token_elems * sizeof(bf16), acct));
    }
    void kv_ensure(int upto);
    void kv_trim();

    const ncx::Tensor* tensor(const std::string& n) {
        if (auto* t = P->find(n)) return t;
        if (auto* t = P->find("model." + n)) return t;
        return nullptr;
    }
    const ncx::Tensor* need(const std::string& n) {
        auto* t = tensor(n);
        if (!t) {
            std::fprintf(stderr, "missing tensor %s in pack\n", n.c_str());
            std::exit(3);
        }
        return t;
    }

    // CPU-expert pair indices -> device through a pinned ring slot (a pageable cudaMemcpyAsync is synchronous on HIP)
    void copy_cpidx(const std::vector<int>& v) {
        // the host waits for the router ids of every layer, so the previous layer's copy has run by now (same argument as the table ring in pool_group)
        std::memcpy(h_cpidx_pin, v.data(), v.size() * 4);
        CK(cudaMemcpyAsync(d_cpidx, h_cpidx_pin, v.size() * 4, cudaMemcpyHostToDevice, st));
    }

    size_t dense_staged = 0, dense_fallback = 0, dense_peak = 0;
    void upload_dense(void* dst, const ncx::Tensor& t) {
#if defined(__linux__) && !defined(STRATA_USE_HIP) && defined(NCX_GGUF_DENSE_STAGE) && NCX_GGUF_DENSE_STAGE
        if (P == &pack && pack.is_gguf && !pack.sec1buf && t.synth_idx < 0 && t.bytes >= (1u << 20)) {
            if (!pack.map || t.off > pack.size || t.bytes > pack.size - t.off) {
                std::fprintf(stderr, "[ncx] invalid GGUF dense tensor span\n");
                std::exit(3);
            }
            const size_t cap = std::min<size_t>(t.bytes, 8u << 20);
            std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[cap]);
            if (buf) dense_peak = std::max(dense_peak, cap);
            size_t pos = 0;
            while (pos < t.bytes) {
                const size_t n = std::min<size_t>(cap, t.bytes - pos);
                auto* out = static_cast<uint8_t*>(dst) + pos;
                if (!buf || !pack.pread_all(buf.get(), t.off + pos, n)) {
                    // Discard any partial read. The original mapping owns the entire remaining suffix.
                    CK(cudaMemcpy(out, pack.map + t.off + pos, t.bytes - pos, cudaMemcpyHostToDevice));
                    dense_fallback += t.bytes - pos;
                    return;
                }
                // Synchronous API with a pageable source. No queued copy retains the caller's buffer.
                CK(cudaMemcpy(out, buf.get(), n, cudaMemcpyHostToDevice));
                dense_staged += n;
                pos += n;
            }
            return;
        }
#endif
        CK(cudaMemcpy(dst, P->ptr(t), t.bytes, cudaMemcpyHostToDevice));
    }

    void ensure_stage(size_t n) {
        if (n <= stage_cap) return;
        if (d_stage) CK(cudaFree(d_stage));
        CK(cudaMalloc(&d_stage, n));
        stage_cap = n;
    }

    // tensor -> BF16 [N,K] on the GPU (decoding + inverse FWHT128 when the pack says so)
    bf16* up_bf16(const std::string& name, int64_t N, int64_t K) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != N * K) {
            std::fprintf(stderr, "tensor %s has %lld elems, expected %lld x %lld\n", name.c_str(), (long long)t->numel(), (long long)N, (long long)K);
            std::exit(3);
        }
        bf16* d = dalloc<bf16>((size_t)(N * K), &bytes_trunk);
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_BF16) {
            CK(cudaMemcpy(d, src, (size_t)(N * K) * 2, cudaMemcpyHostToDevice));
        } else if (t->code == ncx::C_F32) {
            std::vector<uint16_t> tmp((size_t)(N * K));
            const float* f = (const float*)src;
            for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = f2bf(f[i]);
            CK(cudaMemcpy(d, tmp.data(), tmp.size() * 2, cudaMemcpyHostToDevice));
        } else {
            ensure_stage(t->bytes);
            upload_dense(d_stage, *t);
            ncx::launch_decode_bf16(t->code, d_stage, (int)N, (int)K, t->fwht, d_e8p, d, st);
            CK(cudaStreamSynchronize(st));
        }
        return d;
    }
    float* up_f32(const std::string& name, int64_t n) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != n || t->code != ncx::C_F32) {
            std::fprintf(stderr, "tensor %s: expected F32 x %lld\n", name.c_str(), (long long)n);
            std::exit(3);
        }
        float* d = dalloc<float>((size_t)n, &bytes_trunk);
        CK(cudaMemcpy(d, P->ptr(*t), (size_t)n * 4, cudaMemcpyHostToDevice));
        return d;
    }

    // trunk linear: S8_K / S4_K / S3_K / MXFP4 / GGUF IQ* stay quantized on the GPU (no BF16 expansion), anything else -> BF16
    QLin up_q(const std::string& name, int64_t N, int64_t K) {
        const ncx::Tensor* t = need(name);
        QLin w;
        w.N = (int)N;
        w.K = (int)K;
        if (ncx::code_is_gguf_iq(t->code) && (K % 256) == 0) {
            if (t->numel() != N * K) {
                std::fprintf(stderr, "tensor %s: bad shape for GGUF IQ trunk path\n", name.c_str());
                std::exit(3);
            }
#if defined(STRATA_USE_HIP)
            // Hardware A/B (R9700 RDNA4 + Strix Halo RDNA3.5): compressed native IQ* beats R4 on bandwidth-bound decode
            // (R9700 93.9 vs 92.0 tok/s, Strix Halo 48.9/847.6 vs 48.4/842.7); keep lossless R4 opt-in via NCX_HIP_R4=1|2.
            static const int r4_env = std::getenv("NCX_HIP_R4") ? std::atoi(std::getenv("NCX_HIP_R4")) : 0;
            const int r4c = ncx::hip_r4_code_for_iq(t->code);
            const bool want_trunk_r4 = (r4c != 0) && (r4_env >= 1);
            if (want_trunk_r4) {
                const int64_t n_sb = (N * K) >> 8;
                const size_t r4_bytes = (size_t)n_sb * 144u;
                w.code = r4c;
                w.fwht = false;
                w.raw = dalloc<uint8_t>(r4_bytes, &bytes_trunk);
                ensure_stage((size_t)t->bytes);
                CK(cudaMemcpy(d_stage, P->ptr(*t), (size_t)t->bytes, cudaMemcpyHostToDevice));
                ncx::launch_repack_iq_to_r4_hip(t->code, d_stage, w.raw, n_sb, st);
                CK(cudaStreamSynchronize(st));
                if (name.find("layers.") == 0 || name == "output.weight")
                    wscratch_elems = std::max(wscratch_elems, name == "output.weight" ? (size_t)0 : (size_t)(N * K));
                return w;
            }
            w.code = t->code;
            w.fwht = false;
            w.raw = dalloc<uint8_t>((size_t)t->bytes, &bytes_trunk);
            CK(cudaMemcpy(w.raw, P->ptr(*t), (size_t)t->bytes, cudaMemcpyHostToDevice));
#else
            const char* r4e = std::getenv("NCX_R4_TRUNK");
            const double eff_vram_gib = (vram_cap_gib > 0.0)
                ? std::min((double)arch.vram_bytes / 1073741824.0, vram_cap_gib)
                : (double)arch.vram_bytes / 1073741824.0;
            const bool keep_raw_sm120 = (sm120_v3_trunk_on && ncx::sm120::v3_supports_iq_code(t->code)) ||
                                        (sm120_iq_single_on && ncx::sm120::supports_iq_code(t->code)) ||
                                        (sm120_prefill_on && ncx::sm120::supports_prefill_code(t->code));
            const bool auto_r4_off = (!arch.integrated && eff_vram_gib <= 16.5 && is_iq2_xxs_build()) || keep_raw_sm120;
            const bool r4_trunk = r4e ? (std::atoi(r4e) != 0) : !auto_r4_off;
            const uint8_t r4c = r4_trunk ? ncx::r4_code_for(t->code) : 0;
            w.fwht = false;
            if (r4c != 0) {
                const size_t nsb = (size_t)(N * K / 256);
                w.code = r4c;
                w.raw = dalloc<uint8_t>(nsb * 144u, &bytes_trunk);
                ensure_stage(t->bytes);
                upload_dense(d_stage, *t);
                ncx::launch_repack_iq_to_r4(t->code, d_stage, w.raw, nsb, st);
                CK(cudaStreamSynchronize(st));
            } else {
                w.code = t->code;
                w.raw = dalloc<uint8_t>((size_t)t->bytes + 16u, &bytes_trunk);
                CK(cudaMemset(w.raw + (size_t)t->bytes, 0, 16u));
                upload_dense(w.raw, *t);
            }
#endif
            if (name.find("layers.") == 0 || name == "output.weight")
                wscratch_elems = std::max(wscratch_elems, name == "output.weight" ? (size_t)0 : (size_t)(N * K));
            return w;
        }
        const bool ok_qsub = (t->code == ncx::C_S4_K || t->code == ncx::C_S3_K || t->code == ncx::C_MXFP4);
        if ((t->code != ncx::C_S8_K && !ok_qsub) || (K % 256) != 0) {
            w.bf = up_bf16(name, N, K);
            return w;
        }
        if (t->numel() != N * K || K % 256) {
            std::fprintf(stderr, "tensor %s: bad shape for the quantized trunk path\n", name.c_str());
            std::exit(3);
        }
        w.code = t->code;
        w.fwht = (t->code == ncx::C_MXFP4) ? false : t->fwht;
        if (t->code == ncx::C_S8_K) {
            w.q = dalloc<int8_t>((size_t)(N * K), &bytes_trunk);
            w.sc = dalloc<float>((size_t)(N * K / 64), &bytes_trunk);
            ensure_stage(t->bytes);
            CK(cudaMemcpy(d_stage, P->ptr(*t), t->bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s8(d_stage, (size_t)(N * K / 256), w.q, w.sc, st);
            CK(cudaStreamSynchronize(st));
        } else if (t->code == ncx::C_S4_K) {
            const size_t nsb = (size_t)(N * K / 256);
            w.raw = dalloc<uint8_t>((size_t)(N * K / 2), &bytes_trunk);
            w.sd = dalloc<uint16_t>(nsb, &bytes_trunk);
            w.su = dalloc<uint32_t>(nsb, &bytes_trunk);
            ensure_stage(t->bytes);
            CK(cudaMemcpy(d_stage, P->ptr(*t), t->bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s4(d_stage, nsb, w.raw, w.sd, w.su, st);
            CK(cudaStreamSynchronize(st));
        } else if (t->code == ncx::C_S3_K) {
            const size_t nsb = (size_t)(N * K / 256);
            w.raw = dalloc<uint8_t>((size_t)(N * K / 4), &bytes_trunk);
            w.hi = dalloc<uint8_t>((size_t)(N * K / 8), &bytes_trunk);
            w.sd = dalloc<uint16_t>(nsb, &bytes_trunk);
            w.su = dalloc<uint32_t>(nsb, &bytes_trunk);
            ensure_stage(t->bytes);
            CK(cudaMemcpy(d_stage, P->ptr(*t), t->bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s3(d_stage, nsb, w.raw, w.hi, w.sd, w.su, st);
            CK(cudaStreamSynchronize(st));
        } else if (t->code == ncx::C_MXFP4) {
            const size_t wb = (size_t)(N * K / 2), sb = (size_t)(N * K / 32);
            w.raw = dalloc<uint8_t>(wb, &bytes_trunk);
            w.hi = dalloc<uint8_t>(sb, &bytes_trunk);
            const uint8_t* src = P->ptr(*t);
            CK(cudaMemcpy(w.raw, src, wb, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(w.hi, src + wb, sb, cudaMemcpyHostToDevice));
        }
        if (name.find("layers.") == 0 || name == "output.weight") wscratch_elems = std::max(wscratch_elems, name == "output.weight" ? (size_t)0 : (size_t)(N * K));
        return w;
    }

    // TP=2 cleanroom tensor slicing helpers (row-slice, multi-range row-slice, and 256-aligned column-slice across ALL codecs)
    QLin up_q_from_host(const std::string& name, int code, bool fwht,
                        const uint8_t* raw_src, size_t raw_bytes,
                        const uint8_t* mx_hi_src, size_t mx_hi_bytes,
                        int64_t N, int64_t K) {
        QLin w;
        w.N = (int)N;
        w.K = (int)K;
        if (ncx::code_is_gguf_iq(code) && (K % 256) == 0) {
#if defined(STRATA_USE_HIP)
            w.code = code;
            w.fwht = false;
            w.raw = dalloc<uint8_t>(raw_bytes, &bytes_trunk);
            CK(cudaMemcpy(w.raw, raw_src, raw_bytes, cudaMemcpyHostToDevice));
#else
            const char* r4e = std::getenv("NCX_R4_TRUNK");
            const double eff_vram_gib = (vram_cap_gib > 0.0)
                ? std::min((double)arch.vram_bytes / 1073741824.0, vram_cap_gib)
                : (double)arch.vram_bytes / 1073741824.0;
            const bool keep_raw_sm120 = (sm120_v3_trunk_on && ncx::sm120::v3_supports_iq_code(code)) ||
                                        (sm120_iq_single_on && ncx::sm120::supports_iq_code(code)) ||
                                        (sm120_prefill_on && ncx::sm120::supports_prefill_code(code));
            const bool auto_r4_off = (!arch.integrated && eff_vram_gib <= 16.5 && is_iq2_xxs_build()) || keep_raw_sm120;
            const bool r4_trunk = r4e ? (std::atoi(r4e) != 0) : !auto_r4_off;
            const uint8_t r4c = r4_trunk ? ncx::r4_code_for(code) : 0;
            w.fwht = false;
            if (r4c != 0) {
                const size_t nsb = (size_t)(N * K / 256);
                w.code = r4c;
                w.raw = dalloc<uint8_t>(nsb * 144u, &bytes_trunk);
                ensure_stage(raw_bytes);
                CK(cudaMemcpy(d_stage, raw_src, raw_bytes, cudaMemcpyHostToDevice));
                ncx::launch_repack_iq_to_r4(code, d_stage, w.raw, nsb, st);
                CK(cudaStreamSynchronize(st));
            } else {
                w.code = code;
                w.raw = dalloc<uint8_t>(raw_bytes + 16u, &bytes_trunk);
                CK(cudaMemset(w.raw + raw_bytes, 0, 16u));
                CK(cudaMemcpy(w.raw, raw_src, raw_bytes, cudaMemcpyHostToDevice));
            }
#endif
            if (name.find("layers.") == 0) wscratch_elems = std::max(wscratch_elems, (size_t)(N * K));
            return w;
        }
        const bool ok_qsub = (code == ncx::C_S4_K || code == ncx::C_S3_K || code == ncx::C_MXFP4);
        if ((code != ncx::C_S8_K && !ok_qsub) || (K % 256) != 0) {
            bf16* d = dalloc<bf16>((size_t)(N * K), &bytes_trunk);
            if (code == ncx::C_BF16) {
                CK(cudaMemcpy(d, raw_src, (size_t)(N * K) * 2, cudaMemcpyHostToDevice));
            } else if (code == ncx::C_F32) {
                std::vector<uint16_t> tmp((size_t)(N * K));
                const float* f = reinterpret_cast<const float*>(raw_src);
                for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = f2bf(f[i]);
                CK(cudaMemcpy(d, tmp.data(), tmp.size() * 2, cudaMemcpyHostToDevice));
            } else {
                ensure_stage(raw_bytes);
                CK(cudaMemcpy(d_stage, raw_src, raw_bytes, cudaMemcpyHostToDevice));
                ncx::launch_decode_bf16(code, d_stage, (int)N, (int)K, fwht, d_e8p, d, st);
                CK(cudaStreamSynchronize(st));
            }
            w.bf = d;
            return w;
        }
        w.code = code;
        w.fwht = (code == ncx::C_MXFP4) ? false : fwht;
        if (code == ncx::C_S8_K) {
            w.q = dalloc<int8_t>((size_t)(N * K), &bytes_trunk);
            w.sc = dalloc<float>((size_t)(N * K / 64), &bytes_trunk);
            ensure_stage(raw_bytes);
            CK(cudaMemcpy(d_stage, raw_src, raw_bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s8(d_stage, (size_t)(N * K / 256), w.q, w.sc, st);
            CK(cudaStreamSynchronize(st));
        } else if (code == ncx::C_S4_K) {
            const size_t nsb = (size_t)(N * K / 256);
            w.raw = dalloc<uint8_t>((size_t)(N * K / 2), &bytes_trunk);
            w.sd = dalloc<uint16_t>(nsb, &bytes_trunk);
            w.su = dalloc<uint32_t>(nsb, &bytes_trunk);
            ensure_stage(raw_bytes);
            CK(cudaMemcpy(d_stage, raw_src, raw_bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s4(d_stage, nsb, w.raw, w.sd, w.su, st);
            CK(cudaStreamSynchronize(st));
        } else if (code == ncx::C_S3_K) {
            const size_t nsb = (size_t)(N * K / 256);
            w.raw = dalloc<uint8_t>((size_t)(N * K / 4), &bytes_trunk);
            w.hi = dalloc<uint8_t>((size_t)(N * K / 8), &bytes_trunk);
            w.sd = dalloc<uint16_t>(nsb, &bytes_trunk);
            w.su = dalloc<uint32_t>(nsb, &bytes_trunk);
            ensure_stage(raw_bytes);
            CK(cudaMemcpy(d_stage, raw_src, raw_bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s3(d_stage, nsb, w.raw, w.hi, w.sd, w.su, st);
            CK(cudaStreamSynchronize(st));
        } else if (code == ncx::C_MXFP4) {
            w.raw = dalloc<uint8_t>(raw_bytes, &bytes_trunk);
            w.hi = dalloc<uint8_t>(mx_hi_bytes, &bytes_trunk);
            CK(cudaMemcpy(w.raw, raw_src, raw_bytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(w.hi, mx_hi_src, mx_hi_bytes, cudaMemcpyHostToDevice));
        }
        if (name.find("layers.") == 0) wscratch_elems = std::max(wscratch_elems, (size_t)(N * K));
        return w;
    }

    QLin up_q_row_slice(const std::string& name, int64_t N_full, int64_t K, int64_t row0, int64_t N_sub) {
        if (row0 == 0 && N_sub == N_full) return up_q(name, N_full, K);
        const ncx::Tensor* t = need(name);
        if (t->numel() != N_full * K) {
            std::fprintf(stderr, "tensor %s: bad shape for row slice (%lld != %lld x %lld)\n",
                         name.c_str(), (long long)t->numel(), (long long)N_full, (long long)K);
            std::exit(3);
        }
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_MXFP4) {
            const size_t full_wb = (size_t)N_full * (size_t)K / 2u;
            const size_t wb = (size_t)N_sub * (size_t)K / 2u;
            const size_t sb = (size_t)N_sub * (size_t)K / 32u;
            return up_q_from_host(name, t->code, false,
                                  src + (size_t)row0 * (size_t)K / 2u, wb,
                                  src + full_wb + (size_t)row0 * (size_t)K / 32u, sb, N_sub, K);
        }
        const size_t rb = (size_t)ncx::matrix_bytes(t->code, 1, (uint64_t)K);
        return up_q_from_host(name, t->code, t->fwht,
                              src + (size_t)row0 * rb, (size_t)N_sub * rb, nullptr, 0, N_sub, K);
    }

    QLin up_q_row_slices(const std::string& name, int64_t N_full, int64_t K,
                         const std::vector<std::pair<int64_t, int64_t>>& ranges) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != N_full * K) {
            std::fprintf(stderr, "tensor %s: bad shape for multi-range row slice\n", name.c_str());
            std::exit(3);
        }
        int64_t N_tot = 0;
        for (const auto& rg : ranges) N_tot += rg.second;
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_MXFP4) {
            const size_t full_wb = (size_t)N_full * (size_t)K / 2u;
            std::vector<uint8_t> raw_buf((size_t)N_tot * (size_t)K / 2u);
            std::vector<uint8_t> hi_buf((size_t)N_tot * (size_t)K / 32u);
            size_t ro = 0, ho = 0;
            for (const auto& rg : ranges) {
                const size_t wb = (size_t)rg.second * (size_t)K / 2u;
                const size_t sb = (size_t)rg.second * (size_t)K / 32u;
                std::memcpy(raw_buf.data() + ro, src + (size_t)rg.first * (size_t)K / 2u, wb);
                std::memcpy(hi_buf.data() + ho, src + full_wb + (size_t)rg.first * (size_t)K / 32u, sb);
                ro += wb;
                ho += sb;
            }
            return up_q_from_host(name, t->code, false, raw_buf.data(), raw_buf.size(), hi_buf.data(), hi_buf.size(), N_tot, K);
        }
        const size_t rb = (size_t)ncx::matrix_bytes(t->code, 1, (uint64_t)K);
        std::vector<uint8_t> buf((size_t)N_tot * rb);
        size_t off = 0;
        for (const auto& rg : ranges) {
            const size_t nb = (size_t)rg.second * rb;
            std::memcpy(buf.data() + off, src + (size_t)rg.first * rb, nb);
            off += nb;
        }
        return up_q_from_host(name, t->code, t->fwht, buf.data(), buf.size(), nullptr, 0, N_tot, K);
    }

    QLin up_q_col_slice(const std::string& name, int64_t N, int64_t K_full, int64_t col0, int64_t K_sub) {
        if (col0 == 0 && K_sub == K_full) return up_q(name, N, K_full);
        const ncx::Tensor* t = need(name);
        if (t->numel() != N * K_full || (col0 % 256) != 0 || (K_sub % 256) != 0) {
            std::fprintf(stderr, "tensor %s: bad shape for col slice (col0=%lld K_sub=%lld K_full=%lld)\n",
                         name.c_str(), (long long)col0, (long long)K_sub, (long long)K_full);
            std::exit(3);
        }
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_MXFP4) {
            const size_t full_wb = (size_t)N * (size_t)K_full / 2u;
            const size_t rwf = (size_t)K_full / 2u, rws = (size_t)K_sub / 2u, cwo = (size_t)col0 / 2u;
            const size_t rhf = (size_t)K_full / 32u, rhs = (size_t)K_sub / 32u, cho = (size_t)col0 / 32u;
            std::vector<uint8_t> raw_buf((size_t)N * rws);
            std::vector<uint8_t> hi_buf((size_t)N * rhs);
            for (int64_t r = 0; r < N; ++r) {
                std::memcpy(raw_buf.data() + (size_t)r * rws, src + (size_t)r * rwf + cwo, rws);
                std::memcpy(hi_buf.data() + (size_t)r * rhs, src + full_wb + (size_t)r * rhf + cho, rhs);
            }
            return up_q_from_host(name, t->code, false, raw_buf.data(), raw_buf.size(), hi_buf.data(), hi_buf.size(), N, K_sub);
        }
        const size_t sb_bytes = (size_t)ncx::matrix_bytes(t->code, 1, 256);
        const size_t sb_full = (size_t)(K_full / 256);
        const size_t sb0 = (size_t)(col0 / 256);
        const size_t sb_sub = (size_t)(K_sub / 256);
        if (sb_bytes == 0 || sb_full * sb_bytes != (size_t)ncx::matrix_bytes(t->code, 1, (uint64_t)K_full)) {
            // Non-block-256 fallback (e.g. BF16/F32): decode full to BF16 and slice columns on GPU
            const size_t esz = (t->code == ncx::C_F32) ? 4u : 2u;
            if (t->code == ncx::C_BF16 || t->code == ncx::C_F32) {
                std::vector<uint8_t> buf((size_t)N * (size_t)K_sub * esz);
                for (int64_t r = 0; r < N; ++r)
                    std::memcpy(buf.data() + (size_t)r * (size_t)K_sub * esz,
                                src + ((size_t)r * (size_t)K_full + (size_t)col0) * esz, (size_t)K_sub * esz);
                return up_q_from_host(name, t->code, false, buf.data(), buf.size(), nullptr, 0, N, K_sub);
            }
            std::fprintf(stderr, "tensor %s: unsupported codec %d for column slice\n", name.c_str(), t->code);
            std::exit(3);
        }
        const size_t row_sub_b = sb_sub * sb_bytes;
        const size_t row_full_b = sb_full * sb_bytes;
        const size_t col_off_b = sb0 * sb_bytes;
        std::vector<uint8_t> buf((size_t)N * row_sub_b);
        for (int64_t r = 0; r < N; ++r) {
            std::memcpy(buf.data() + (size_t)r * row_sub_b, src + (size_t)r * row_full_b + col_off_b, row_sub_b);
        }
        return up_q_from_host(name, t->code, t->fwht, buf.data(), buf.size(), nullptr, 0, N, K_sub);
    }

    bf16* up_bf16_slice(const std::string& name, int64_t N_full, int64_t K, int64_t row0, int64_t N_sub) {
        if (row0 == 0 && N_sub == N_full) return up_bf16(name, N_full, K);
        const ncx::Tensor* t = need(name);
        if (t->numel() != N_full * K) { std::fprintf(stderr, "tensor %s: bad shape for bf16 slice\n", name.c_str()); std::exit(3); }
        bf16* d = dalloc<bf16>((size_t)(N_sub * K), &bytes_trunk);
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_BF16) {
            CK(cudaMemcpy(d, src + (size_t)(row0 * K) * 2u, (size_t)(N_sub * K) * 2u, cudaMemcpyHostToDevice));
        } else if (t->code == ncx::C_F32) {
            std::vector<uint16_t> tmp((size_t)(N_sub * K));
            const float* f = reinterpret_cast<const float*>(src) + (size_t)(row0 * K);
            for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = f2bf(f[i]);
            CK(cudaMemcpy(d, tmp.data(), tmp.size() * 2u, cudaMemcpyHostToDevice));
        } else {
            bf16* full_d = dalloc<bf16>((size_t)(N_full * K));
            ensure_stage(t->bytes);
            upload_dense(d_stage, *t);
            ncx::launch_decode_bf16(t->code, d_stage, (int)N_full, (int)K, t->fwht, d_e8p, full_d, st);
            CK(cudaMemcpyAsync(d, full_d + (size_t)(row0 * K), (size_t)(N_sub * K) * 2u, cudaMemcpyDeviceToDevice, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaFree(full_d));
        }
        return d;
    }

    bf16* up_bf16_row_slices(const std::string& name, int64_t N_full, int64_t K,
                             const std::vector<std::pair<int64_t, int64_t>>& ranges) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != N_full * K) { std::fprintf(stderr, "tensor %s: bad shape for bf16 row slices\n", name.c_str()); std::exit(3); }
        int64_t N_tot = 0;
        for (const auto& rg : ranges) N_tot += rg.second;
        bf16* d = dalloc<bf16>((size_t)(N_tot * K), &bytes_trunk);
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_BF16) {
            std::vector<uint16_t> buf((size_t)(N_tot * K));
            size_t off = 0;
            for (const auto& rg : ranges) {
                const size_t ne = (size_t)(rg.second * K);
                std::memcpy(buf.data() + off, src + (size_t)(rg.first * K) * 2u, ne * 2u);
                off += ne;
            }
            CK(cudaMemcpy(d, buf.data(), buf.size() * 2u, cudaMemcpyHostToDevice));
        } else if (t->code == ncx::C_F32) {
            std::vector<uint16_t> buf((size_t)(N_tot * K));
            size_t off = 0;
            const float* f = reinterpret_cast<const float*>(src);
            for (const auto& rg : ranges) {
                const size_t ne = (size_t)(rg.second * K);
                for (size_t i = 0; i < ne; ++i) buf[off + i] = f2bf(f[(size_t)(rg.first * K) + i]);
                off += ne;
            }
            CK(cudaMemcpy(d, buf.data(), buf.size() * 2u, cudaMemcpyHostToDevice));
        } else {
            bf16* full_d = dalloc<bf16>((size_t)(N_full * K));
            ensure_stage(t->bytes);
            upload_dense(d_stage, *t);
            ncx::launch_decode_bf16(t->code, d_stage, (int)N_full, (int)K, t->fwht, d_e8p, full_d, st);
            size_t off = 0;
            for (const auto& rg : ranges) {
                const size_t ne = (size_t)(rg.second * K);
                CK(cudaMemcpyAsync(d + off, full_d + (size_t)(rg.first * K), ne * 2u, cudaMemcpyDeviceToDevice, st));
                off += ne;
            }
            CK(cudaStreamSynchronize(st));
            CK(cudaFree(full_d));
        }
        return d;
    }

    float* up_f32_slice(const std::string& name, int64_t n_full, int64_t off, int64_t n_sub) {
        if (off == 0 && n_sub == n_full) return up_f32(name, n_full);
        const ncx::Tensor* t = need(name);
        if (t->numel() != n_full || t->code != ncx::C_F32) { std::fprintf(stderr, "tensor %s: expected F32 x %lld\n", name.c_str(), (long long)n_full); std::exit(3); }
        float* d = dalloc<float>((size_t)n_sub, &bytes_trunk);
        CK(cudaMemcpy(d, P->ptr(*t) + (size_t)off * 4u, (size_t)n_sub * 4u, cudaMemcpyHostToDevice));
        return d;
    }

    // Prefill can reuse the Q8 dequant buffer for FP32 cuBLAS on pre-Volta CUDA (PR #10399).
    // Keep the original stream handle: overlap code swaps st with st2 or st3.
#if !defined(STRATA_USE_HIP)
    cudaStream_t bf16_f32_stream = nullptr;
#endif
    bf16* bf16_f32_scratch(const bf16* w, int M, int N, int K, bool need_c) const {
#if !defined(STRATA_USE_HIP)
        if (M > 8 && bf16_f32_stream && st == bf16_f32_stream && st != st2 && st != st3 && d_wscratch && w != d_wscratch) {
            const size_t floats = (size_t)N * K + (size_t)M * K + (need_c ? (size_t)M * N : 0);
            if (floats <= wscratch_elems / (sizeof(float) / sizeof(bf16))) return d_wscratch;
        }
#else
        (void)w; (void)M; (void)N; (void)K; (void)need_c;
#endif
        return nullptr;
    }
#if !defined(STRATA_USE_HIP)
    // With split K, changing the number of prompt rows can change how partial
    // dot products are rounded, even for token zero. Exclude all such reductions
    // for reproducibility runs. The layouts describe W^T X in column-major order.
    void prefill_projection(const bf16* x, const bf16* w, void* y, cudaDataType_t out, int M, int N, int K) {
        cublasLtMatrixLayoutOpaque_t weights, input, output;
        cublasLtMatmulDescOpaque_t op;
        cublasLtMatmulPreferenceOpaque_t pref;
        cublasLtMatmulHeuristicResult_t plan;
        const cublasOperation_t transpose = CUBLAS_OP_T;
        const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE;
        const float one = 1.f, zero = 0.f;
        int count = 0;
        auto check = [&](cublasStatus_t status) {
            if (status != CUBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "[ncx] no-split prefill failed (M=%d N=%d K=%d, cuBLASLt status %d)\n", M, N, K, (int)status);
                std::exit(2);
            }
        };
        check(cublasLtMatrixLayoutInit(&weights, CUDA_R_16BF, K, N, K));
        check(cublasLtMatrixLayoutInit(&input, CUDA_R_16BF, K, M, K));
        check(cublasLtMatrixLayoutInit(&output, out, N, M, N));
        check(cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        check(cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)));
        check(cublasLtMatmulPreferenceInit(&pref));
        check(cublasLtMatmulPreferenceSetAttribute(&pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)));
        check(cublasLtMatmulAlgoGetHeuristic(prefill_lt, &op, &weights, &input, &output, &output, &pref, 1, &plan, &count));
        if (!count) check(CUBLAS_STATUS_NOT_SUPPORTED);
        check(cublasLtMatmul(prefill_lt, &op, &one, w, &weights, x, &input, &zero, y, &output, y, &output,
                             &plan.algo, nullptr, 0, st));
    }
#endif
    // NCX_TRUNK_F32 (opt-in): on pre-Volta CUDA (sm < 70, arch bf16_f32) a dequantised trunk weight sits in
    // d_wscratch, so bf16_f32_scratch() refuses it (w == d_wscratch) and nc_bf16_linear() falls into its 4-row
    // GEMV loop, which re-reads the whole weight matrix once per 4 rows (M/4 weight passes per GEMM). A dedicated
    // FP32 scratch keeps the cuBLAS SGEMM path open for those calls. Same guard set as bf16_f32_scratch()
    // (M > 8, main stream only); on allocation failure the GEMV fallback stays. On sm_60 the FP16 trunk path
    // discussed in #12109 is the faster route; this one targets sm_61/62, where FP16 runs at a fraction of FP32.
    float* d_trunk_f32 = nullptr;
    size_t trunk_f32_floats = 0;
    bf16* trunk_f32_scratch(int N, int K, int M) {
#if !defined(STRATA_USE_HIP)
        static const bool trunk_f32_on = std::getenv("NCX_TRUNK_F32") && std::atoi(std::getenv("NCX_TRUNK_F32")) != 0;
        if (!trunk_f32_on || M <= 8 || bf16_f32_stream == nullptr || st != bf16_f32_stream) return nullptr;
        const size_t need = (size_t)N * K + (size_t)M * ((size_t)K + N);  // w_f32 + a_f32 + c_f32, as in nc_bf16_linear
        if (need > trunk_f32_floats) {
            float* p = nullptr;
            if (cudaMalloc((void**)&p, need * sizeof(float)) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
            cudaFree(d_trunk_f32);
            d_trunk_f32 = p;
            trunk_f32_floats = need;
        }
        return reinterpret_cast<bf16*>(d_trunk_f32);
#else
        (void)N; (void)K; (void)M;
        return nullptr;
#endif
    }
#if defined(STRATA_USE_HIP)
    // Race-free scratch placement inside [xs.h, xs.h + h_cap*4): carves aligned a16[Mt*K] and c16[Mt*nsl]
    // strictly disjoint from both full input [x, x + M*K*2) and full output [y, y + M*y_ld*y_elem_bytes) so
    // aliased buffers (d_dense_inter, d_shared_inter, d_gdp_fused, d_dsa_*) never race with a16/c16 (#12600).
    // Picking the largest free segment keeps a16 invariant across gdp_in_f16() projections (a16_ready=true).
    struct HipF16Plan {
        __half* a16 = nullptr;
        __half* c16 = nullptr;
        int nsl = 0;
    };
    HipF16Plan hip_f16_place(const void* x, const void* y, int M, int N, int y_ld, int K, size_t y_elem_bytes, int M_tile) const {
        HipF16Plan plan{};
        if (!xs.h || M <= 0 || N <= 0 || y_ld <= 0 || K <= 0) return plan;
        const int Mt = (M_tile > 0 && M_tile < M) ? M_tile : M;
        const size_t h_cap = (size_t)Tcap * TOPK * IDIM;
        const uintptr_t h_lo = reinterpret_cast<uintptr_t>(xs.h);
        const uintptr_t h_hi = h_lo + h_cap * sizeof(float);
        const size_t a16_bytes = (((size_t)Mt * (size_t)K * sizeof(__half)) + 255u) & ~(size_t)255u;
        auto align_up = [](uintptr_t p) -> uintptr_t { return (p + 255u) & ~(uintptr_t)255u; };
        auto align_dn = [](uintptr_t p) -> uintptr_t { return p & ~(uintptr_t)255u; };

        struct Seg { uintptr_t lo, hi; };
        Seg segs[4] = {{h_lo, h_hi}};
        int nseg = 1;
        auto subtract = [&](const void* ptr, size_t bytes) {
            if (!ptr || bytes == 0) return;
            const uintptr_t flo = reinterpret_cast<uintptr_t>(ptr);
            const uintptr_t fhi = flo + bytes;
            Seg nxt[4];
            int nn = 0;
            for (int i = 0; i < nseg; ++i) {
                if (fhi <= segs[i].lo || flo >= segs[i].hi) {
                    if (nn < 4) nxt[nn++] = segs[i];
                } else {
                    if (flo > segs[i].lo && nn < 4) nxt[nn++] = {segs[i].lo, flo};
                    if (fhi < segs[i].hi && nn < 4) nxt[nn++] = {fhi, segs[i].hi};
                }
            }
            nseg = nn;
            for (int i = 0; i < nn; ++i) segs[i] = nxt[i];
        };
        const uintptr_t mix_lo = reinterpret_cast<uintptr_t>(d_gdp_fused);
        const uintptr_t gdp_hi = d_gdp_onorm ? (reinterpret_cast<uintptr_t>(d_gdp_onorm) + (size_t)Tcap * DG * sizeof(bf16)) : mix_lo;
        const uintptr_t dsa_hi = d_split_ml ? (reinterpret_cast<uintptr_t>(d_split_ml) + split_slots_cap * ATT_HEADS * 2u * sizeof(float)) : mix_lo;
        const uintptr_t mix_hi = std::min(h_hi, std::max(gdp_hi, dsa_hi));
        const uintptr_t x_lo = reinterpret_cast<uintptr_t>(x);
        const uintptr_t y_lo = reinterpret_cast<uintptr_t>(y);
        if (d_gdp_fused && mix_lo >= h_lo && mix_lo < mix_hi &&
            ((x_lo >= mix_lo && x_lo < mix_hi) || (y_lo >= mix_lo && y_lo < mix_hi))) {
            // Mixer GEMM (GDP or DSA): preserve all live aliased mixer intermediates (d_dsa_*, d_idx_*, d_gdp_*).
            subtract(reinterpret_cast<const void*>(mix_lo), (size_t)(mix_hi - mix_lo));
        }
        subtract(y, (size_t)M * (size_t)y_ld * y_elem_bytes);
        subtract(x, (size_t)M * (size_t)K * sizeof(bf16));

        uintptr_t best_lo = 0;
        size_t best_len = 0;
        for (int i = 0; i < nseg; ++i) {
            const uintptr_t s0 = align_up(segs[i].lo), s1 = align_dn(segs[i].hi);
            if (s1 > s0 && (size_t)(s1 - s0) >= a16_bytes) {
                const size_t c_len = (size_t)(s1 - s0) - a16_bytes;
                if (c_len > best_len) { best_lo = s0; best_len = c_len; }
            }
        }
        const int nsl = (int)std::min<size_t>((size_t)N, ((best_len / sizeof(__half)) / (size_t)Mt) & ~(size_t)7u);
        if (nsl > 0) {
            plan.a16 = reinterpret_cast<__half*>(best_lo);
            plan.c16 = reinterpret_cast<__half*>(best_lo + a16_bytes);
            plan.nsl = nsl;
        }
        return plan;
    }
    // RDNA2 rocBLAS/Tensile hits a performance cliff on FP16 GEMM when K > 4096 and M > 2048
    // (e.g. dense_ffn W2: N=3072, M=4096, K=12288). Tiling M <= 2048 stays on the fast fdot2 path,
    // halves a16 + c16 scratch, and preserves exact single-pass FP32 K-accumulation (beta = 0).
    static int hip_f16_m_step(int M, int K) { return (K > 4096 && M > 2048) ? 2048 : M; }
#endif
    // ld_y / y_off write the N outputs into columns [y_off, y_off + N) of a row-major [M, ld_y] matrix; a16_ready: a16 already holds x as FP16 (RDNA2 fast path only)
    void bf16_linear(const bf16* x, const bf16* w, bf16* y, int M, int N, int K, int ld_y = 0, int y_off = 0, bool a16_ready = false) {
        // E9: keep wide verify windows (T = 9..32) 0-ULP bit-identical to T = 1 row-invariant GEMV.
        if (record_hist && M > 8) {
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int mm = std::min(8, M - r0);
                bf16_linear(x + (size_t)r0 * K, w, y + (size_t)r0 * N, mm, N, K);
            }
            return;
        }
#if defined(STRATA_USE_HIP)
        static const bool hip_f16_bf = !(std::getenv("NCX_F16_TRUNK") && std::atoi(std::getenv("NCX_F16_TRUNK")) == 0);
        if (hip_f16_bf && w != d_wscratch && arch.cls == ncx::ArchClass::RDNA2 && M > 8 && M <= Tcap && xs.h && (K & 7) == 0 && (size_t)N * (size_t)K <= wscratch_elems) {
            if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)N * (size_t)K));
            const int out_ld = ld_y > 0 ? ld_y : N;
            const int m_step = hip_f16_m_step(M, K);
            const HipF16Plan pl = hip_f16_place(x, y, M, N, out_ld, K, sizeof(bf16), m_step);
            if (pl.nsl > 0) {
                __half* w16 = reinterpret_cast<__half*>(d_wscratch);
                ncx::launch_bf16_to_h(w, w16, (size_t)N * (size_t)K, st);
                cublasSetStream(cb, st);
                const float one = 1.0f, zero = 0.0f;
                for (int m0 = 0; m0 < M; m0 += m_step) {
                    const int mm = std::min(m_step, M - m0);
                    if (!a16_ready || m_step < M) ncx::launch_bf16_to_h(x + (size_t)m0 * (size_t)K, pl.a16, (size_t)mm * (size_t)K, st);
                    for (int n0 = 0; n0 < N; n0 += pl.nsl) {
                        const int nn = std::min(pl.nsl, N - n0);
                        const cublasStatus_t s = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nn, mm, K, &one, w16 + (size_t)n0 * K, CUDA_R_16F, K, pl.a16, CUDA_R_16F, K, &zero,
                                                              pl.c16, CUDA_R_16F, nn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] fp16 bf16_linear GEMM failed (%d)\n", (int)s); std::exit(2); }
                        ncx::launch_slice_out_h_bf16(pl.c16, mm, nn, out_ld, y_off + n0, y + (size_t)m0 * (size_t)out_ld, st);
                    }
                }
                return;
            }
        }
#else
        (void)ld_y; (void)y_off; (void)a16_ready;
        if (prefill_lt && M > 8) return prefill_projection(x, w, y, CUDA_R_16BF, M, N, K);
#endif
        bf16* sc = bf16_f32_scratch(w, M, N, K, true);
        nc_bf16_linear(cb, x, w, y, M, N, K, st, sc ? sc : trunk_f32_scratch(N, K, M));
    }
    void bf16_linear(const bf16* x, const bf16* w, float* y, int M, int N, int K) {
        if (record_hist && M > 8) {
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int mm = std::min(8, M - r0);
                bf16_linear(x + (size_t)r0 * K, w, y + (size_t)r0 * N, mm, N, K);
            }
            return;
        }
#if !defined(STRATA_USE_HIP)
        if (prefill_lt && M > 8) return prefill_projection(x, w, y, CUDA_R_32F, M, N, K);
#endif
        nc_bf16_linear_f32(cb, x, w, y, M, N, K, st, bf16_f32_scratch(w, M, N, K, false));
    }

    // sp-pp-old: sm_70 / sm_75 have no BF16 / TF32 tensor cores and nc_bf16_linear without its sm_75 scratch loops 4-row GEMVs over the whole weight
    // matrix. Prefill rows (M > 8) of the trunk run on FP16 tensor cores instead: weights dequantised to FP16, activations bf16 -> fp16, FP32 accumulate.
    bool f16tc = false;             // NVIDIA sm_70 / sm_75, NCX_F16_TRUNK=0 turns it off
    __half* d_a16 = nullptr;        // [Tmax, 12288] activation rows as FP16
    float* d_c32 = nullptr;         // GEMM tile of the output (FP32), sliced over N when M * N does not fit
    size_t c32_elems = 0;
    bool trunk_f16(const QLin& w, const bf16* x, int M, bf16* yb, float* yf, void* wscr, int ld_y = 0, int y_off = 0, bool a16_ready = false) {
#if defined(STRATA_USE_HIP)
        static const bool hip_f16_on = !(std::getenv("NCX_F16_TRUNK") && std::atoi(std::getenv("NCX_F16_TRUNK")) == 0);
        if (!hip_f16_on || arch.cls != ncx::ArchClass::RDNA2 || !w.is_iq() || !xs.h || !wscr || M <= 8 || M > Tcap || (w.K & 7)) return false;
        const int out_ld = ld_y > 0 ? ld_y : w.N;
        const void* y_ptr = yb ? static_cast<const void*>(yb) : static_cast<const void*>(yf);
        const size_t y_eb = yb ? sizeof(bf16) : sizeof(float);
        const int m_step = hip_f16_m_step(M, w.K);
        const HipF16Plan pl = hip_f16_place(x, y_ptr, M, w.N, out_ld, w.K, y_eb, m_step);
        if (pl.nsl <= 0) return false;
        __half* w16 = reinterpret_cast<__half*>(wscr);
        ncx::launch_decode_iq_h(w.code, w.raw, w.N, w.K, w16, st);
        cublasSetStream(cb, st);
        const float one = 1.0f, zero = 0.0f;
        for (int m0 = 0; m0 < M; m0 += m_step) {
            const int mm = std::min(m_step, M - m0);
            if (!a16_ready || m_step < M) ncx::launch_bf16_to_h(x + (size_t)m0 * (size_t)w.K, pl.a16, (size_t)mm * (size_t)w.K, st);
            for (int n0 = 0; n0 < w.N; n0 += pl.nsl) {
                const int nn = std::min(pl.nsl, w.N - n0);
                const cublasStatus_t s = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nn, mm, w.K, &one, w16 + (size_t)n0 * w.K, CUDA_R_16F, w.K, pl.a16, CUDA_R_16F, w.K, &zero,
                                                      pl.c16, CUDA_R_16F, nn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] fp16 trunk GEMM failed (%d)\n", (int)s); std::exit(2); }
                if (yb) ncx::launch_slice_out_h_bf16(pl.c16, mm, nn, out_ld, y_off + n0, yb + (size_t)m0 * (size_t)out_ld, st);
                else ncx::launch_slice_out_h_f32(pl.c16, mm, nn, out_ld, y_off + n0, yf + (size_t)m0 * (size_t)out_ld, st);
            }
        }
        return true;
#else
        (void)ld_y; (void)y_off; (void)a16_ready;
        __half* a16 = xs.a ? reinterpret_cast<__half*>(xs.a) : d_a16;
        float* c32 = xs.h ? xs.h : d_c32;
        const size_t c32_cap = (xs.h ? (size_t)Tcap * TOPK * IDIM : c32_elems);
        if (!f16tc || !a16 || !c32 || !wscr || M > Tcap || w.K > 12288 || (w.K & 7)) return false;
        __half* w16 = reinterpret_cast<__half*>(wscr);
        if (w.is_iq()) ncx::launch_decode_iq_h(w.code, w.raw, w.N, w.K, w16, st);
        else if (w.is_qsub()) ncx::launch_dequant_qsub_h(w.code, w.raw, w.hi, w.sd, w.su, w.N, w.K, w.fwht, w16, st);
        else ncx::launch_dequant_q8_h(w.q, w.sc, w.N, w.K, w.fwht, w16, st);
        ncx::launch_bf16_to_h(x, a16, (size_t)M * w.K, st);
        cublasSetStream(cb, st);
        const float one = 1.0f, zero = 0.0f;
        const int nsl = (int)std::min<size_t>((size_t)w.N, (c32_cap / (size_t)M) & ~(size_t)7);
        for (int n0 = 0; n0 < w.N; n0 += nsl) {
            const int nn = std::min(nsl, w.N - n0);
            const cublasStatus_t s = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nn, M, w.K, &one, w16 + (size_t)n0 * w.K, CUDA_R_16F, w.K, a16, CUDA_R_16F, w.K, &zero,
                                                  c32, CUDA_R_32F, nn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] fp16 trunk GEMM failed (%d)\n", (int)s); std::exit(2); }
            if (yb) ncx::launch_slice_out_bf16(c32, M, nn, w.N, n0, yb, st);
            else ncx::launch_slice_out_f32(c32, M, nn, w.N, n0, yf, st);
        }
        return true;
#endif
    }
    // RDNA2 prefill of a split GDP input projection (q, k, v, gate IQ + decay, beta BF16): x goes to FP16 once and each projection is written straight
    // into its columns of the [T, GDP_FUSED] row, so the six separate outputs and the pack launch are not needed.
    bool gdp_in_f16(const Gdp& g, bf16* dst, int T) {
#if defined(STRATA_USE_HIP)
        static const bool f16_on = !(std::getenv("NCX_F16_TRUNK") && std::atoi(std::getenv("NCX_F16_TRUNK")) == 0);
        if (!f16_on || record_hist || arch.cls != ncx::ArchClass::RDNA2 || T <= 8 || T > Tcap || !xs.h || (H & 7)) return false;
        const QLin* p = g.w_in_parts;
        for (int i = 0; i < 4; ++i) if (!p[i].is_iq()) return false;
        if (!p[4].bf || !p[5].bf || (size_t)DB * H > wscratch_elems) return false;
        size_t need = 0;
        for (int i = 0; i < 4; ++i) need = std::max(need, (size_t)p[i].N * (size_t)p[i].K);
        if (need > wscratch_elems) return false;
        if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, need));
        const int col[4] = {0, DQ, DQ + DK, DQ + DK + DV};
        if (!trunk_f16(p[0], d_normed, T, dst, nullptr, d_wscratch, GDP_FUSED, col[0], false)) return false;
        for (int i = 1; i < 4; ++i)
            if (!trunk_f16(p[i], d_normed, T, dst, nullptr, d_wscratch, GDP_FUSED, col[i], true)) return false;
        bf16_linear(d_normed, p[4].bf, dst, T, DD, H, GDP_FUSED, DQ + DK + DV + DG, true);
        bf16_linear(d_normed, p[5].bf, dst, T, DB, H, GDP_FUSED, DQ + DK + DV + DG + DD, true);
        return true;
#else
        (void)g; (void)dst; (void)T;
        return false;
#endif
    }
    // NCX_PP_TILE=1 (default ON on CUDA): reuse the PP workspace for oversized M via row tiling; same-stream launches serialize each tile.
    bool qlin_pp_tile(const QLin& w, const bf16* x, int M, bf16* y, bool act) {
        if (!pp_tile || w.bf || !use_pp || M < 9) return false;
        const int rows = ncx::pp_trunk_tile_rows(M, w.K);
        if (!rows) return false;
        for (int row0 = 0; row0 < M;) {
            const int m = std::min(rows, M - row0);
            if (w.is_qsub())
                ncx::launch_pp_gemm_qsub_bf16(w.code, w.raw, w.hi, w.sd, w.su, x + (size_t)row0 * w.K, m, w.N, w.K, w.fwht, act, CLAMP, y + (size_t)row0 * w.N, st);
            else
                ncx::launch_pp_gemm_bf16(w.q, w.sc, x + (size_t)row0 * w.K, m, w.N, w.K, w.fwht, act, CLAMP, y + (size_t)row0 * w.N, st);
            row0 += m;
        }
        return true;
    }
    // P18: direct INT8 prompt GEMM for GGUF IQ* shared trunk projections (eliminates BF16 dequant + cuBLAS/hipBLAS detour).
    // Uses existing d_wscratch (1.0625 * N * K bytes <= 2 * N * K bytes of BF16 scratch -> 0 extra VRAM).
    bool qlin_iq_int8(const QLin& w, const bf16* x, int M, bool act, bf16* y) {
        if (!iq_pp_int8 || M < 64 || (w.K % 256) != 0 || (w.N % 128) != 0) return false;
#if defined(STRATA_USE_HIP)
        if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
        int8_t* wq = reinterpret_cast<int8_t*>(d_wscratch);
        const size_t sc_off = (((size_t)w.N * (size_t)w.K) + 255u) & ~size_t{255};
        float* wsc = reinterpret_cast<float*>(wq + sc_off);
        ncx::launch_decode_iq_to_q8_64(w.code, w.raw, w.N, w.K, wq, wsc, st);
        if (act) return ncx::launch_gemm_q8_wmma_act_bf16(wq, wsc, x, M, w.N, w.K, false, CLAMP, y, st);
        return ncx::launch_gemm_q8_wmma_bf16(wq, wsc, x, M, w.N, w.K, false, y, st);
#else
        if (!use_pp) return false;
        const int step = ncx::pp_trunk_ready(M, w.K) ? M : ncx::pp_trunk_tile_rows(M, w.K);
        if (step <= 0) return false;
        if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
        int8_t* wq = reinterpret_cast<int8_t*>(d_wscratch);
        const size_t sc_off = (((size_t)w.N * (size_t)w.K) + 255u) & ~size_t{255};
        float* wsc = reinterpret_cast<float*>(wq + sc_off);
        ncx::launch_decode_iq_to_q8_64(w.code, w.raw, w.N, w.K, wq, wsc, st);
        for (int row0 = 0; row0 < M; row0 += step) {
            const int mc = std::min(step, M - row0);
            ncx::launch_pp_gemm_bf16(wq, wsc, x + (size_t)row0 * w.K, mc, w.N, w.K, false, act, CLAMP, y + (size_t)row0 * w.N, st);
        }
        return true;
#endif
    }
    // y[M,N] (bf16) = W x[M,K]
    void qlin(const QLin& w, const bf16* x, int M, bf16* y, bool x_prequant = false) {
        if (record_hist && M > 8) {
#if !defined(STRATA_USE_HIP)
            // E9: CUDA IQ trunk GEMV supports MT=16 single-pass weight reads (0-ULP bit-exact with M=1).
            if (w.is_iq() && !w.bf) {
                for (int r0 = 0; r0 < M; r0 += 16) {
                    const int mm = std::min(16, M - r0);
                    ncx::launch_gemv_iq_bf16(w.code, w.raw, x + (size_t)r0 * w.K, mm, w.N, w.K, false, CLAMP, y + (size_t)r0 * w.N, st);
                }
                return;
            }
#endif
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int mm = std::min(8, M - r0);
                qlin(w, x + (size_t)r0 * w.K, mm, y + (size_t)r0 * w.N);
            }
            return;
        }
        if (w.bf) { bf16_linear(x, w.bf, y, M, w.N, w.K); return; }
        if (w.is_iq()) {
            if (M <= 8) {
                if (sm120_v3_trunk_on &&
                    ncx::sm120::v3_launch_iq_single_bf16(w.code, w.raw, x, M, w.N, w.K, false, CLAMP, y, st)) return;
                if (sm120_iq_single_on && (M == 1 || M == 4 || M == 8) &&
                    ncx::sm120::launch_iq_single_bf16(w.code, w.raw, x, M, w.N, w.K, false, CLAMP, y, st)) return;
                ncx::launch_gemv_iq_bf16(w.code, w.raw, x, M, w.N, w.K, false, CLAMP, y, st, x_prequant);
                return;
            }
            if (sm120_prefill_on && M >= 16 &&
                ncx::sm120::launch_prefill_dense_bf16(w.code, w.raw, x, M, w.N, w.K, false, CLAMP, y, st)) return;
            if (qlin_iq_int8(w, x, M, false, y)) return;
            if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
            if (trunk_f16(w, x, M, y, nullptr, d_wscratch)) return;
            ncx::launch_decode_bf16(w.code, w.raw, w.N, w.K, false, nullptr, d_wscratch, st);
            bf16_linear(x, d_wscratch, y, M, w.N, w.K);
            return;
        }
        if (w.is_qsub()) {
            if (M <= 8) { ncx::launch_gemv_qsub_bf16(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
            if (use_pp && M >= 9 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_qsub_bf16(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
            if (qlin_pp_tile(w, x, M, y, false)) return;
#if defined(STRATA_USE_HIP)
            if (w.code == ncx::C_S4_K && ncx::launch_gemm_q4_wmma_bf16(w.raw, w.sd, w.su, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st)) return;
#endif
            if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
            if (trunk_f16(w, x, M, y, nullptr, d_wscratch)) return;
            ncx::launch_dequant_qsub(w.code, w.raw, w.hi, w.sd, w.su, w.N, w.K, w.fwht, d_wscratch, st);
            bf16_linear(x, d_wscratch, y, M, w.N, w.K);
            return;
        }
        if (w.q && dp4a_ready(M, w.K)) {
            ncx::launch_pp_dp4a_gemm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, false, CLAMP, y, pp_dp4a_x16, d_wscratch, st);
            return;
        }
        if (use_pp && M >= 9 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
        if (qlin_pp_tile(w, x, M, y, false)) return;
        if (M <= 8 && ncx::gemv_dm_supported(w.K)) { ncx::launch_gemv_dm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
        if (M == 1 && use_fused && ncx::gemv_fused_supported(w.K)) { ncx::launch_gemv_q8f_bf16(w.q, w.sc, x, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
        if (M <= 8) {
            ncx::launch_xprep(x, M, w.K, w.fwht, d_xh, st);
            ncx::launch_gemv_q8_bf16(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
        } else if (trunk_f16(w, x, M, y, nullptr, d_wscratch)) {
        } else {
#if defined(STRATA_USE_HIP)
            if (ncx::launch_gemm_q8_wmma_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, y, st)) return;  // f16 WMMA straight from the int8 weights (no bf16 copy of the matrix)
#endif
            if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
            ncx::launch_dequant_q8(w.q, w.sc, w.N, w.K, w.fwht, d_wscratch, st);
            bf16_linear(x, d_wscratch, y, M, w.N, w.K);
        }
    }
    // y = W relu2(x): the activation of the shared / dense expert middle layer fused into the GEMV when possible
    void qlin_act(const QLin& w, bf16* x, int M, bf16* y) {
        if (record_hist && M > 8) {
#if !defined(STRATA_USE_HIP)
            if (w.is_iq()) {
                for (int r0 = 0; r0 < M; r0 += 16) {
                    const int mm = std::min(16, M - r0);
                    ncx::launch_gemv_iq_bf16(w.code, w.raw, x + (size_t)r0 * w.K, mm, w.N, w.K, true, CLAMP, y + (size_t)r0 * w.N, st);
                }
                return;
            }
#endif
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int mm = std::min(8, M - r0);
                qlin_act(w, x + (size_t)r0 * w.K, mm, y + (size_t)r0 * w.N);
            }
            return;
        }
        if (w.is_iq()) {
            if (M <= 8) {
                if (sm120_v3_trunk_on &&
                    ncx::sm120::v3_launch_iq_single_bf16(w.code, w.raw, x, M, w.N, w.K, true, CLAMP, y, st)) return;
                if (sm120_iq_single_on && (M == 1 || M == 4 || M == 8) &&
                    ncx::sm120::launch_iq_single_bf16(w.code, w.raw, x, M, w.N, w.K, true, CLAMP, y, st)) return;
                ncx::launch_gemv_iq_bf16(w.code, w.raw, x, M, w.N, w.K, true, CLAMP, y, st);
                return;
            }
            if (sm120_prefill_on && M >= 16 &&
                ncx::sm120::launch_prefill_dense_bf16(w.code, w.raw, x, M, w.N, w.K, true, CLAMP, y, st)) return;
            if (qlin_iq_int8(w, x, M, true, y)) return;
            nc_clamped_relu2_inplace(x, (int64_t)M * w.K, CLAMP, st);
            qlin(w, x, M, y);
            return;
        }
        if (w.is_qsub()) {
            if (M <= 8) { ncx::launch_gemv_qsub_bf16(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
            if (use_pp && M >= 9 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_qsub_bf16(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
