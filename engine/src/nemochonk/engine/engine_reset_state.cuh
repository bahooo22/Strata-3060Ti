// engine: engine_reset_state.cuh - part 09 of the engine split. NcEngine::reset_state
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t need = 0;
        const size_t max_q = std::max(g.max_fp8_elems, g.max_deq_elems);
        const size_t f32_io_need = (size_t)2 * (size_t)Tmax * g.max_linear_io;
        if (nc_use_fp32_prefill(g.dev_id)) {
            need = (std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io) * 2u;
        } else if (!g.has_bf16_tc) {
            need = std::max(std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io, f32_io_need);
        } else if (max_q > 0) {
            need = std::max(max_q, f32_io_need);
        }
        if (need > 0) {
            if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
            g.fp8_deq_elems = need;
        }
        // Exact FP32 WY chunked GDP prefill scratch: reuse d_fp8_deq or d_idx_scores at 0 extra VRAM when large enough,
        // else allocate a compact 64-tok sub-batch workspace (~18 MiB for Nano, ~30 MiB for Flash).
        if (cfg_.num_gdp_layers > 0 && cfg_.gdp_qk_head_dim == 128 && cfg_.gdp_v_head_dim == 64 && cfg_.gdp_num_householder == 3) {
            const size_t wy_min = nc_gdp_wy_workspace_bytes(32, cfg_.gdp_n_v_heads);
            const size_t wy_compact = nc_gdp_wy_workspace_bytes(64, cfg_.gdp_n_v_heads);
            const size_t idx_bytes = (size_t)std::min(Tmax, GpuCtx::IDX_TILE) * (size_t)opts.max_ctx * sizeof(float);
            if (g.d_fp8_deq != nullptr && g.fp8_deq_elems * sizeof(__nv_bfloat16) >= wy_min) {
                g.d_gdp_wy = g.d_fp8_deq;
                g.gdp_wy_bytes = g.fp8_deq_elems * sizeof(__nv_bfloat16);
            } else if (g.d_idx_scores != nullptr && idx_bytes >= wy_min) {
                g.d_gdp_wy = g.d_idx_scores;
                g.gdp_wy_bytes = idx_bytes;
            } else if ((g.d_gdp_wy = g.dev_alloc<uint8_t>(wy_compact, err)) != nullptr) {
                g.gdp_wy_bytes = wy_compact;
            } else {
                err.clear(); // non-fatal: fall back seamlessly to sequential k_gdp_recurrence_128x8
            }
            // Warm cuBLAS strided-batched FP32 SGEMM handle once at load so first pp512 never pays ~50ms cold init!
            if (g.d_gdp_wy != nullptr && g.cublas != nullptr) {
                float* wf = static_cast<float*>(g.d_gdp_wy);
                const float one = 1.0f, zero = 0.0f;
                cudaMemsetAsync(wf, 0, 768u * sizeof(float), g.stream);
                cublasSetStream(g.cublas, g.stream);
                cublasSgemmStridedBatched(g.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                          16, 16, 16, &one,
                                          wf, 16, 256,
                                          wf + 256, 16, 256,
                                          &zero,
                                          wf + 512, 16, 256, 1);
                cudaStreamSynchronize(g.stream);
            }
        }
        if (opts.promote_thresh > 0 && impl_->max_eb_total > 0) {
            for (int ri = 0; ri < GpuCtx::PROMO_RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_promo_ring[ri], impl_->max_eb_total));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.promo_ring_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            }
        }
        const char* pcie_cold_env = std::getenv("STRATA_PCIE_COLD_PREFILL");
        const int pcie_cold_mode = pcie_cold_env ? std::atoi(pcie_cold_env) : -1; // -1=auto, 0=off, 1=force
        bool enable_cold_stage = false;
        int cold_min_t = 32;
        if (Tmax >= 32 && nc_tc_ok(g.sm_version) && impl_->max_eb_total > 0 && !impl_->blocks.empty()) {
            const int eff_cpu_thr = (opts.cpu_threads > 0) ? opts.cpu_threads : nc_auto_cpu_threads();
            if (pcie_cold_mode > 0) {
                enable_cold_stage = true;
                cold_min_t = 32;
                std::fprintf(stderr, "[nc]   GPU %d cold-expert GPU prefill FORCED ON (STRATA_PCIE_COLD_PREFILL=%d, min_t=%d, CPU=%d thr)\n",
                             g.dev_id, pcie_cold_mode, cold_min_t, eff_cpu_thr);
            } else if (pcie_cold_mode == 0) {
                std::fprintf(stderr, "[nc]   GPU %d cold-expert GPU prefill FORCED OFF (STRATA_PCIE_COLD_PREFILL=0, CPU=%d thr)\n",
                             g.dev_id, eff_cpu_thr);
            } else if (pcie_cold_mode < 0 && opts.peer_device < 0) {
                // Stabilized pinned H2D PCIe bandwidth probe (#11477): warmup + best of 5 x 32 MiB copies so transient
                // scheduler/PCIe-power-state jitter does not flip cold-expert GPU prefill ON/OFF between starts.
                constexpr size_t PROBE_B = 32ULL << 20;
                constexpr int PROBE_REPS = 5;
                void *h_pr = nullptr, *d_pr = nullptr;
                if (cudaMallocHost(&h_pr, PROBE_B) == cudaSuccess && cudaMalloc(&d_pr, PROBE_B) == cudaSuccess) {
                    std::memset(h_pr, 0, PROBE_B);
                    cudaEvent_t pe0 = nullptr, pe1 = nullptr;
                    cudaEventCreate(&pe0);
                    cudaEventCreate(&pe1);
                    // Warmup copy to wake PCIe link from L0s/L1 power saving
                    cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                    (void)cudaStreamSynchronize(g.copy_stream);
                    double best_gbps = 0.0;
                    for (int rep = 0; rep < PROBE_REPS; ++rep) {
#if defined(STRATA_USE_HIP)
                        const auto t0 = std::chrono::steady_clock::now();
                        cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                        (void)cudaStreamSynchronize(g.copy_stream);
                        const double ms_rep = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
#else
                        cudaEventRecord(pe0, g.copy_stream);
                        cudaMemcpyAsync(d_pr, h_pr, PROBE_B, cudaMemcpyHostToDevice, g.copy_stream);
                        cudaEventRecord(pe1, g.copy_stream);
                        cudaEventSynchronize(pe1);
                        float ms_f = 0.0f;
                        cudaEventElapsedTime(&ms_f, pe0, pe1);
                        const double ms_rep = (double)ms_f;
#endif
                        if (ms_rep > 1e-3) {
                            const double cur = (double)PROBE_B / (ms_rep * 1e6);
                            if (cur > best_gbps) best_gbps = cur;
                        }
                    }
                    const double gbps = best_gbps;
                    cudaEventDestroy(pe0);
                    cudaEventDestroy(pe1);
                    if (gbps >= 36.0) {
                        enable_cold_stage = true;
                        cold_min_t = 32;
                    } else if (gbps >= 22.0 && Tmax >= 512 && eff_cpu_thr <= 12) {
                        enable_cold_stage = true;
                        cold_min_t = 512;
                    }
                    std::fprintf(stderr, "[nc]   GPU %d PCIe H2D probe: %.1f GB/s (best of %dx32 MiB, CPU=%d thr) -> cold-expert GPU prefill %s\n",
                                 g.dev_id, gbps, PROBE_REPS, eff_cpu_thr, enable_cold_stage ? "ON" : "OFF (CPU AVX2)");
                }
                if (d_pr) cudaFree(d_pr);
                if (h_pr) cudaFreeHost(h_pr);
            }
        }
        if (enable_cold_stage) {
            const int cslots = std::clamp((int)((32ULL << 20) / impl_->max_eb_total), 4, 32);
            const size_t max_tk = (size_t)Tmax * (size_t)cfg_.num_experts_per_tok;
            bool ok_cold = true;
            for (int bi = 0; bi < GpuCtx::COLD_STAGE_BUFS && ok_cold; ++bi) {
                if (cudaMallocHost(&g.h_cold_stage[bi], (size_t)cslots * impl_->max_eb_total) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_groups[bi], max_tk * sizeof(GpuExpertGroup)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_tok[bi], max_tk * sizeof(int32_t)) != cudaSuccess ||
                    cudaMallocHost(&g.h_cold_wt[bi], max_tk * sizeof(float)) != cudaSuccess ||
                    !(g.d_cold_stage[bi]  = g.dev_alloc<uint8_t>((size_t)cslots * impl_->max_eb_total, err)) ||
                    !(g.d_cold_groups[bi] = g.dev_alloc<GpuExpertGroup>(max_tk, err)) ||
                    !(g.d_cold_tok[bi]    = g.dev_alloc<int32_t>(max_tk, err)) ||
                    !(g.d_cold_wt[bi]     = g.dev_alloc<float>(max_tk, err))) {
                    ok_cold = false;
                    err.clear();
                    break;
                }
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_copy[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_cold_compute[bi], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.ev_cold_compute[bi], g.stream));
            }
            if (ok_cold) {
                g.cold_stage_slots = cslots;
                g.cold_stage_min_t = cold_min_t;
            }
        }
    }

    if (impl_->stable && impl_->sk_expert_count) {
        err="stable mode requires all MXFP4 experts"; return false;
    }
    int peer_slots_per_layer = 0;
    if (opts.peer_device >= 0) {
        if (n_gpus != 1 || opts.peer_device == opts.gpu_ids[0]) {
            err = "Asymmetric --peer-device requires --gpus 1 and peer_device != primary gpu_id";
            return false;
        }
        int dev_count = 0;
        NC_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (opts.peer_device >= dev_count) {
            err = "Invalid --peer-device " + std::to_string(opts.peer_device) + " (only " + std::to_string(dev_count) + " CUDA devices)";
            return false;
        }
        auto& p = impl_->peer;
        p.dev_id = opts.peer_device;
        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, p.dev_id));
        p.dev_name = prop.name;
        p.sm_version = prop.major * 10 + prop.minor;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_h2d_groups, cudaEventDisableTiming));

        if (!(p.d_latent_in       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(p.d_moe_inter       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        if (!(p.d_latent_accum    = p.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(p.d_w1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_w2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_tok        = p.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_wt         = p.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(p.d_groups          = p.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_pkt        = p.dev_alloc<GpuTaskPacket>(PeerCtx::TASK_PKT_RING, err))) return false;
        if (!(p.d_group_pkt       = p.dev_alloc<GpuGroupPacket>(PeerCtx::GROUP_PKT_RING, err))) return false;
        if (!(p.d_blocks_finished = p.dev_alloc<int>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemset(p.d_blocks_finished, 0, sizeof(int)));
        if (impl_->is_gguf) {
            if (!(p.d_moe_lat_q8   = p.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_glat_q8  = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_inter_q8 = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
        }

        NC_CUDA_CHECK(cudaMallocHost(&p.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_pkt, (size_t)PeerCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_group_pkt, (size_t)PeerCtx::GROUP_PKT_RING * sizeof(GpuGroupPacket)));

        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&p.h_latent_in_ring[ri], (size_t)Tmax * L * sizeof(__nv_bfloat16)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.in_h2d_ev[ri], cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_latent_out_ring[ri], (size_t)Tmax * L * sizeof(float),
                                        cudaHostAllocPortable | cudaHostAllocMapped));
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_peer[ri], (void*)p.h_latent_out_ring[ri], 0));
        }
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_done_flag, sizeof(uint32_t),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        *p.h_done_flag = 0;
        p.seq = 0;
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_peer, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_main[ri], (void*)p.h_latent_out_ring[ri], 0));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.main_read_ev[ri], cudaEventDisableTiming));
        }
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_main, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        size_t p_free = 0, p_tot = 0;
        cudaMemGetInfo(&p_free, &p_tot);
        size_t p_reserve = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t p_avail = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            p_avail = std::min(p_avail, cap_b);
        }
        size_t sum_eb_all = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) sum_eb_all += impl_->blocks[(size_t)b].moe.eb.total();
        }
        if (impl_->mtp.loaded) sum_eb_all += impl_->mtp.moe.eb.total();
        if (sum_eb_all > 0) {
            peer_slots_per_layer = (int)(p_avail / sum_eb_all);
            peer_slots_per_layer = std::min(peer_slots_per_layer, cfg_.num_experts);
        }
        placement_.peer_device = p.dev_id;
        placement_.peer_slots_per_moe = peer_slots_per_layer;
        placement_.peer_direct_signal = impl_->peer_direct_signal;
    }

    if(opts.graphs){
        NC_CUDA_CHECK(cudaMallocHost(&impl_->host_pos,sizeof(int)));
        for(auto& g:impl_->gpus){
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if(opts.split_pipe) NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.consumed,cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.handoff,cudaEventDisableTiming));
            if(!(g.live_pos=g.dev_alloc<int>(1,err)))return false;
        }
        for(int i=0;i<n_gpus;i++) for(int j=0;j<n_gpus;j++) if(i!=j){
            auto& a=impl_->gpus[i]; auto& b=impl_->gpus[j];
            NC_CUDA_CHECK(cudaSetDevice(a.dev_id));
            int can=0;
            NC_CUDA_CHECK(cudaDeviceCanAccessPeer(&can,a.dev_id,b.dev_id));
            if(can){
                auto rc=cudaDeviceEnablePeerAccess(b.dev_id,0);
                if(rc==cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                else if(rc!=cudaSuccess){can=0;cudaGetLastError();}
            }
            if(!can || !probe_direction(a.dev_id,b.dev_id,(unsigned*)a.d_streams,(unsigned*)b.d_streams)){
                std::fprintf(stderr,"[wave] P2P probe failed %d->%d, eager host bridge\n",i,j);
                opts_.graphs=false;
                impl_->p2p_ok=false;
                std::fill(impl_->p2p_pair.begin(),impl_->p2p_pair.end(),false);
            }
        }
    }
    impl_->eprof_path = Impl::resolve_eprof_path(opts);
    placement_.eprof_loaded = Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, impl_->eprof_counts);
    int total_vram_exp = 0;
    int total_peer_exp = 0;
    int total_moe_exp = cfg_.num_moe_layers * cfg_.num_experts + (impl_->mtp.loaded ? cfg_.num_experts : 0);
    std::vector<int> blk_moe_idx(impl_->blocks.size(), -1);
    {
        int mi = 0;
        for (size_t b = 0; b < impl_->blocks.size(); ++b) {
            if (impl_->blocks[b].spec.ffn == FfnKind::MOE) blk_moe_idx[b] = mi++;
        }
    }
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        if(opts.stage_min){
            for(int i=0;i<2;i++){
                g.slab[i]=opts.reclaim_prefill ?
                    reinterpret_cast<uint8_t*>(g.wy_blocks)+g.wy_bytes+i*g.slab_size*impl_->eb.total() :
                    g.dev_alloc<uint8_t>(g.slab_size*impl_->eb.total(),err);
                if(!g.slab[i])return false;
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ready[i],cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.used[i],cudaEventDisableTiming));
            }
        }
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        std::vector<std::pair<MoeLayerWeights*, int>> gpu_moes;
        for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) {
                gpu_moes.push_back({&impl_->blocks[(size_t)b].moe, blk_moe_idx[(size_t)b]});
            }
        }
        int trunk=int(gpu_moes.size());
        bool has_draft=impl_->mtp.loaded && impl_->mtp.gpu_slot==gi;
        if(has_draft)gpu_moes.push_back({&impl_->mtp.moe, -1});

        size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            avail_b = std::min(avail_b, cap_b);
        }
        if (opts.elastic) {
            const size_t gran = (size_t)nc_vmm_granularity(g.dev_id);
            avail_b = (avail_b > gran) ? (avail_b - gran) : 0;
        }
        int slots_per_layer = 0;
        if (impl_->split_fast || rank >= 0) {
        bool separate=has_draft && opts.draft_slots>=0;
        if(separate){
            bool draft_spare=impl_->cache_budget && opts.draft_slots>0 && opts.draft_slots<cfg_.num_experts;
            size_t bytes=size_t(opts.draft_slots+int(draft_spare))*impl_->eb.total();
            if(bytes>avail_b){err="not enough memory for draft slots";return false;}
            avail_b-=bytes;
        }
        int requested=gi==n_gpus-1 && opts.last_slots>=0 ? opts.last_slots : opts.fixed_slots;
        int uniform=int(gpu_moes.size())-int(separate);
        if (uniform) {
            slots_per_layer = (int)(avail_b / ((size_t)uniform * impl_->eb.total()));
            // Charge a spare to partial layers only. Do not round away
            // the spare before handling a fixed 511-slot request.
            if(impl_->cache_budget && slots_per_layer>0 &&
               (slots_per_layer<cfg_.num_experts || (requested>=0 && requested<cfg_.num_experts)))
                --slots_per_layer;
            slots_per_layer=std::min(slots_per_layer,cfg_.num_experts);
        }
        if(requested>=0 && uniform){
            if (!impl_->stable || slots_per_layer<requested){
                err="fixed slots require stable mode; available on GPU "+std::to_string(gi)+": "+std::to_string(slots_per_layer); return false;
            }
            slots_per_layer=requested;
        }
        int extra=opts.reclaim_prefill ? SplitArena::extra(g.arena_bytes,impl_->eb.total(),trunk,slots_per_layer) : 0;
        int borrowed_layer=0;
        if(impl_->split_fast && !opts.quiet)std::fprintf(stderr,
            "[split] gpu=%d trunk=%d fixed=%d decode=%d draft=%d reserve=%zu\n",gi,trunk,
            slots_per_layer,slots_per_layer+extra,has_draft?(separate?opts.draft_slots:slots_per_layer):0,reserve_b);
        if(rank>=0 && slots_per_layer!=512){err="TP4 requires 512 resident experts";return false;}
        placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;
        for (auto& pr : gpu_moes) {
            MoeLayerWeights* mp = pr.first;
            if(extra && mp!=&impl_->mtp.moe){
                mp->borrowed=reinterpret_cast<uint8_t*>(g.wy_blocks)+borrowed_layer++*extra*impl_->eb.total();
                mp->refill.resize(extra);
            }
            int resident=(separate && mp==&impl_->mtp.moe)?opts.draft_slots:slots_per_layer;
            if (!impl_->load_moe_experts_placed(g, *mp, cfg_, resident, opts_.promote_thresh, err,
                                                (gi == 0 && impl_->peer.active()) ? &impl_->peer : nullptr,
                                                (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0)) {
                return false;
            }
            if(impl_->split_fast && mp->vram_slots<cfg_.num_experts){
                if ((opts.split_early_cpu || opts.route_packet) && !g.route_host) {
                    NC_CUDA_CHECK(cudaHostAlloc(&g.route_host, sizeof(sm86::ahead::Packet), cudaHostAllocMapped));
                    NC_CUDA_CHECK(cudaHostGetDevicePointer(&g.route_device, g.route_host, 0));
                }
                mp->device_map=g.dev_alloc<int>(cfg_.num_experts,err);
                if(!mp->device_map)return false;
                NC_CUDA_CHECK(cudaMemcpy(mp->device_map,mp->expert_to_slot.data(),
                    cfg_.num_experts*sizeof(int),cudaMemcpyHostToDevice));
                if(mp->borrowed){
                    mp->decode_slots=mp->expert_to_slot;
                    for(int j=0;j<extra;j++)mp->decode_slots[mp->refill[j]]=512+j;
                    mp->decode_map=g.dev_alloc<int>(cfg_.num_experts,err);
                    if(!mp->decode_map)return false;
                    NC_CUDA_CHECK(cudaMemcpy(mp->decode_map,mp->decode_slots.data(),
                                              cfg_.num_experts*sizeof(int),cudaMemcpyHostToDevice));
                }
            }
            if ((impl_->cache_budget && mp->adaptive) ||
                (opts_.promote_thresh > 0 && !mp->pinned_mxfp4_no_host)) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
            }
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            placement_.expert_vram_gib[(size_t)gi] += (double)((size_t)mp->vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
            placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        }
        } else {
        if (!gpu_moes.empty()) {
            size_t sum_eb = 0;
            for (auto& pr : gpu_moes) sum_eb += pr.first->eb.total();
            if (sum_eb > 0) slots_per_layer = (int)(avail_b / sum_eb);
            slots_per_layer = std::min(slots_per_layer, cfg_.num_experts);
        }
        if (opts.elastic && !gpu_moes.empty() && slots_per_layer > 0) {
            size_t total_exp_bytes = 0;
            for (auto& pr : gpu_moes) {
                MoeLayerWeights* mp = pr.first;
                g.elastic_moes.push_back(mp);
                g.elastic_moe_off.push_back(total_exp_bytes);
                g.elastic_moe_max_slots.push_back(slots_per_layer);
                total_exp_bytes += (size_t)slots_per_layer * mp->eb.total();
            }
            if (!g.elastic_exp_vmm.reserve(g.dev_id, total_exp_bytes) ||
                !g.elastic_exp_vmm.map_range(0, g.elastic_exp_vmm.chunks(), [&]() {
                    return nc_vmm_chunk_new(g.dev_id, g.elastic_exp_vmm.granularity());
                })) {
                err = "CUDA VMM (--elastic) expert pool allocation failed on GPU " + std::to_string(g.dev_id);
                return false;
            }
            for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
                g.elastic_moes[i]->d_expert_pool = g.elastic_exp_vmm.base() + g.elastic_moe_off[i];
            }
        }
        placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;
        for (auto& pr : gpu_moes) {
            MoeLayerWeights* mp = pr.first;
            const int mi = pr.second;
            const uint64_t* hot_ptr = (placement_.eprof_loaded && mi >= 0 && mi < cfg_.num_moe_layers)
                ? (impl_->eprof_counts.data() + (size_t)mi * cfg_.num_experts) : nullptr;
            const bool use_gguf_exp = (mp->gguf_src != nullptr);
            PeerCtx* peer_arg = (gi == 0 && impl_->peer.active()) ? &impl_->peer : nullptr;
            int peer_sl_arg   = (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0;
            bool ok = use_gguf_exp
                ? impl_->gguf_load_moe_experts_placed(g, *mp, cfg_, slots_per_layer, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr)
                : impl_->load_moe_experts_placed(g, *mp, cfg_, slots_per_layer, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr);
            if (!ok) return false;
            if (opts.promote_thresh > 0 && !mp->pinned_mxfp4_no_host) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
            }
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            placement_.expert_vram_gib[(size_t)gi] += (double)((size_t)mp->vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
            placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        }
        }
        if(opts.split_profile){
            int gdp=0,dsa=0;
            for(int b=placement_.block_start[gi];b<placement_.block_end[gi];b++)
                (impl_->blocks[b].spec.mixer==MixerKind::GDP ? gdp : dsa)++;
            size_t kv=size_t(opts.max_ctx)*(2*cfg_.head_dim+cfg_.dsa_head_dim)*2;
            size_t recurrent=size_t(gdp)*(6*cfg_.gdp_conv_dim()+4*cfg_.gdp_n_v_heads*cfg_.gdp_v_head_dim*cfg_.gdp_qk_head_dim);
            size_t history=opts.load_mtp ? recurrent*4 : 0;
            NC_CUDA_CHECK(cudaMemGetInfo(&free_b,&tot_b));
            std::fprintf(stderr,"[bytes] gpu=%d scratch=%zu wy=%zu slab=%zu blocks=%zu kv=%zu recurrent=%zu history=%zu head=%zu draft=%zu draft_kv=%zu allocated=%zu used=%zu free=%zu\n",
                gi,g.scratch,g.wy_bytes,opts.stage_min?2*g.slab_size*impl_->eb.total():size_t(0),
                g.block_bytes,dsa*kv,recurrent,history,g.head_bytes,g.draft_bytes,has_draft?kv:size_t(0),
                g.allocated,tot_b-free_b,free_b);
        }
    }
    if(opts_.graphs && total_vram_exp!=total_moe_exp){
        opts_.graphs=false;
        std::fprintf(stderr,"[wave] partial placement: eager fallback\n");
    }
    placement_.total_vram_experts = total_vram_exp;
    placement_.total_peer_experts = total_peer_exp;
    placement_.total_moe_experts = total_moe_exp;
    placement_.expert_ram_gib = (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0);

    if(opts_.graphs && impl_->tok_emb_qtype == NcQuantType::BF16){
        const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)H;
        for(int i=0;i<n_gpus;i++) if(i==0 || (i==n_gpus-1 && impl_->mtp.loaded)){
            auto& g=impl_->gpus[i];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if(!(g.table=g.dev_alloc<__nv_bfloat16>(emb_elems,err)) ||
               !(g.token_ids=g.dev_alloc<int>(Tmax,err)))return false;
            NC_CUDA_CHECK(cudaMemcpy(g.table,impl_->tok_emb_raw.get(),emb_elems*2,cudaMemcpyHostToDevice));
        }
    }
    int expected_low=impl_->low_bits?224+64*int(impl_->low_trunk)+int(impl_->low_head):0;
    if(impl_->low_count!=expected_low){
        err="unexpected low-bit matrix count "+std::to_string(impl_->low_count);return false;
    }
    if (q!="bf16" && (impl_->fp8_linear_count!=(impl_->quant_a?104:0) ||
        impl_->q8_count+impl_->low_count!=(impl_->q8all?104+(impl_->mtp.loaded?13:0):0)+(impl_->quant_b?280:0)+(impl_->quant_c?1:0))) {
        err="unexpected packed matrix count"; return false;
    }
    if (!opts.quiet && (impl_->stable || q!="bf16")) std::fprintf(stderr,"[wave] quant=%s q8=%d fp8=%d stable=%d\n",
        q.c_str(),impl_->q8_count,impl_->fp8_linear_count,int(impl_->stable));
    // Opportunistic BF16 dense prefill cache in leftover VRAM (never steals expert/KV headroom).
    // Eliminates repeated per-chunk dequantization of quantized dense weights during long prefill.
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        if (!g.has_bf16_tc) continue;
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        const size_t keep_b = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        size_t budget_b = (fb > keep_b) ? (fb - keep_b) : 0;
        if (budget_b < (64ULL << 20)) continue;
        int cached_cnt = 0;
        size_t cached_bytes = 0;
        auto try_cache = [&](NcLinearWeight& w) {
            if (!nc_can_cache_linear_bf16(w)) return;
            const size_t bytes = (size_t)w.N * (size_t)w.K * sizeof(__nv_bfloat16);
            if (bytes > budget_b) return;
            std::string cerr;
            __nv_bfloat16* p = g.dev_alloc<__nv_bfloat16>((size_t)w.N * (size_t)w.K, cerr);
            if (!p) { budget_b = 0; return; }
            nc_cache_linear_bf16(w, p, g.stream);
            w.bf16 = p;
            budget_b -= bytes;
            cached_bytes += bytes;
            cached_cnt++;
        };
        for (auto& bw : impl_->blocks) {
            if (bw.gpu_slot != gi) continue;
            if (bw.spec.mixer == MixerKind::GDP) {
                try_cache(bw.gdp.w_fused_in);
                try_cache(bw.gdp.wq); try_cache(bw.gdp.wk); try_cache(bw.gdp.wv);
                try_cache(bw.gdp.wo_gate); try_cache(bw.gdp.w_decay); try_cache(bw.gdp.w_beta);
                try_cache(bw.gdp.wo);
            } else {
                try_cache(bw.dsa.w_fused_in);
                try_cache(bw.dsa.wq); try_cache(bw.dsa.wk); try_cache(bw.dsa.wv); try_cache(bw.dsa.wo);
                try_cache(bw.dsa.idx_wq_b); try_cache(bw.dsa.idx_wk); try_cache(bw.dsa.idx_w_proj);
            }
            if (bw.spec.ffn == FfnKind::DENSE) {
                try_cache(bw.dense.w1); try_cache(bw.dense.w2);
            } else {
                try_cache(bw.moe.gate); try_cache(bw.moe.down_proj); try_cache(bw.moe.up_proj);
                try_cache(bw.moe.shared_w1); try_cache(bw.moe.shared_w2);
            }
        }
        if (cached_cnt > 0) {
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            placement_.dense_gib[(size_t)gi] += (double)cached_bytes / (1024.0 * 1024.0 * 1024.0);
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc]   GPU %d: dense BF16 prefill cache = %d weights (%.2f GiB)\n",
                             g.dev_id, cached_cnt, (double)cached_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads, impl_->stable, opts.cpu_q8);
    if (opts.lookup_min_match > 0) {
        const int min_m = std::max(3, opts.lookup_min_match);
        impl_->suffix_drafter = std::make_unique<strata::spec::SuffixDrafter>(
            min_m, 32, (size_t)std::max(opts.max_ctx, 16384));
        impl_->suffix_drafter->configure_from_env();
        impl_->suffix_synced_len = 0;
    }
    if (!opts.mmproj_path.empty()) {
        if (!impl_->mmproj.load(opts.mmproj_path, opts.gpu_ids[0], err)) return false;
        if (impl_->mmproj.config().projection_dim != cfg_.dim) {
            err = "mmproj projection_dim (" + std::to_string(impl_->mmproj.config().projection_dim) +
                  ") != model dim (" + std::to_string(cfg_.dim) + ")";
            return false;
        }
    }
    reset_state();

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (mxfp4=%s, sk=%s) | FP8=%d KQ_lin=%d KQ_exp=%d SK=%d | P2P=%d | overlap=%d | promote=%d | MTP=%d | eprof=%d | kv=%s | chunk=%d\n",
                     load_s, impl_->cpu_pool->num_threads(), active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     impl_->fp8_linear_count, impl_->kquant_linear_count, impl_->kquant_expert_count, impl_->sk_expert_count,
                     (int)impl_->p2p_ok, (int)opts.shortcut_overlap, opts_.promote_thresh, (int)impl_->mtp.loaded,
                     (int)placement_.eprof_loaded, nc_kv_type_name(opts.kv_type), opts_.max_chunk);
        for (int gi = 0; gi < n_gpus; ++gi) {
            const auto& g = impl_->gpus[(size_t)gi];
            const char* pf_tag = nc_use_fp32_prefill(g.dev_id) ? "FP32-SIMT"
                               : (g.has_bf16_tc ? "BF16-TC" : "FP16-TC");
            std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, pf_tag,
                         placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                         placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                         placement_.expert_vram_gib[(size_t)gi],
                         placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                         100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
        }
        if (impl_->peer.active()) {
            std::fprintf(stderr, "[nc]   Peer GPU %d (%s, sm_%d, direct_signal=%d): experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         impl_->peer.dev_id, impl_->peer.dev_name.c_str(), impl_->peer.sm_version,
                         (int)impl_->peer_direct_signal, placement_.peer_expert_vram_gib,
                         placement_.peer_slots_per_moe, cfg_.num_experts,
                         100.0 * placement_.peer_slots_per_moe / cfg_.num_experts);
        }
        std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB\n",
                     total_vram_exp + total_peer_exp, total_moe_exp,
                     100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp,
                     total_peer_exp, placement_.expert_ram_gib);
    }
    return true;
}

void NcEngine::reset_state() {
    cur_pos_ = 0;
    if(tp_){for(auto& e:tp_->ranks)e.reset_state();return;}
    active_tokens_.clear();
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
