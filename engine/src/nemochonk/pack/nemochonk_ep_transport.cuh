// pack: nemochonk_ep_transport.cuh - part 04 of the nemochonk_ep_multigpu split. LatentEpTransport: pinned ring, P2P, worker loop
// -----------------------------------------------------------------------------
LatentEpTransport::~LatentEpTransport() {
    shutdown();
}

void LatentEpTransport::release_pinned_ring() noexcept {
    if (pinned_ring_ptr_ != nullptr) {
        free_ep_pinned_buffer(pinned_ring_ptr_, pinned_alloc_sz_, pinned_locked_, pinned_cuda_alloc_);
    }
    pinned_ring_ptr_   = nullptr;
    pinned_alloc_sz_   = 0u;
    pinned_ring_bytes_ = 0ull;
    pinned_locked_     = false;
    pinned_cuda_alloc_ = false;
    ring_slot_cursor_  = 0u;
    ring_slot_stride_  = 0ull;
}

void LatentEpTransport::shutdown() noexcept {
    if (!workers_.empty()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            cv_.notify_all();
        }
        for (std::thread& th : workers_) {
            if (th.joinable()) {
                th.join();
            }
        }
        workers_.clear();
    }
    release_pinned_ring();
    ranks_.clear();
    p2p_accessible_.clear();
    initialized_ = false;
    stop_        = false;
    epoch_       = 0ull;
}

bool LatentEpTransport::p2p_peer_access_enabled(uint32_t src_rank, uint32_t dst_rank) const noexcept {
    if (src_rank >= opts_.world_size || dst_rank >= opts_.world_size) {
        return false;
    }
    if (src_rank == dst_rank) {
        return true;
    }
    const size_t idx = static_cast<size_t>(src_rank) * opts_.world_size + dst_rank;
    return idx < p2p_accessible_.size() && p2p_accessible_[idx] != 0u;
}

bool LatentEpTransport::init(const EpTransportOptions& opts, std::string* err) {
    shutdown();

    if (opts.world_size != 1u && opts.world_size != 2u && opts.world_size != 4u) {
        if (err) *err = "LatentEpTransport world_size must be 1, 2, or 4";
        return false;
    }
    if (opts.max_rows == 0u || opts.dim == 0u || opts.latent_dim == 0u) {
        if (err) *err = "LatentEpTransport dimensions must be > 0";
        return false;
    }

    opts_ = opts;
    const uint32_t W = opts_.world_size;

    ranks_.clear();
    ranks_.reserve(W);
    for (uint32_t r = 0u; r < W; ++r) {
        auto rb = std::make_unique<RankBuffers>();
        rb->rank = r;
        rb->hit_rows.reserve(opts_.max_rows);
        rb->scatter_wire.resize(static_cast<size_t>(opts_.max_rows) * opts_.latent_dim * sizeof(float), 0u);
        rb->gather_latent_wire.resize(static_cast<size_t>(opts_.max_rows) * opts_.latent_dim * sizeof(float), 0u);
        rb->gather_shared_wire.resize(static_cast<size_t>(opts_.max_rows) * opts_.dim * sizeof(float), 0u);
        rb->z_in_unpacked.assign(static_cast<size_t>(opts_.max_rows) * opts_.latent_dim, 0.0f);
        rb->z_partial_f32.assign(static_cast<size_t>(opts_.max_rows) * opts_.latent_dim, 0.0f);
        rb->u_shared_f32.assign(static_cast<size_t>(opts_.max_rows) * opts_.dim, 0.0f);
        if (opts_.transport_kind == TransportKind::NvlinkOrPcieP2P) {
            rb->p2p_peer_rx_slot.resize(rb->scatter_wire.size(), 0u);
            rb->p2p_peer_tx_slot.resize(rb->gather_latent_wire.size() + rb->gather_shared_wire.size(), 0u);
        }
        ranks_.push_back(std::move(rb));
    }

    // Configure P2P peer access matrix
    p2p_accessible_.assign(static_cast<size_t>(W) * W, 0u);
    for (uint32_t a = 0u; a < W; ++a) {
        p2p_accessible_[static_cast<size_t>(a) * W + a] = 1u;
    }
    if (opts_.transport_kind == TransportKind::NvlinkOrPcieP2P) {
#if STRATA_NC_EP_GPU
        if (opts_.gpu_device_ids.size() == W) {
            for (uint32_t a = 0u; a < W; ++a) {
                for (uint32_t b = 0u; b < W; ++b) {
                    if (a == b) continue;
                    int can = 0;
#if defined(__HIPCC__)
                    if (hipDeviceCanAccessPeer(&can, opts_.gpu_device_ids[a], opts_.gpu_device_ids[b]) == hipSuccess && can != 0) {
                        (void)hipSetDevice(opts_.gpu_device_ids[a]);
                        (void)hipDeviceEnablePeerAccess(opts_.gpu_device_ids[b], 0);
                        p2p_accessible_[static_cast<size_t>(a) * W + b] = 1u;
                    }
#else
                    if (cudaDeviceCanAccessPeer(&can, opts_.gpu_device_ids[a], opts_.gpu_device_ids[b]) == cudaSuccess && can != 0) {
                        (void)cudaSetDevice(opts_.gpu_device_ids[a]);
                        (void)cudaDeviceEnablePeerAccess(opts_.gpu_device_ids[b], 0);
                        p2p_accessible_[static_cast<size_t>(a) * W + b] = 1u;
                    }
#endif
                }
            }
        } else {
            for (uint32_t a = 0u; a < W; ++a) {
                for (uint32_t b = 0u; b < W; ++b) {
                    p2p_accessible_[static_cast<size_t>(a) * W + b] = 1u;
                }
            }
        }
#else
        for (uint32_t a = 0u; a < W; ++a) {
            for (uint32_t b = 0u; b < W; ++b) {
                p2p_accessible_[static_cast<size_t>(a) * W + b] = 1u;
            }
        }
#endif
    }

    // Allocate page-locked ring buffer for `HostPinnedRing`
    if (opts_.transport_kind == TransportKind::HostPinnedRing) {
        constexpr uint32_t kRingSlots = 2u;
        const uint64_t per_rank_bytes =
            static_cast<uint64_t>(opts_.max_rows) * opts_.latent_dim * sizeof(float) +
            static_cast<uint64_t>(opts_.max_rows) * opts_.latent_dim * sizeof(float) +
            static_cast<uint64_t>(opts_.max_rows) * opts_.dim * sizeof(float);
        ring_slot_stride_  = align_up_u64(static_cast<uint64_t>(W) * per_rank_bytes, 4096ull);
        pinned_ring_bytes_ = static_cast<uint64_t>(kRingSlots) * ring_slot_stride_;
        void* p = alloc_ep_pinned_buffer(
            static_cast<size_t>(pinned_ring_bytes_),
            pinned_alloc_sz_,
            pinned_locked_,
            pinned_cuda_alloc_
        );
        if (p == nullptr) {
            if (err) *err = "Failed to allocate HostPinnedRing exchange buffer";
            return false;
        }
        pinned_ring_ptr_ = static_cast<uint8_t*>(p);
        std::memset(pinned_ring_ptr_, 0, pinned_alloc_sz_);
    }

    // Spawn persistent worker threads for multi-GPU concurrent rank dispatch (`W > 1`)
    if (W > 1u) {
        stop_  = false;
        epoch_ = 0ull;
        workers_.reserve(W);
        for (uint32_t r = 0u; r < W; ++r) {
            workers_.emplace_back(&LatentEpTransport::worker_loop, this, r);
        }
    }

    initialized_ = true;
    return true;
}

void LatentEpTransport::worker_loop(uint32_t rank_idx) {
    uint64_t seen_epoch = 0ull;
    for (;;) {
        const RankWorkerFn* fn    = nullptr;
        uint32_t            M     = 0u;
        const float*        x_sh  = nullptr;
        const uint8_t*      amask = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&]() { return stop_ || epoch_ > seen_epoch; });
            if (stop_) {
                break;
            }
            seen_epoch = epoch_;
            fn         = active_fn_;
            M          = active_M_;
            x_sh       = active_x_shared_;
            amask      = active_mask_;
        }

        RankBuffers& rb = *ranks_[rank_idx];
        RankDispatchView view{};
        view.rank            = rank_idx;
        view.M               = M;
        view.dim             = opts_.dim;
        view.latent_dim      = opts_.latent_dim;
        view.hit_rows        = rb.hit_rows.empty() ? nullptr : rb.hit_rows.data();
        view.hit_row_count   = static_cast<uint32_t>(rb.hit_rows.size());
        view.z_in_packed_f32 = rb.z_in_unpacked.data();
        view.x_shared_f32    = x_sh;
        view.active_mask     = amask;
        view.z_partial_out   = rb.z_partial_f32.data();
        view.u_shared_out    = rb.u_shared_f32.data();
        view.stream          = &rb.stream;

        if (fn != nullptr && *fn) {
            (*fn)(view);
        }

        // Compress outgoing rank partial buffers onto the wire/ring
        const size_t lat_elems = static_cast<size_t>(view.hit_row_count) * opts_.latent_dim;
        const size_t sh_elems  = static_cast<size_t>(M) * opts_.dim;
        if (lat_elems > 0u) {
            compress_f32_to_wire(rb.z_partial_f32.data(), lat_elems, opts_.latent_precision, rb.gather_latent_wire.data());
        }
        compress_f32_to_wire(rb.u_shared_f32.data(), sh_elems, opts_.shared_precision, rb.gather_shared_wire.data());

        if (opts_.transport_kind == TransportKind::HostPinnedRing && pinned_ring_ptr_ != nullptr) {
            const uint64_t per_rank_bytes =
                static_cast<uint64_t>(opts_.max_rows) * opts_.latent_dim * sizeof(float) * 2ull +
                static_cast<uint64_t>(opts_.max_rows) * opts_.dim * sizeof(float);
            const uint64_t lat_cap = static_cast<uint64_t>(opts_.max_rows) * opts_.latent_dim * sizeof(float);
            uint8_t* slot_base = pinned_ring_ptr_ + static_cast<uint64_t>(ring_slot_cursor_) * ring_slot_stride_ +
                                 static_cast<uint64_t>(rank_idx) * per_rank_bytes;
            const size_t lat_bytes = lat_elems * precision_elem_bytes(opts_.latent_precision);
            const size_t sh_bytes  = sh_elems * precision_elem_bytes(opts_.shared_precision);
            if (lat_bytes > 0u) {
                std::memcpy(slot_base + lat_cap, rb.gather_latent_wire.data(), lat_bytes);
            }
            if (sh_bytes > 0u) {
                std::memcpy(slot_base + 2ull * lat_cap, rb.gather_shared_wire.data(), sh_bytes);
            }
        } else if (opts_.transport_kind == TransportKind::NvlinkOrPcieP2P) {
            const size_t lat_bytes = lat_elems * precision_elem_bytes(opts_.latent_precision);
            const size_t sh_bytes  = sh_elems * precision_elem_bytes(opts_.shared_precision);
            if (lat_bytes > 0u) {
                std::memcpy(rb.p2p_peer_tx_slot.data(), rb.gather_latent_wire.data(), lat_bytes);
            }
            if (sh_bytes > 0u) {
                std::memcpy(rb.p2p_peer_tx_slot.data() + lat_bytes, rb.gather_shared_wire.data(), sh_bytes);
            }
        }

        if (pending_workers_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            std::lock_guard<std::mutex> dlk(mu_);
            done_cv_.notify_one();
        }
    }
}

void LatentEpTransport::build_routing_bitmap(
    uint32_t              M,
    uint32_t              top_k,
    const int32_t*        topk_ids,
    const uint8_t*        active_mask,
    uint32_t              moe_slot,
    const EpClusterPlan&  plan,
    uint32_t              world_size,
    std::vector<uint8_t>& out_packed_bitmap,
    std::vector<uint8_t>& out_row_masks
) {
    out_row_masks.assign(M, 0u);
    const size_t packed_bytes = (static_cast<size_t>(M) * world_size + 7u) / 8u;
    out_packed_bitmap.assign(packed_bytes, 0u);

    for (uint32_t r = 0u; r < M; ++r) {
        if (active_mask != nullptr && active_mask[r] == 0u) {
            continue;
        }
        uint8_t mask = 0u;
        const int32_t* ids_r = topk_ids + static_cast<size_t>(r) * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t eid = ids_r[k];
            if (eid >= 0) {
                const uint8_t owner = plan.owner_of(moe_slot, static_cast<uint32_t>(eid));
                if (owner < world_size) {
                    mask |= static_cast<uint8_t>(1u << owner);
                }
            }
        }
        out_row_masks[r] = mask;
        for (uint32_t p = 0u; p < world_size; ++p) {
            if ((mask & (1u << p)) != 0u) {
                const size_t bit_idx = static_cast<size_t>(r) * world_size + p;
                out_packed_bitmap[bit_idx >> 3] |= static_cast<uint8_t>(1u << (bit_idx & 7u));
            }
        }
    }
}

bool LatentEpTransport::query_routing_bitmap(
    const uint8_t* packed_bitmap,
    uint32_t       row,
    uint32_t       rank,
    uint32_t       world_size
) noexcept {
    if (packed_bitmap == nullptr || rank >= world_size) {
        return false;
    }
    const size_t bit_idx = static_cast<size_t>(row) * world_size + rank;
    return ((packed_bitmap[bit_idx >> 3] >> (bit_idx & 7u)) & 1u) != 0u;
}

bool LatentEpTransport::dispatch_and_reduce(
    uint32_t              M,
    const float*          z_in,
    const float*          x_shared,
    const uint8_t*        active_mask,
    const uint8_t*        row_rank_masks,
    uint32_t              bitmap_bytes,
    const RankWorkerFn&   worker_fn,
    float*                z_routed_out,
    float*                u_shared_out,
    EpTransportStepStats* out_stats,
    std::string*          err
) {
    if (!initialized_) {
        if (err) *err = "LatentEpTransport is not initialized";
        return false;
    }
    if (M > opts_.max_rows) {
        if (err) *err = "Batch rows M exceeds transport max_rows";
        return false;
    }
    if (M == 0u) {
        if (out_stats != nullptr) {
            *out_stats = EpTransportStepStats{};
            out_stats->per_rank_rows_dispatched.assign(opts_.world_size, 0ull);
        }
        return true;
    }

    const uint32_t W = opts_.world_size;
    const size_t lat_elem_b = precision_elem_bytes(opts_.latent_precision);
    const size_t sh_elem_b  = precision_elem_bytes(opts_.shared_precision);

    EpTransportStepStats stats{};
    stats.per_rank_rows_dispatched.assign(W, 0ull);

    // Fast path for single-GPU (`EP-1`): zero network/PCIe/host-ring transfers
    if (W == 1u) {
        RankBuffers& rb = *ranks_[0];
        rb.hit_rows.clear();
        for (uint32_t r = 0u; r < M; ++r) {
            if (active_mask != nullptr && active_mask[r] == 0u) continue;
            if ((row_rank_masks[r] & 1u) != 0u) {
                const uint32_t local_idx = static_cast<uint32_t>(rb.hit_rows.size());
                rb.hit_rows.push_back(r);
                std::copy_n(
                    z_in + static_cast<size_t>(r) * opts_.latent_dim,
                    opts_.latent_dim,
                    rb.z_in_unpacked.data() + static_cast<size_t>(local_idx) * opts_.latent_dim
                );
            }
        }
        std::fill_n(rb.z_partial_f32.data(), rb.hit_rows.size() * opts_.latent_dim, 0.0f);
        std::fill_n(rb.u_shared_f32.data(), static_cast<size_t>(M) * opts_.dim, 0.0f);

        RankDispatchView view{};
        view.rank            = 0u;
        view.M               = M;
        view.dim             = opts_.dim;
        view.latent_dim      = opts_.latent_dim;
        view.hit_rows        = rb.hit_rows.empty() ? nullptr : rb.hit_rows.data();
        view.hit_row_count   = static_cast<uint32_t>(rb.hit_rows.size());
        view.z_in_packed_f32 = rb.z_in_unpacked.data();
        view.x_shared_f32    = x_shared;
        view.active_mask     = active_mask;
        view.z_partial_out   = rb.z_partial_f32.data();
        view.u_shared_out    = rb.u_shared_f32.data();
        view.stream          = &rb.stream;

        if (worker_fn) {
            worker_fn(view);
        }

        std::fill_n(z_routed_out, static_cast<size_t>(M) * opts_.latent_dim, 0.0f);
        for (size_t i = 0; i < rb.hit_rows.size(); ++i) {
            const uint32_t r = rb.hit_rows[i];
            std::copy_n(
                rb.z_partial_f32.data() + i * opts_.latent_dim,
                opts_.latent_dim,
                z_routed_out + static_cast<size_t>(r) * opts_.latent_dim
            );
        }
        std::copy_n(rb.u_shared_f32.data(), static_cast<size_t>(M) * opts_.dim, u_shared_out);

        stats.per_rank_rows_dispatched[0] = rb.hit_rows.size();
        if (out_stats != nullptr) {
            *out_stats = std::move(stats);
        }
        return true;
    }

    // Multi-GPU (`EP-2` / `EP-4`):
    // 1. Compress ONLY hit rows `[H_p, latent_dim]` per rank `p` using compact routing bitmap!
    ring_slot_cursor_ = (ring_slot_cursor_ + 1u) & 1u;
    const uint64_t per_rank_ring_bytes =
        static_cast<uint64_t>(opts_.max_rows) * opts_.latent_dim * sizeof(float) * 2ull +
        static_cast<uint64_t>(opts_.max_rows) * opts_.dim * sizeof(float);

    uint32_t active_row_count = 0u;
    for (uint32_t r = 0u; r < M; ++r) {
        if (active_mask == nullptr || active_mask[r] != 0u) {
            ++active_row_count;
        }
    }

    for (uint32_t p = 0u; p < W; ++p) {
        RankBuffers& rb = *ranks_[p];
        rb.hit_rows.clear();
        for (uint32_t r = 0u; r < M; ++r) {
            if (active_mask != nullptr && active_mask[r] == 0u) continue;
            if ((row_rank_masks[r] & (1u << p)) != 0u) {
                rb.hit_rows.push_back(r);
            } else {
                ++stats.skipped_rank_row_transmissions;
            }
        }
        stats.per_rank_rows_dispatched[p] = rb.hit_rows.size();

        const uint32_t hp = static_cast<uint32_t>(rb.hit_rows.size());
        const size_t lat_row_bytes = static_cast<size_t>(opts_.latent_dim) * lat_elem_b;
        const size_t pkt_bytes     = static_cast<size_t>(hp) * lat_row_bytes;

        for (uint32_t i = 0u; i < hp; ++i) {
            const uint32_t r = rb.hit_rows[i];
            compress_f32_to_wire(
                z_in + static_cast<size_t>(r) * opts_.latent_dim,
                opts_.latent_dim,
                opts_.latent_precision,
                rb.scatter_wire.data() + static_cast<size_t>(i) * lat_row_bytes
            );
        }

        if (pkt_bytes > 0u) {
            if (opts_.transport_kind == TransportKind::HostPinnedRing && pinned_ring_ptr_ != nullptr) {
                uint8_t* slot_base = pinned_ring_ptr_ + static_cast<uint64_t>(ring_slot_cursor_) * ring_slot_stride_ +
                                     static_cast<uint64_t>(p) * per_rank_ring_bytes;
                std::memcpy(slot_base, rb.scatter_wire.data(), pkt_bytes);
                decompress_wire_to_f32(slot_base, static_cast<size_t>(hp) * opts_.latent_dim, opts_.latent_precision, rb.z_in_unpacked.data());
            } else if (opts_.transport_kind == TransportKind::NvlinkOrPcieP2P) {
                std::memcpy(rb.p2p_peer_rx_slot.data(), rb.scatter_wire.data(), pkt_bytes);
                decompress_wire_to_f32(rb.p2p_peer_rx_slot.data(), static_cast<size_t>(hp) * opts_.latent_dim, opts_.latent_precision, rb.z_in_unpacked.data());
            } else {
                decompress_wire_to_f32(rb.scatter_wire.data(), static_cast<size_t>(hp) * opts_.latent_dim, opts_.latent_precision, rb.z_in_unpacked.data());
            }
        }

        std::fill_n(rb.z_partial_f32.data(), static_cast<size_t>(hp) * opts_.latent_dim, 0.0f);
        std::fill_n(rb.u_shared_f32.data(), static_cast<size_t>(M) * opts_.dim, 0.0f);

        stats.bytes_transferred_scatter += pkt_bytes;
        stats.bytes_transferred_gather  += pkt_bytes;
        stats.bytes_transferred_shared  += static_cast<uint64_t>(active_row_count) * opts_.dim * sh_elem_b;
    }
    stats.bytes_transferred_bitmap = static_cast<uint64_t>(W) * bitmap_bytes;
    stats.bytes_transferred_latent =
        stats.bytes_transferred_scatter + stats.bytes_transferred_gather + stats.bytes_transferred_bitmap;

    // 2. Concurrent multi-rank dispatch
    {
        std::unique_lock<std::mutex> lk(mu_);
        active_fn_       = &worker_fn;
        active_M_        = M;
        active_x_shared_ = x_shared;
        active_mask_     = active_mask;
        pending_workers_.store(W, std::memory_order_release);
        ++epoch_;
        cv_.notify_all();
        done_cv_.wait(lk, [&]() { return pending_workers_.load(std::memory_order_acquire) == 0u; });
        active_fn_ = nullptr;
    }

    // 3. Strict deterministic ascending rank-order reduce (`rank 0 + rank 1 + ... + rank (W - 1)`)
    std::fill_n(z_routed_out, static_cast<size_t>(M) * opts_.latent_dim, 0.0f);
    std::fill_n(u_shared_out, static_cast<size_t>(M) * opts_.dim, 0.0f);

    const uint64_t lat_cap = static_cast<uint64_t>(opts_.max_rows) * opts_.latent_dim * sizeof(float);
    for (uint32_t p = 0u; p < W; ++p) {
        const RankBuffers& rb = *ranks_[p];
        const size_t hp       = rb.hit_rows.size();
        const size_t lat_row_bytes = static_cast<size_t>(opts_.latent_dim) * lat_elem_b;

        const uint8_t* lat_wire_ptr = rb.gather_latent_wire.data();
        const uint8_t* sh_wire_ptr  = rb.gather_shared_wire.data();

        if (opts_.transport_kind == TransportKind::HostPinnedRing && pinned_ring_ptr_ != nullptr) {
            const uint8_t* slot_base = pinned_ring_ptr_ + static_cast<uint64_t>(ring_slot_cursor_) * ring_slot_stride_ +
                                       static_cast<uint64_t>(p) * per_rank_ring_bytes;
            lat_wire_ptr = slot_base + lat_cap;
            sh_wire_ptr  = slot_base + 2ull * lat_cap;
        } else if (opts_.transport_kind == TransportKind::NvlinkOrPcieP2P) {
            const size_t lat_bytes = hp * lat_row_bytes;
            lat_wire_ptr = rb.p2p_peer_tx_slot.data();
            sh_wire_ptr  = rb.p2p_peer_tx_slot.data() + lat_bytes;
        }

        for (size_t i = 0u; i < hp; ++i) {
            const uint32_t r = rb.hit_rows[i];
            accum_wire_to_f32(
                lat_wire_ptr + i * lat_row_bytes,
                opts_.latent_dim,
                opts_.latent_precision,
                z_routed_out + static_cast<size_t>(r) * opts_.latent_dim
            );
        }

        const size_t sh_row_bytes = static_cast<size_t>(opts_.dim) * sh_elem_b;
        for (uint32_t r = 0u; r < M; ++r) {
            if (active_mask != nullptr && active_mask[r] == 0u) continue;
            accum_wire_to_f32(
                sh_wire_ptr + static_cast<size_t>(r) * sh_row_bytes,
                opts_.dim,
                opts_.shared_precision,
                u_shared_out + static_cast<size_t>(r) * opts_.dim
            );
        }
    }

    if (out_stats != nullptr) {
        *out_stats = std::move(stats);
    }
    return true;
}

// -----------------------------------------------------------------------------
// 3. `EpShortcutMoEExecutor`
