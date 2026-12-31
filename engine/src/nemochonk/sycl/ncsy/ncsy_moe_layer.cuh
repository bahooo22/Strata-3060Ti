// ncsy: ncsy_moe_layer.cuh - part 01 of the ncsy_moe split. Engine::stage_slots, moe_early_start/finish, moe_layer
// ncsy_moe.cpp - the routed-expert layer: grouped prefill GEMMs and the batched / early-routed decode paths,
// with 4-tier expert residency (VRAM / pinned RAM / pageable RAM / pack file), dynamic VRAM promotion, and
// concurrent AVX2 CPU miss compute overlapped with GPU mixer + shared expert + VRAM-resident experts.
#include "ncsy_engine.hpp"

#include <algorithm>
#include <cstring>

namespace ncsy {

#define GEMV_T2(tn, X, Y, M)                                                                    \
    do {                                                                                        \
        const Tensor& _t = T(tn);                                                               \
        if (_t.fwht) fwht128(q, X, static_cast<size_t>(M) * (_t.cols / 128));                   \
        mm(_t.code, _t.dev, _t.rows, _t.cols, X, Y, M);                                         \
    } while (0)

// Copy the slabs of `slots` (pair: scratch slot index, expert entry) from Tier 1/2/3 into VRAM scratch on qc.
void Engine::stage_slots(const std::vector<std::pair<int, const ExpertEntry*>>& slots, int, sycl::event* done) {
    if (slots.empty()) return;
    const double t0 = now_s();
    // Tier 1 (pinned RAM): direct DMA to VRAM when already in device layout; otherwise stage/transpose into pin[] first
    std::vector<int> non_pin;
    for (int i = 0; i < static_cast<int>(slots.size()); ++i) {
        const int idx = static_cast<int>(slots[i].second - ents.data());
        const bool direct = exp_host[idx] != nullptr && (!is_gguf || exp_host_soa);
        if (!direct) non_pin.push_back(i);
    }
    if (!non_pin.empty()) {
        pool->run(static_cast<int>(non_pin.size()), [&](int c) {
            const auto& s = slots[non_pin[c]];
            const int idx = static_cast<int>(s.second - ents.data());
            if (is_gguf) {
                gguf_stage_expert_host(idx, pin[s.first]);
            } else {
                const uint8_t* src = exp_page[idx] ? exp_page[idx] : (sec4 + s.second->body_off);
                std::memcpy(pin[s.first], src, s.second->body_bytes);
            }
        });
    }
    static const bool fake = std::getenv("NCSY_FAKE_STAGE") != nullptr;
    for (const auto& s : slots) {
        const int idx = static_cast<int>(s.second - ents.data());
        const bool direct = exp_host[idx] != nullptr && (!is_gguf || exp_host_soa);
        const uint8_t* src = direct ? exp_host[idx] : pin[s.first];
        const size_t bb = is_gguf ? static_cast<size_t>(layer_gpu_bytes[static_cast<size_t>(idx / 512)]) : static_cast<size_t>(s.second->body_bytes);
        if (!fake) *done = qc.memcpy(scratch[s.first], src, bb);
        if (exp_host[idx] || exp_page[idx]) ++n_ram_hit;
        else ++n_disk_hit;
    }
    if (fake) *done = qc.ext_oneapi_submit_barrier();
    if (o.prof) { prof.t["stage_host"] += now_s() - t0; prof.n["stage_host"] += 1; }
}

// Early ShortcutMoE phase 1 (called BEFORE mixer in run_block when Tn=1..8 && cpu_moe_on):
// Routes from pre-mixer xsc and initiates async D2H of idx + zin with ZERO q.wait() so GPU immediately runs mixer!
void Engine::moe_early_start(int lid, int Tn) {
    const std::string pf = "layers." + std::to_string(lid) + ".";
    int slot = 0;
    for (size_t i = 0; i < moe_lids.size(); ++i) if (moe_lids[i] == lid) slot = static_cast<int>(i);
    const double t0 = now_s();
    route_moe(pf, xsc, Tn);
    { const Tensor& t = T(pf + "routed_expert_down_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xsc, zin, Tn); }
    // Issue #12329: always copy zin_h when Tn == 1 OR Tn >= 7 with non-resident experts so overflow CPU fallback
    // never reads stale zin_h, and retain both D2H events so moe_early_finish synchronizes both transfers.
    if (Tn == 1 || (Tn >= 7 && n_resident < static_cast<int>(ents.size()))) {
        early_moe.ev_idx = q.memcpy(idx_h, idx_d, static_cast<size_t>(Tn) * 10 * sizeof(int32_t));
        early_moe.ev_route = q.memcpy(zin_h, zin, static_cast<size_t>(Tn) * 768 * sizeof(float));
        early_moe.has_ev_idx = true;
    } else {
        early_moe.ev_route = q.memcpy(idx_h, idx_d, static_cast<size_t>(Tn) * 10 * sizeof(int32_t));
        early_moe.has_ev_idx = false;
    }
    early_moe.active = true;
    early_moe.slot = slot;
    early_moe.Tn = Tn;
    tick("moe_route", t0);
}

// Early ShortcutMoE phase 2 (called AFTER mixer & ffn_norm in run_block for Tn=1..8):
// Enqueues shared expert FIRST, waits ONLY on pre-mixer ev_route (zero GPU drain!).
// - Tn==1: offloads Tier 2/3 misses to concurrent AVX2 CpuMoePool in parallel with GPU mixer + shared + Tier 0/1!
// - Tn=2..8: immediately starts deduplicated qc PCIe DMA staging into 2-bank ping-pong scratch[] RIGHT AFTER ev_route
//   so cold slabs transfer 100% in parallel with GPU mixer + shared + Tier 0/1 W1, with ZERO q.wait()!
void Engine::moe_early_finish(int lid, int Tn) {
    const std::string pf = "layers." + std::to_string(lid) + ".";
    EarlyMoeState& em = early_moe;
    em.active = false;
    const int slot = em.slot;
    const int ntot = Tn * 10;
    double t0 = now_s();

    // Enqueue shared expert BEFORE waiting on ev_route so GPU queue stays completely full!
    GEMV_T2(pf + "shared_experts.w1.weight", xb, hbuf, Tn);
    relu2(q, hbuf, static_cast<size_t>(Tn) * T(pf + "shared_experts.w1.weight").rows);
    GEMV_T2(pf + "shared_experts.w2.weight", hbuf, us, Tn);

    // Wait ONLY for the pre-mixer route + D2H copies (GPU is busy executing mixer + shared_expert right now!)
    if (em.has_ev_idx) em.ev_idx.wait();
    em.ev_route.wait();

    // Acquire a 4-slot pinned host ring slot (4 layers old -> already completed on GPU)
    const int vslot = vring_idx;
    vring_idx = (vring_idx + 1) % kVring;
    if (vring_used[vslot]) vring_ev[vslot].wait();

    int ord_gpu[80], cpu_p[CpuMoePool::MAX_JOBS], ord_ovf[80];
    int ngpu = 0, nm_cpu = 0, novf = 0;
    bool need_rot1[8] = {};
    // For Tn==1: AVX2 CPU miss compute hides latency behind GPU mixer+shared+Tier0/1.
    // For Tn>=2: deduplicated qc PCIe DMA into ping-pong scratch[] + GPU gemv_multi_batch is ~3x faster than CPU!
#ifdef _WIN32
    static const int stage_pinned = std::getenv("NCSY_STAGE_PINNED") ? std::atoi(std::getenv("NCSY_STAGE_PINNED")) : 0;
#else
    static const int stage_pinned = std::getenv("NCSY_STAGE_PINNED") ? std::atoi(std::getenv("NCSY_STAGE_PINNED")) : 1;
#endif
    const int eff_stage_pinned = (is_gguf && !exp_host_soa) ? 1 : stage_pinned;
    const int cpu_cap = (Tn == 1) ? 10 : 0;
    for (int p = 0; p < ntot; ++p) {
        const int eid = idx_h[p];
        if (eid < 0 || eid >= 512) {
            throw std::runtime_error("invalid routed expert id " + std::to_string(eid) + " at layer " + std::to_string(lid));
        }
        const int ei = slot * 512 + eid;
        if (exp_dev[ei]) {
            ord_gpu[ngpu++] = p;
            touch_vram_expert(ei);
            ++n_hit;
        } else if (exp_host[ei] && !eff_stage_pinned) {
            // Tier 1 (Pinned RAM): read directly by GPU over PCIe (zero staging copy!)
            ord_gpu[ngpu++] = p;
            record_miss_expert(ei);
            ++n_miss;
            ++n_ram_hit;
        } else if (exp_host[ei] && eff_stage_pinned) {
            // Tier 1 staged via qc.memcpy() DMA into 2-bank ping-pong scratch[] (or CPU AVX2 on Tn==1)
            record_miss_expert(ei);
            ++n_miss;
            if (Tn == 1 && eff_stage_pinned == 1 && nm_cpu < cpu_cap) {
                cpu_p[nm_cpu++] = p;
                const ExpertEntry& e = ents[ei];
                if (!is_gguf && (e.flags & 1) && e.w1_code != C_MXFP4) need_rot1[p / 10] = true;
            } else if (Tn >= 2 && novf < kScratch) {
                ord_ovf[novf++] = p;
            } else if (!is_gguf || exp_host_soa) {
                ord_gpu[ngpu++] = p;
                ++n_ram_hit;
            } else if (nm_cpu < CpuMoePool::MAX_JOBS) {
                cpu_p[nm_cpu++] = p;
            } else {
                ord_ovf[novf++] = p;
            }
        } else {
            // Tier 2 (Pageable RAM) / Tier 3 (Pack file)
            record_miss_expert(ei);
            ++n_miss;
            if (nm_cpu < cpu_cap || (novf >= kScratch && nm_cpu < CpuMoePool::MAX_JOBS)) {
                cpu_p[nm_cpu++] = p;
                const ExpertEntry& e = ents[ei];
                if (!is_gguf && (e.flags & 1) && e.w1_code != C_MXFP4) need_rot1[p / 10] = true;
            } else {
                ord_ovf[novf++] = p;
            }
        }
    }

    // Kick off CPU miss compute NOW so it runs completely in parallel with GPU mixer + shared + Tier 0/1 experts!
    if (nm_cpu > 0) {
        for (int t = 0; t < Tn; ++t) {
            if (need_rot1[t]) {
                std::memcpy(em.z_rot[t], zin_h + static_cast<size_t>(t) * 768, 768 * sizeof(float));
                cpu_fwht128_buf(em.z_rot[t], 6);
            }
        }
        float* eo_cpu = eo_cpu_ring_h[vslot];
        for (int m = 0; m < nm_cpu; ++m) {
            const int p = cpu_p[m];
            const int t = p / 10;
            const int ei = slot * 512 + idx_h[p];
            const ExpertEntry& e = ents[ei];
            int tier = 3;
            const uint8_t* ptr = expert_host_ptr(ei, &tier);
            if (tier <= 2) ++n_ram_hit;
            else ++n_disk_hit;
            CpuMoeJob& job = em.jobs[m];
            if (is_gguf && tier == 3) {
                gguf_split_ptrs(ei, job.slab, job.w2_ptr);
            } else {
                job.slab = ptr;
                job.w2_ptr = nullptr;
            }
            job.w2_off = e.w2_off;
            job.w1_code = e.w1_code;
            job.w2_code = e.w2_code;
            job.rot1 = is_gguf ? 0 : (((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0);
            job.rot2 = is_gguf ? 0 : (((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0);
            job.x_raw = zin_h + static_cast<size_t>(t) * 768;
            job.x_rot = em.z_rot[t];
            job.out = eo_cpu + static_cast<size_t>(m) * 768;
        }
        n_cpu_jobs += nm_cpu;
        cpu_moe->submit(em.jobs, nm_cpu);
    }

    if (Tn == 1) {
        // Fast T=1 decode path: Tier 0+1 in one launch using pinned ring slot
        if (ngpu > 0) {
            MultiItem* ih = items_ring_h[vslot];
            if (is_gguf) {
                const int c1 = layer_w1_code[static_cast<size_t>(slot)];
                const int c2 = layer_w2_code[static_cast<size_t>(slot)];
                const uint32_t w2o = layer_w2_off[static_cast<size_t>(slot)];
                for (int k = 0; k < ngpu; ++k) {
                    const int j = ord_gpu[k];
                    const int ei = slot * 512 + idx_h[j];
                    const uint8_t* slab = exp_dev[ei] ? exp_dev[ei] : exp_host[ei];
                    if (!slab) throw std::runtime_error("null expert slab on GPU dispatch (ei=" + std::to_string(ei) + ")");
                    ih[k] = MultiItem{slab, zin, h10 + k * 4096, c1, 0};
                    ih[10 + k] = MultiItem{slab + w2o, h10 + k * 4096, eo + static_cast<size_t>(j) * 768, c2, 0};
                }
                sycl::event ev_it1 = q.memcpy(items_d, ih, static_cast<size_t>(ngpu) * sizeof(MultiItem));
                sycl::event ev_it2 = q.memcpy(items_d + 10, ih + 10, static_cast<size_t>(ngpu) * sizeof(MultiItem));
                q.ext_oneapi_submit_barrier({ev_it1, ev_it2});
                iq_quant_x(q, zin, 1, 768, iq_qraw, nullptr, nullptr);
                iq_esimd_moe_multi(q, c1, items_d, ngpu, 4096, 768, iq_qraw, true, iq_tbl);
                iq_relu2_quant_x(q, h10, ngpu, 4096, iq_qraw, nullptr, nullptr);
                iq_esimd_moe_multi(q, c2, items_d + 10, ngpu, 768, 4096, iq_qraw, false, iq_tbl);
            } else {
                uint32_t m1 = 0, m2 = 0;
                for (int k = 0; k < ngpu; ++k) {
                    const int j = ord_gpu[k];
                    const int ei = slot * 512 + idx_h[j];
                    const ExpertEntry& e = ents[ei];
                    const uint8_t* slab = exp_dev[ei] ? exp_dev[ei] : exp_host[ei];
                    if (!slab) throw std::runtime_error("null expert slab on GPU dispatch (ei=" + std::to_string(ei) + ")");
                    if ((e.flags & 1) && e.w1_code != C_MXFP4) m1 |= 1u << k;
                    if ((e.flags & 2) && e.w2_code != C_MXFP4) m2 |= 1u << k;
                    ih[k] = MultiItem{slab, xin10 + k * 768, h10 + k * 4096, e.w1_code, 0};
                    ih[10 + k] = MultiItem{slab + e.w2_off, h10 + k * 4096, eo + static_cast<size_t>(j) * 768, e.w2_code, 0};
                }
                sycl::event ev_it1 = q.memcpy(items_d, ih, static_cast<size_t>(ngpu) * sizeof(MultiItem));
                sycl::event ev_it2 = q.memcpy(items_d + 10, ih + 10, static_cast<size_t>(ngpu) * sizeof(MultiItem));
                q.ext_oneapi_submit_barrier({ev_it1, ev_it2});
                replicate_row(q, zin, xin10, ngpu, 768);
                fwht128(q, xin10, static_cast<size_t>(ngpu) * 6, m1, 6);
                gemv_multi(q, items_d, ngpu, 4096, 768, e8p);
                relu2(q, h10, static_cast<size_t>(ngpu) * 4096);
                fwht128(q, h10, static_cast<size_t>(ngpu) * 32, m2, 32);
                gemv_multi(q, items_d + 10, ngpu, 768, 4096, e8p);
            }
        }
    } else if (ngpu > 0 || novf > 0) {
        // Deduplicated T=2..8 verify path: Tier 0+1 on GPU (+ rare >32 overflow via 2-bank ping-pong scratch, ZERO q.wait()!)
        BatchMultiItem* bh = bitems_ring_h[vslot];
        uint8_t* f1h = rf1_ring_h[vslot];
        uint8_t* f2h = rf2_ring_h[vslot];
        std::memset(f1h, 0, static_cast<size_t>(ntot));
        std::memset(f2h, 0, static_cast<size_t>(ntot));

        const int gg_c1 = is_gguf ? layer_w1_code[static_cast<size_t>(slot)] : 0;
        const int gg_c2 = is_gguf ? layer_w2_code[static_cast<size_t>(slot)] : 0;
        const uint32_t gg_w2o = is_gguf ? layer_w2_off[static_cast<size_t>(slot)] : 0u;
        int seen_ei[80], nu_gpu = 0, nu_ovf = 0;
        auto append_item = [&](int base_off, int& nu, int ei, const uint8_t* slab, int p) {
            const ExpertEntry& e = ents[ei];
            const float* xp1 = is_gguf ? (zin + static_cast<size_t>(p / 10) * 768) : (xin10 + static_cast<size_t>(p) * 768);
            f1h[p] = is_gguf ? 0 : (((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0);
            f2h[p] = is_gguf ? 0 : (((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0);
            for (int u = 0; u < nu; ++u) {
                if (seen_ei[base_off + u] == ei && bh[base_off + u].cnt < 4) {
                    const int c = bh[base_off + u].cnt;
                    bh[base_off + u].x[c] = xp1;
                    bh[base_off + u].y[c] = h10 + static_cast<size_t>(p) * 4096;
                    bh[base_off + u].cnt = c + 1;
                    bh[ntot + base_off + u].x[c] = h10 + static_cast<size_t>(p) * 4096;
                    bh[ntot + base_off + u].y[c] = eo + static_cast<size_t>(p) * 768;
                    bh[ntot + base_off + u].cnt = c + 1;
                    return;
                }
            }
            const int idx_u = base_off + nu;
            seen_ei[idx_u] = ei;
            BatchMultiItem m1{};
            m1.W = slab;
            m1.x[0] = xp1;
            m1.y[0] = h10 + static_cast<size_t>(p) * 4096;
            m1.code = is_gguf ? gg_c1 : e.w1_code;
            m1.cnt = 1;
            bh[idx_u] = m1;
            BatchMultiItem m2{};
            m2.W = slab + (is_gguf ? gg_w2o : e.w2_off);
            m2.x[0] = h10 + static_cast<size_t>(p) * 4096;
            m2.y[0] = eo + static_cast<size_t>(p) * 768;
            m2.code = is_gguf ? gg_c2 : e.w2_code;
            m2.cnt = 1;
            bh[ntot + idx_u] = m2;
            ++nu;
        };

        for (int k = 0; k < ngpu; ++k) {
            const int p = ord_gpu[k];
            const int ei = slot * 512 + idx_h[p];
            const uint8_t* slab = exp_dev[ei] ? exp_dev[ei] : exp_host[ei];
            if (!slab) throw std::runtime_error("null expert slab on batch GPU dispatch (ei=" + std::to_string(ei) + ")");
            append_item(0, nu_gpu, ei, slab, p);
        }

        std::vector<std::pair<int, const ExpertEntry*>> st;
        int bank = -1;
        bool use_both_banks = false;
        if (novf > 0) {
            int sl_map[80];
            int n_unique_ovf = 0;
            for (int c = 0; c < novf; ++c) {
                const int ei = slot * 512 + idx_h[ord_ovf[c]];
                int found = -1;
                for (int k = 0; k < n_unique_ovf; ++k) if (st[k].second == &ents[ei]) { found = k; break; }
                if (found >= 0) sl_map[c] = found;
                else {
                    sl_map[c] = n_unique_ovf;
                    st.push_back({n_unique_ovf, &ents[ei]});
                    ++n_unique_ovf;
                }
            }
            n_staged += n_unique_ovf;
            if (n_unique_ovf <= 32) {
                bank = vbank_idx;
                vbank_idx ^= 1;
                if (vbank_used[bank]) vbank_ev[bank].wait();
                for (auto& pr : st) pr.first += bank * 32;
                for (int c = 0; c < novf; ++c) {
                    const int p = ord_ovf[c];
                    const int ei = slot * 512 + idx_h[p];
                    append_item(nu_gpu, nu_ovf, ei, scratch[bank * 32 + sl_map[c]], p);
                }
            } else {
                use_both_banks = true;
                if (vbank_used[0]) vbank_ev[0].wait();
                if (vbank_used[1]) vbank_ev[1].wait();
                for (int c = 0; c < novf; ++c) {
                    const int p = ord_ovf[c];
                    const int ei = slot * 512 + idx_h[p];
                    append_item(nu_gpu, nu_ovf, ei, scratch[sl_map[c]], p);
                }
            }
        }

        const int nu_tot = nu_gpu + nu_ovf;
        sycl::event ev_bt1 = q.memcpy(bitems_d, bh, static_cast<size_t>(nu_tot) * sizeof(BatchMultiItem));
        sycl::event ev_bt2 = q.memcpy(bitems_d + ntot, bh + ntot, static_cast<size_t>(nu_tot) * sizeof(BatchMultiItem));
        q.ext_oneapi_submit_barrier({ev_bt1, ev_bt2});
        if (is_gguf) {
            iq_quant_x(q, zin, Tn, 768, iq_qraw, nullptr, nullptr);
            if (nu_gpu > 0) iq_esimd_moe_batch(q, gg_c1, bitems_d, nu_gpu, nullptr, 4096, 768, zin, iq_qraw, iq_tbl);
            if (nu_ovf > 0) {
                sycl::event ev_st;
                stage_slots(st, 0, &ev_st);
                q.ext_oneapi_submit_barrier({ev_st});
                iq_esimd_moe_batch(q, gg_c1, bitems_d + nu_gpu, nu_ovf, nullptr, 4096, 768, zin, iq_qraw, iq_tbl);
            }
            iq_relu2_quant_x(q, h10, ntot, 4096, iq_qraw, nullptr, nullptr);
            iq_esimd_moe_batch(q, gg_c2, bitems_d + ntot, nu_tot, nullptr, 768, 4096, h10, iq_qraw, iq_tbl);
        } else {
            q.memcpy(rf1_d, f1h, static_cast<size_t>(ntot));
            q.memcpy(rf2_d, f2h, static_cast<size_t>(ntot));
            fwht128_verify_in(q, zin, xin10, Tn, rf1_d);
            if (nu_gpu > 0) gemv_multi_batch(q, bitems_d, nu_gpu, nullptr, 4096, 768, e8p);
            if (nu_ovf > 0) {
                sycl::event ev_st;
                stage_slots(st, 0, &ev_st);
                q.ext_oneapi_submit_barrier({ev_st});
                gemv_multi_batch(q, bitems_d + nu_gpu, nu_ovf, nullptr, 4096, 768, e8p);
            }
            fwht128_flagged_src<true>(q, h10, 4096, h10, ntot, 32, rf2_d);
            gemv_multi_batch(q, bitems_d + ntot, nu_tot, nullptr, 768, 4096, e8p);
        }
        if (nu_ovf > 0) {
            sycl::event ev_done = q.ext_oneapi_submit_barrier();
            if (use_both_banks) {
                vbank_ev[0] = vbank_ev[1] = ev_done;
                vbank_used[0] = vbank_used[1] = true;
            } else {
                vbank_ev[bank] = ev_done;
                vbank_used[bank] = true;
            }
        }
    }

    // Join concurrent CPU miss workers and upload only their tiny 768-float output vectors (3 KB each)
    if (nm_cpu > 0) {
        cpu_moe->wait();
        const float* eo_cpu = eo_cpu_ring_h[vslot];
        for (int m = 0; m < nm_cpu; ++m) {
            q.memcpy(eo + static_cast<size_t>(cpu_p[m]) * 768, eo_cpu + static_cast<size_t>(m) * 768, 768 * sizeof(float));
        }
    }
    vring_ev[vslot] = q.ext_oneapi_submit_barrier();
    vring_used[vslot] = true;
    tick("moe_experts", t0);

    t0 = now_s();
    const float* rnw = has(pf + "routed_expert_norm.weight") ? reinterpret_cast<const float*>(T(pf + "routed_expert_norm.weight").dev) : nullptr;
    const Tensor& tup = T(pf + "routed_expert_up_proj.weight");
    if (xe2.norm3_on && is_xe2_iq(tup.code) && Tn > 1) {
        moe_combine(q, eo, wts, zr, Tn);
        xe2.norm3_rms_q8k(q, zr, rnw, nullptr, Tn, 768, 1e-5f);
        xe2.iq_gemm_prequant(q, tup.code, tup.dev, ur, Tn, tup.rows, tup.cols);
    } else {
        if (Tn == 1) moe_combine_rms1(q, eo, wts, zr, rnw, zn, 1e-5f);
        else { moe_combine(q, eo, wts, zr, Tn); rms_rows(q, zr, rnw, zn, Tn, 768, 1e-5f); }
        mm(tup.code, tup.dev, tup.rows, tup.cols, zn, ur, Tn);
    }
    add_out(q, uf, ur, us, static_cast<size_t>(Tn) * D);
    tick("moe_shared", t0);
}

void Engine::moe_layer(int lid, int Tn) {
    static const bool simple = std::getenv("NCSY_SIMPLE_MOE") != nullptr;
    if (simple) { moe_layer_simple(lid, Tn); return; }
    // xa = routed-expert input (shortcut reader on the pre-mixer state), xb = shared-expert input
    const std::string pf = "layers." + std::to_string(lid) + ".";
    int slot = 0;
    for (size_t i = 0; i < moe_lids.size(); ++i) if (moe_lids[i] == lid) slot = static_cast<int>(i);
    double t0 = now_s();
    const bool dasync = Tn == 1 && uniform_flags && async_ok;
    const bool vasync = (Tn >= 2 && Tn <= 8) && uniform_flags && async_ok;
    const bool early_pf = pf_early_active;
    pf_early_active = false;

    auto shared_expert = [&]() {
        GEMV_T2(pf + "shared_experts.w1.weight", xb, hbuf, Tn);
        relu2(q, hbuf, static_cast<size_t>(Tn) * T(pf + "shared_experts.w1.weight").rows);
        GEMV_T2(pf + "shared_experts.w2.weight", hbuf, us, Tn);
    };
    bool shared_done = false;

    if (early_pf) {
        // Early-routed prefill: enqueue shared_expert FIRST so GPU stays 100% busy executing mixer+shared while we wait ONLY on pre-mixer ev_pf_route!
        shared_expert();
        shared_done = true;
        ev_pf_route.wait();
    } else {
        route_moe(pf, xa, Tn);
        { const Tensor& t = T(pf + "routed_expert_down_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, zin, Tn); }
        if (!dasync && !vasync) q.memcpy(idx_h, idx_d, static_cast<size_t>(Tn) * 10 * sizeof(int32_t)).wait();
        tick("moe_route", t0);
    }
    t0 = now_s();

    if (dasync) {
        moe_prep_items(q, idx_d, ed_d + static_cast<size_t>(slot) * 512, items_d, xin10, h10, eo, f1_d, f2_d, cnt_d);
        static const int abl = std::getenv("NCSY_ABL") ? std::atoi(std::getenv("NCSY_ABL")) : 0;
        if (is_gguf) {
            const int c1 = layer_w1_code[static_cast<size_t>(slot)];
            const int c2 = layer_w2_code[static_cast<size_t>(slot)];
            iq_quant_x(q, zin, 1, 768, iq_qraw, nullptr, nullptr);
            if (!(abl & 1)) iq_esimd_moe_multi(q, c1, items_d, 10, 4096, 768, iq_qraw, true, iq_tbl);
            if (!(abl & 4)) shared_expert();
            shared_done = true;
            iq_relu2_quant_x(q, h10, 10, 4096, iq_qraw, nullptr, nullptr);
            if (!(abl & 2)) iq_esimd_moe_multi(q, c2, items_d + 10, 10, 768, 4096, iq_qraw, false, iq_tbl);
        } else {
            fwht128_flagged_src<false>(q, zin, 0, xin10, 10, 6, f1_d);  // replicate z to the 10 rows + rotate
            if (!(abl & 1)) gemv_multi(q, items_d, 10, 4096, 768, e8p);
            if (!(abl & 4)) shared_expert();
            shared_done = true;
            fwht128_flagged_src<true>(q, h10, 4096, h10, 10, 32, f2_d);  // relu2 + rotate, in place
            if (!(abl & 2)) gemv_multi(q, items_d + 10, 10, 768, 4096, e8p);
        }
    } else if (vasync) {
        // ---- zero-sync deduplicated lossless batched verify MoE (T=2..8, 100% VRAM + Pinned RAM, bit-exact to T=1!) ----
        const int ntot = Tn * 10;
        if (is_gguf) {
            const int c1 = layer_w1_code[static_cast<size_t>(slot)];
            const int c2 = layer_w2_code[static_cast<size_t>(slot)];
            moe_prep_items_dedup(q, idx_d, ed_d + static_cast<size_t>(slot) * 512, bitems_d, bitems_d + ntot, d_nuniq, zin, h10, eo, f1_d, f2_d, cnt_d, Tn, true);
            iq_quant_x(q, zin, Tn, 768, iq_qraw, nullptr, nullptr);
            iq_esimd_moe_batch(q, c1, bitems_d, ntot, d_nuniq, 4096, 768, zin, iq_qraw, iq_tbl);
            shared_expert();
            shared_done = true;
            iq_relu2_quant_x(q, h10, ntot, 4096, iq_qraw, nullptr, nullptr);
            iq_esimd_moe_batch(q, c2, bitems_d + ntot, ntot, d_nuniq, 768, 4096, h10, iq_qraw, iq_tbl);
        } else {
            moe_prep_items_dedup(q, idx_d, ed_d + static_cast<size_t>(slot) * 512, bitems_d, bitems_d + ntot, d_nuniq, xin10, h10, eo, f1_d, f2_d, cnt_d, Tn);
            fwht128_verify_in(q, zin, xin10, Tn, f1_d);
            gemv_multi_batch(q, bitems_d, ntot, d_nuniq, 4096, 768, e8p);
            shared_expert();
            shared_done = true;
            fwht128_flagged_src<true>(q, h10, 4096, h10, ntot, 32, f2_d);
            gemv_multi_batch(q, bitems_d + ntot, ntot, d_nuniq, 768, 4096, e8p);
        }
    } else if (Tn >= 2 && Tn <= 8 && uniform_flags) {
        // ---- deduplicated lossless verify MoE fallback (NCSY_CPU_MOE=0): 4-slot pinned ring + 2-bank ping-pong scratch, ZERO q.wait()! ----
        const int ntot = Tn * 10;
        const int vslot = vring_idx;
        vring_idx = (vring_idx + 1) % kVring;
        if (vring_used[vslot]) vring_ev[vslot].wait();
        BatchMultiItem* bh = bitems_ring_h[vslot];
        uint8_t* f1h = rf1_ring_h[vslot];
        uint8_t* f2h = rf2_ring_h[vslot];

        int ord_gpu[80], ord_cold[80], ngpu = 0, ncold = 0;
        for (int p = 0; p < ntot; ++p) {
            const int ei = slot * 512 + idx_h[p];
            if (exp_dev[ei]) {
                ord_gpu[ngpu++] = p;
                touch_vram_expert(ei);
                ++n_hit;
            } else if (exp_host[ei] && (!is_gguf || exp_host_soa)) {
                ord_gpu[ngpu++] = p;
                record_miss_expert(ei);
                ++n_miss;
                ++n_ram_hit;
            } else {
                ord_cold[ncold++] = p;
                record_miss_expert(ei);
                ++n_miss;
            }
        }
        std::vector<std::pair<int, const ExpertEntry*>> st;
        int sl_map[80];
        int n_unique_cold = 0;
        for (int c = 0; c < ncold; ++c) {
            const int ei = slot * 512 + idx_h[ord_cold[c]];
            int found = -1;
            for (int k = 0; k < n_unique_cold; ++k) if (st[k].second == &ents[ei]) { found = k; break; }
            if (found >= 0) sl_map[c] = found;
            else {
                sl_map[c] = n_unique_cold;
                st.push_back({n_unique_cold, &ents[ei]});
                ++n_unique_cold;
            }
        }
        int bank = -1;
        bool use_both_banks = false;
        if (n_unique_cold > 0) {
            if (n_unique_cold <= 32) {
                bank = vbank_idx;
                vbank_idx ^= 1;
                if (vbank_used[bank]) vbank_ev[bank].wait();
                for (auto& pr : st) pr.first += bank * 32;
            } else {
                use_both_banks = true;
                if (vbank_used[0]) vbank_ev[0].wait();
                if (vbank_used[1]) vbank_ev[1].wait();
            }
        }
        for (int p = 0; p < ntot; ++p) {
            const ExpertEntry& e = ents[slot * 512 + idx_h[p]];
            f1h[p] = is_gguf ? 0 : (((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0);
            f2h[p] = is_gguf ? 0 : (((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0);
        }

        const int gg_c1 = is_gguf ? layer_w1_code[static_cast<size_t>(slot)] : 0;
        const int gg_c2 = is_gguf ? layer_w2_code[static_cast<size_t>(slot)] : 0;
        const uint32_t gg_w2o = is_gguf ? layer_w2_off[static_cast<size_t>(slot)] : 0u;
        int seen_ei[80], nu_gpu = 0, nu_cold = 0;
        auto append_item = [&](int base_off, int& nu, int ei, const uint8_t* slab, int p) {
            const ExpertEntry& e = ents[ei];
            const float* xp1 = is_gguf ? (zin + static_cast<size_t>(p / 10) * 768) : (xin10 + static_cast<size_t>(p) * 768);
            for (int u = 0; u < nu; ++u) {
                if (seen_ei[base_off + u] == ei && bh[base_off + u].cnt < 4) {
                    const int c = bh[base_off + u].cnt;
                    bh[base_off + u].x[c] = xp1;
                    bh[base_off + u].y[c] = h10 + static_cast<size_t>(p) * 4096;
                    bh[base_off + u].cnt = c + 1;
                    bh[ntot + base_off + u].x[c] = h10 + static_cast<size_t>(p) * 4096;
                    bh[ntot + base_off + u].y[c] = eo + static_cast<size_t>(p) * 768;
                    bh[ntot + base_off + u].cnt = c + 1;
                    return;
                }
            }
            const int idx_u = base_off + nu;
            seen_ei[idx_u] = ei;
            BatchMultiItem m1{};
            m1.W = slab;
            m1.x[0] = xp1;
            m1.y[0] = h10 + static_cast<size_t>(p) * 4096;
            m1.code = is_gguf ? gg_c1 : e.w1_code;
            m1.cnt = 1;
            bh[idx_u] = m1;
            BatchMultiItem m2{};
            m2.W = slab + (is_gguf ? gg_w2o : e.w2_off);
            m2.x[0] = h10 + static_cast<size_t>(p) * 4096;
            m2.y[0] = eo + static_cast<size_t>(p) * 768;
            m2.code = is_gguf ? gg_c2 : e.w2_code;
            m2.cnt = 1;
            bh[ntot + idx_u] = m2;
            ++nu;
        };
        for (int k = 0; k < ngpu; ++k) {
            const int p = ord_gpu[k];
            const int ei = slot * 512 + idx_h[p];
            const uint8_t* slab = exp_dev[ei] ? exp_dev[ei] : exp_host[ei];
            if (!slab) throw std::runtime_error("null expert slab on batch GPU dispatch (ei=" + std::to_string(ei) + ")");
            append_item(0, nu_gpu, ei, slab, p);
        }
        const int bank_off = (bank >= 0) ? (bank * 32) : 0;
        for (int c = 0; c < ncold; ++c) {
            const int p = ord_cold[c];
            const int ei = slot * 512 + idx_h[p];
            append_item(nu_gpu, nu_cold, ei, scratch[bank_off + sl_map[c]], p);
        }
        const int nu_tot = nu_gpu + nu_cold;
        q.memcpy(bitems_d, bh, static_cast<size_t>(nu_tot) * sizeof(BatchMultiItem));
        q.memcpy(bitems_d + ntot, bh + ntot, static_cast<size_t>(nu_tot) * sizeof(BatchMultiItem));
        if (is_gguf) {
            iq_quant_x(q, zin, Tn, 768, iq_qraw, nullptr, nullptr);
            if (nu_gpu > 0) iq_esimd_moe_batch(q, gg_c1, bitems_d, nu_gpu, nullptr, 4096, 768, zin, iq_qraw, iq_tbl);
            shared_expert();
            shared_done = true;
            if (nu_cold > 0) {
                sycl::event ev;
                stage_slots(st, 0, &ev);
                q.ext_oneapi_submit_barrier({ev});
                iq_quant_x(q, zin, Tn, 768, iq_qraw, nullptr, nullptr);
                iq_esimd_moe_batch(q, gg_c1, bitems_d + nu_gpu, nu_cold, nullptr, 4096, 768, zin, iq_qraw, iq_tbl);
            }
