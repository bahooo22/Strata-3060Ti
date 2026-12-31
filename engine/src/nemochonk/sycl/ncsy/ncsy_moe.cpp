// ncsy: ncsy_moe.cpp
#include "ncsy_moe_layer.cuh"
            iq_relu2_quant_x(q, h10, ntot, 4096, iq_qraw, nullptr, nullptr);
            iq_esimd_moe_batch(q, gg_c2, bitems_d + ntot, nu_tot, nullptr, 768, 4096, h10, iq_qraw, iq_tbl);
        } else {
            q.memcpy(rf1_d, f1h, static_cast<size_t>(ntot));
            q.memcpy(rf2_d, f2h, static_cast<size_t>(ntot));
            fwht128_verify_in(q, zin, xin10, Tn, rf1_d);
            if (nu_gpu > 0) gemv_multi_batch(q, bitems_d, nu_gpu, nullptr, 4096, 768, e8p);
            shared_expert();
            shared_done = true;
            if (nu_cold > 0) {
                sycl::event ev;
                stage_slots(st, 0, &ev);
                q.ext_oneapi_submit_barrier({ev});
                gemv_multi_batch(q, bitems_d + nu_gpu, nu_cold, nullptr, 4096, 768, e8p);
            }
            fwht128_flagged_src<true>(q, h10, 4096, h10, ntot, 32, rf2_d);
            gemv_multi_batch(q, bitems_d + ntot, nu_tot, nullptr, 768, 4096, e8p);
        }
        sycl::event ev_done = q.ext_oneapi_submit_barrier();
        vring_ev[vslot] = ev_done;
        vring_used[vslot] = true;
        if (nu_cold > 0) {
            if (use_both_banks) { vbank_ev[0] = vbank_ev[1] = ev_done; vbank_used[0] = vbank_used[1] = true; }
            else { vbank_ev[bank] = ev_done; vbank_used[bank] = true; }
        }
    } else if (Tn == 1 && uniform_flags) {
        // ---- decode fallback (NCSY_CPU_MOE=0): hits first, misses staged on copy queue + dynamic cache ----
        const ExpertEntry* en[10];
        int order[10], nh = 0, nm = 0;
        for (int j = 0; j < 10; ++j) {
            const int ei = slot * 512 + idx_h[j];
            en[j] = &ents[ei];
            if (exp_dev[ei]) { order[nh++] = j; touch_vram_expert(ei); }
            else record_miss_expert(ei);
        }
        int miss_j[10];
        for (int j = 0; j < 10; ++j) if (!exp_dev[slot * 512 + idx_h[j]]) miss_j[nm++] = j;
        for (int m = 0; m < nm; ++m) order[nh + m] = miss_j[m];
        n_hit += nh; n_miss += nm;
        const uint8_t* slab[10];
        std::vector<std::pair<int, const ExpertEntry*>> st;
        for (int p = 0; p < 10; ++p) {
            const int j = order[p];
            if (p < nh) slab[p] = exp_dev[slot * 512 + idx_h[j]];
            else { slab[p] = scratch[p - nh]; st.push_back({p - nh, en[j]}); }
        }
        if (is_gguf) {
            const int c1 = layer_w1_code[static_cast<size_t>(slot)];
            const int c2 = layer_w2_code[static_cast<size_t>(slot)];
            const uint32_t w2o = layer_w2_off[static_cast<size_t>(slot)];
            for (int p = 0; p < 10; ++p) {
                items_h[p] = MultiItem{slab[p], zin, h10 + p * 4096, c1, 0};
                items_h[10 + p] = MultiItem{slab[p] + w2o, h10 + p * 4096, eo + static_cast<size_t>(order[p]) * 768, c2, 0};
            }
            q.memcpy(items_d, items_h, 20 * sizeof(MultiItem));
            if (nh) {
                iq_quant_x(q, zin, 1, 768, iq_qraw, nullptr, nullptr);
                iq_esimd_moe_multi(q, c1, items_d, nh, 4096, 768, iq_qraw, true, iq_tbl);
            }
            shared_expert();
            shared_done = true;
            if (nm) {
                sycl::event ev;
                stage_slots(st, 0, &ev);
                q.ext_oneapi_submit_barrier({ev});
                iq_quant_x(q, zin, 1, 768, iq_qraw, nullptr, nullptr);
                iq_esimd_moe_multi(q, c1, items_d + nh, nm, 4096, 768, iq_qraw, true, iq_tbl);
            }
            iq_relu2_quant_x(q, h10, 10, 4096, iq_qraw, nullptr, nullptr);
            iq_esimd_moe_multi(q, c2, items_d + 10, 10, 768, 4096, iq_qraw, false, iq_tbl);
        } else {
            uint32_t m1 = 0, m2 = 0;
            for (int p = 0; p < 10; ++p) {
                const ExpertEntry* e = en[order[p]];
                if ((e->flags & 1) && e->w1_code != C_MXFP4) m1 |= 1u << p;
                if ((e->flags & 2) && e->w2_code != C_MXFP4) m2 |= 1u << p;
                items_h[p] = MultiItem{slab[p], xin10 + p * 768, h10 + p * 4096, e->w1_code, 0};
                items_h[10 + p] = MultiItem{slab[p] + e->w2_off, h10 + p * 4096, eo + static_cast<size_t>(order[p]) * 768, e->w2_code, 0};
            }
            q.memcpy(items_d, items_h, 20 * sizeof(MultiItem));
            replicate_row(q, zin, xin10, 10, 768);
            fwht128(q, xin10, 10 * 6, m1, 6);
            if (nh) gemv_multi(q, items_d, nh, 4096, 768, e8p);
            shared_expert();
            shared_done = true;
            if (nm) {
                sycl::event ev;
                stage_slots(st, 0, &ev);
                q.ext_oneapi_submit_barrier({ev});
                gemv_multi(q, items_d + nh, nm, 4096, 768, e8p);
            }
            relu2(q, h10, 10 * 4096);
            fwht128(q, h10, 10 * 32, m2, 32);
            gemv_multi(q, items_d + 10, 10, 768, 4096, e8p);
        }
    } else {
        // ---- prefill / small-batch verify: 2-slot pinned descriptor ring + bucketed XMX / GGUF ESIMD + persistent 2-bank events (ZERO q.wait()!) ----
        const int pfslot = pf_ring_idx;
        pf_ring_idx = (pf_ring_idx + 1) % kPfring;
        if (pf_ring_used[pfslot]) pf_ring_ev[pfslot].wait();
        Tile* th = tiles_ring_h[pfslot];
        int32_t* rh = rows_ring_h[pfslot];
        int32_t* ph = pos_ring_h[pfslot];
        uint8_t* f1h = rf1_ring_pf_h[pfslot];
        uint8_t* f2h = rf2_ring_pf_h[pfslot];

        // Flat CSR counting-sort by expert id (eliminates 512 per-layer heap vectors while preserving exact (t,j) order)
        int exp_cnt[512] = {};
        const int ntot_pf = Tn * 10;
        for (int p = 0; p < ntot_pf; ++p) ++exp_cnt[idx_h[p]];
        int exp_off[513];
        exp_off[0] = 0;
        for (int e = 0; e < 512; ++e) exp_off[e + 1] = exp_off[e] + exp_cnt[e];
        int exp_cur[512];
        std::memcpy(exp_cur, exp_off, 512 * sizeof(int));
        std::vector<int32_t> byexp_flat(static_cast<size_t>(ntot_pf));
        for (int p = 0; p < ntot_pf; ++p) {
            const int e = idx_h[p];
            byexp_flat[static_cast<size_t>(exp_cur[e]++)] = p;
        }
        std::vector<int> res, mis;
        res.reserve(512);
        mis.reserve(512);
        for (int e = 0; e < 512; ++e) {
            if (exp_cnt[e] == 0) continue;
            const int ei = slot * 512 + e;
            if (exp_dev[ei]) { res.push_back(e); touch_vram_expert(ei); }
            else { mis.push_back(e); if (Tn <= 8) record_miss_expert(ei); else heat_add(ei, 1.0); }
            heat_add(ei, static_cast<double>(exp_cnt[e]) - 1.0);
        }
        std::stable_sort(mis.begin(), mis.end(), [&](int a, int b) {
            const int ea = slot * 512 + a, eb = slot * 512 + b;
            const int ta = exp_host[ea] ? 1 : (exp_page[ea] ? 2 : 3);
            const int tb = exp_host[eb] ? 1 : (exp_page[eb] ? 2 : 3);
            return ta < tb;
        });
        n_hit += res.size(); n_miss += mis.size();
        const bool use_x = !is_gguf && Tn >= 32 && !no_xmx;
        const int kBank = kScratch / 2;
        std::vector<std::vector<int>> rounds;
        rounds.push_back(res);
        for (size_t i = 0; i < mis.size(); i += kBank) rounds.push_back(std::vector<int>(mis.begin() + i, mis.begin() + std::min(mis.size(), i + kBank)));
        bool i8all = use_x && i8pf;
        if (i8all)
            for (const auto& rd : rounds)
                for (int e : rd) {
                    const ExpertEntry* en = &ents[slot * 512 + e];
                    for (int c : {en->w1_code, en->w2_code})
                        if (c != C_E8P && c != C_S3K && c != C_MXFP4 && c != C_E8P4 && c != C_S3K4) i8all = false;
                }
        const int tile_rows = is_gguf ? 32 : (i8all ? 64 : (use_x ? 32 : 8));
        const bool bucket_tiles = is_gguf || i8all;
        const int gg_c1 = is_gguf ? layer_w1_code[static_cast<size_t>(slot)] : 0;
        const int gg_c2 = is_gguf ? layer_w2_code[static_cast<size_t>(slot)] : 0;
        const uint32_t gg_w2o = is_gguf ? layer_w2_off[static_cast<size_t>(slot)] : 0u;
        std::vector<Tile> t1, t2;
        std::vector<int> r_rs(rounds.size()), r_re(rounds.size()), r_t1b(rounds.size()), r_t1e(rounds.size());
        std::vector<int> r_ab(rounds.size()), r_an(rounds.size()), r_bb(rounds.size()), r_bn(rounds.size()), r_cb(rounds.size()), r_cn(rounds.size());
        std::vector<std::vector<std::pair<int, const ExpertEntry*>>> r_stage(rounds.size());
        int Rall = 0;
        for (size_t r = 0; r < rounds.size(); ++r) {
            r_rs[r] = Rall;
            r_t1b[r] = static_cast<int>(t1.size());
            int si = 0;
            std::vector<Tile> t1a, t2a, t1b, t2b, t1c, t2c;
            for (int e : rounds[r]) {
                const ExpertEntry* en = &ents[slot * 512 + e];
                const uint8_t* slab;
                if (r == 0) slab = exp_dev[slot * 512 + e];
                else {
                    const int sl = static_cast<int>((r - 1) % 2) * kBank + si++;
                    slab = scratch[sl];
                    r_stage[r].push_back({sl, en});
                }
                const int row0 = Rall;
                const int R = exp_cnt[e];
                const uint8_t f1 = is_gguf ? 0 : (((en->flags & 1) && en->w1_code != C_MXFP4) ? 1 : 0);
                const uint8_t f2 = is_gguf ? 0 : (((en->flags & 2) && en->w2_code != C_MXFP4) ? 1 : 0);
                const int eb = exp_off[e], ee = exp_off[e + 1];
                for (int bi = eb; bi < ee; ++bi) {
                    const int p = byexp_flat[static_cast<size_t>(bi)];
                    rh[Rall] = p / 10;
                    ph[Rall] = p;
                    f1h[Rall] = f1;
                    f2h[Rall] = f2;
                    ++Rall;
                }
                for (int m0 = 0; m0 < R; m0 += tile_rows) {
                    const int nr = std::min(tile_rows, R - m0);
                    Tile u1{slab, is_gguf ? gg_c1 : en->w1_code, row0 + m0, nr, 0};
                    Tile u2{slab + (is_gguf ? gg_w2o : en->w2_off), is_gguf ? gg_c2 : en->w2_code, row0 + m0, nr, 0};
                    if (is_gguf) {
                        if (nr <= 8) { t1a.push_back(u1); t2a.push_back(u2); }
                        else if (nr <= 16) { t1b.push_back(u1); t2b.push_back(u2); }
                        else { t1c.push_back(u1); t2c.push_back(u2); }
                    } else if (i8all) {
                        if (nr <= 16) { t1a.push_back(u1); t2a.push_back(u2); }
                        else if (nr <= 32) { t1b.push_back(u1); t2b.push_back(u2); }
                        else { t1c.push_back(u1); t2c.push_back(u2); }
                    } else {
                        t1.push_back(u1);
                        t2.push_back(u2);
                    }
                }
            }
            if (bucket_tiles) {
                r_ab[r] = static_cast<int>(t1.size()); r_an[r] = static_cast<int>(t1a.size());
                t1.insert(t1.end(), t1a.begin(), t1a.end()); t2.insert(t2.end(), t2a.begin(), t2a.end());
                r_bb[r] = static_cast<int>(t1.size()); r_bn[r] = static_cast<int>(t1b.size());
                t1.insert(t1.end(), t1b.begin(), t1b.end()); t2.insert(t2.end(), t2b.begin(), t2b.end());
                r_cb[r] = static_cast<int>(t1.size()); r_cn[r] = static_cast<int>(t1c.size());
                t1.insert(t1.end(), t1c.begin(), t1c.end()); t2.insert(t2.end(), t2c.begin(), t2c.end());
            }
            r_re[r] = Rall;
            r_t1e[r] = static_cast<int>(t1.size());
        }
        const size_t ntl = t1.size();
        if (2 * ntl > tiles_cap) throw std::runtime_error("tile buffer too small");
        std::memcpy(th, t1.data(), ntl * sizeof(Tile));
        std::memcpy(th + ntl, t2.data(), ntl * sizeof(Tile));
        q.memcpy(tiles_d, th, 2 * ntl * sizeof(Tile));
        q.memcpy(rows_d, rh, static_cast<size_t>(Rall) * sizeof(int32_t));
        q.memcpy(pos_d, ph, static_cast<size_t>(Rall) * sizeof(int32_t));
        if (!is_gguf) {
            q.memcpy(rf1_d, f1h, static_cast<size_t>(Rall));
            q.memcpy(rf2_d, f2h, static_cast<size_t>(Rall));
        }
        pf_ring_ev[pfslot] = q.ext_oneapi_submit_barrier();
        pf_ring_used[pfslot] = true;

        if (!is_gguf) {
            gather_rows(q, zin, rows_d, xall, Rall, 768);
            fwht128_flagged(q, xall, Rall, 6, rf1_d);
        }
        const bool i8e = i8all;
        if (use_x && !i8e) to_half(q, xall, xall_h, static_cast<size_t>(Rall) * 768);
        if (i8e) quant_rows64(q, xall, xq_all, sx_all, Rall, 768);
        std::vector<sycl::event> ev_copy_round(rounds.size());
        auto launch_round = [&](size_t r) {
            const int rs = r_rs[r], nr = r_re[r] - r_rs[r];
            if (nr == 0) return;
            if (r > 0) q.ext_oneapi_submit_barrier({ev_copy_round[r]});
            if (is_gguf) {
                auto run_gguf_bucket = [&](int tbeg, int tcnt, int NT) {
                    if (tcnt <= 0) return;
                    const size_t per_tile_w2 = static_cast<size_t>(NT >> 3) * (4096u / 32u);
                    const int max_batch = std::max(1, static_cast<int>(iq_moe_qt8_cap / per_tile_w2));
                    for (int off = 0; off < tcnt; off += max_batch) {
                        const int sub = std::min(max_batch, tcnt - off);
                        const Tile* td1 = tiles_d + tbeg + off;
                        const Tile* td2 = tiles_d + ntl + tbeg + off;
                        iq_quant_moe_tiles(q, zin, rows_d, td1, sub, NT, 768, false, iq_qt8);
                        iq_esimd_moe_grouped_bucket(q, gg_c1, td1, sub, NT, 4096, 768, iq_qt8, y1, nullptr, false, iq_tbl);
                        iq_quant_moe_tiles(q, y1, nullptr, td2, sub, NT, 4096, true, iq_qt8);
                        iq_esimd_moe_grouped_bucket(q, gg_c2, td2, sub, NT, 768, 4096, iq_qt8, eo, pos_d, true, iq_tbl);
                    }
                };
                run_gguf_bucket(r_ab[r], r_an[r], 8);
                run_gguf_bucket(r_bb[r], r_bn[r], 16);
                run_gguf_bucket(r_cb[r], r_cn[r], 32);
            } else {
                const bool ri8 = i8e;
                static const int i8abl = std::getenv("NCSY_I8ABL") ? std::atoi(std::getenv("NCSY_I8ABL")) : 0;
                if (ri8 && i8abl == 2) {}
                else if (ri8) {
                    if (r_an[r]) gemm_grouped_i8_bucket<1, 2>(q, tiles_d + r_ab[r], r_an[r], 4096, 768, xq_all, sx_all, y1, nullptr, i8tab_d);
                    if (r_bn[r]) gemm_grouped_i8_bucket<1, 4>(q, tiles_d + r_bb[r], r_bn[r], 4096, 768, xq_all, sx_all, y1, nullptr, i8tab_d);
                    if (r_cn[r]) gemm_grouped_i8_bucket<2, 4>(q, tiles_d + r_cb[r], r_cn[r], 4096, 768, xq_all, sx_all, y1, nullptr, i8tab_d);
                }
                else if (use_x) gemm_grouped_xmx(q, tiles_d + r_t1b[r], r_t1e[r] - r_t1b[r], 4096, 768, xall_h, y1, nullptr, e8p);
                else gemm_grouped(q, tiles_d + r_t1b[r], r_t1e[r] - r_t1b[r], 4096, 768, xall, y1, nullptr, e8p);
                if (!ri8) {
                    relu2(q, y1 + static_cast<size_t>(rs) * 4096, static_cast<size_t>(nr) * 4096);
                    fwht128_flagged(q, y1 + static_cast<size_t>(rs) * 4096, nr, 32, rf2_d + rs);
                }
                if (ri8) {
                    if (i8abl != 1) relu2_fwht_quant(q, y1 + static_cast<size_t>(rs) * 4096, y1q + static_cast<size_t>(rs) * 4096, y1s + static_cast<size_t>(rs) * 64, nr, 4096, rf2_d + rs);
                    if (i8abl != 2) {
                        if (r_an[r]) gemm_grouped_i8_bucket<1, 2>(q, tiles_d + ntl + r_ab[r], r_an[r], 768, 4096, y1q, y1s, eo, pos_d, i8tab_d);
                        if (r_bn[r]) gemm_grouped_i8_bucket<1, 4>(q, tiles_d + ntl + r_bb[r], r_bn[r], 768, 4096, y1q, y1s, eo, pos_d, i8tab_d);
                        if (r_cn[r]) gemm_grouped_i8_bucket<2, 4>(q, tiles_d + ntl + r_cb[r], r_cn[r], 768, 4096, y1q, y1s, eo, pos_d, i8tab_d);
                    }
                } else if (use_x) {
                    to_half(q, y1 + static_cast<size_t>(rs) * 4096, y1_h + static_cast<size_t>(rs) * 4096, static_cast<size_t>(nr) * 4096);
                    gemm_grouped_xmx(q, tiles_d + ntl + r_t1b[r], r_t1e[r] - r_t1b[r], 768, 4096, y1_h, eo, pos_d, e8p);
                } else gemm_grouped(q, tiles_d + ntl + r_t1b[r], r_t1e[r] - r_t1b[r], 768, 4096, y1, eo, pos_d, e8p);
            }
            if (r > 0) {
                const int bank = static_cast<int>((r - 1) & 1);
                pf_bank_q_ev[bank] = q.ext_oneapi_submit_barrier();
                pf_bank_used[bank] = true;
            }
        };
        auto issue_copy = [&](size_t r) {
            if (r == 0 || r >= rounds.size() || r_stage[r].empty()) return;
            const int bank = static_cast<int>((r - 1) & 1);
            if (pf_bank_used[bank]) {
                pf_bank_qc_ev[bank].wait();
                qc.ext_oneapi_submit_barrier({pf_bank_q_ev[bank]});
            }
            const auto& transfers = r_stage[r];
            const int first = transfers.front().first;
            const size_t count = transfers.size();
            bool packed = stage_host != nullptr && scratch[first] != nullptr;
            for (size_t j = 0; packed && j < count; ++j) {
                const auto* e = transfers[j].second;
                const auto* from = exp_host[e - ents.data()];
                if (!from) { packed = false; break; }
                stage_host[first + j] = {from, scratch[transfers[j].first], e->body_bytes};
            }
            if (!packed) {
                stage_slots(transfers, 0, &ev_copy_round[r]);
            } else {
                // One contiguous copy grid for the whole bank. Its prior
                // transfer owns the descriptors and its prior compute
                // owns the destinations until the barriers above complete.
                StageCopy* list = stage_list + first;
                qc.memcpy(list, stage_host + first, count * sizeof(StageCopy));
                constexpr size_t lanes = 8192;
                ev_copy_round[r] = qc.parallel_for(sycl::nd_range<1>(count * lanes, 128), [=](sycl::nd_item<1> it) {
                    const size_t pos = it.get_global_id(0);
                    const auto& desc = list[pos / lanes];
                    const auto* src = reinterpret_cast<const sycl::uint4*>(desc.src);
                    auto* dst = reinterpret_cast<sycl::uint4*>(desc.dst);
                    for (size_t j = pos % lanes; j < desc.bytes / 16; j += lanes) dst[j] = src[j];
                });
                n_ram_hit += count;
            }
            pf_bank_qc_ev[bank] = ev_copy_round[r];
        };
        // Enqueue GPU resident experts + shared expert FIRST so GPU is 100% busy before host staging runs!
        launch_round(0);
        if (!shared_done) { shared_expert(); shared_done = true; }
        issue_copy(1);
        for (size_t r = 1; r < rounds.size(); ++r) {
            launch_round(r);
            issue_copy(r + 1);
        }
        if (o.prof) {
            const double tw = now_s();
            q.wait();
            prof.t["moe_gpu_wait"] += now_s() - tw;
            prof.n["moe_gpu_wait"] += 1;
        }
    }
    tick("moe_experts", t0);
    t0 = now_s();
    {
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
    }
    if (!shared_done) shared_expert();
    add_out(q, uf, ur, us, static_cast<size_t>(Tn) * D);
    tick("moe_shared", t0);
}

}  // namespace ncsy
