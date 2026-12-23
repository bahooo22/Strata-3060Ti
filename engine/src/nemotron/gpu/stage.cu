// gpu: expert slot LRU and the pinned-RAM expert cache staging
//
// Two tiers feed the VRAM expert slots (d_slots): a pinned-RAM LRU cache of whole expert blobs keyed by
// (layer, expert) (h_cache, sized by STRATA_NEMO_HCACHE_MB) and the mmap-ed pack file behind it.  A missed
// expert whose blob is already in the cache goes VRAM-ward with one H2D DMA (no host memcpy); otherwise the
// copy workers stage it from the pack into the cache and the same DMA follows.  A repeated miss of an expert
// evicted from VRAM is therefore served from RAM, not from the pack again.

#include "internal.hpp"
#include "stats_log.hpp"

namespace strata::nemotron {

/// Picks the slot for (il, ex) and books it in the LRU; a hit leaves the maps untouched and sets *fresh=false.
int GpuForward::Impl::slot_reserve(uint64_t il, int ex, bool* fresh) {
    const int key = (int)il * (int)g->n_expert + ex;
    auto it = slot_map.find(key);
    if (it != slot_map.end()) {
        ++hits;
        slot_stamp[(size_t)it->second] = ++tick;
        *fresh = false;
        BlockStatsLog::log_reserve(key, true);  // S4 step 1: hit event for the indexer's offline training
        return it->second;
    }
    ++misses;
    if (n_slots <= 0) throw std::runtime_error("nemotron gpu: no expert slots (VRAM budget too small)");
    int s;
    if (n_loaded < n_slots) {
        s = (int)n_loaded++;
    } else {
        // step 3 (STRATA_NEMO_LIVE=1): rank the evict by policy heat instead of the min LRU tick; fall back to the
        // tick when no resident expert is colder than the candidate (gpolicy.victim returns -1).
        int victim = live_on ? gpolicy.victim(slot_key, n_loaded, key) : -1;
        if (victim >= 0) {
            s = slot_map[victim];
            slot_map.erase(victim);
        } else {
            s = (int)(std::min_element(slot_stamp.begin(), slot_stamp.end()) - slot_stamp.begin());
            slot_map.erase(slot_key[(size_t)s]);
        }
    }
    slot_key[(size_t)s] = key;
    slot_map[key] = s;
    slot_stamp[(size_t)s] = ++tick;
    *fresh = true;
    BlockStatsLog::log_reserve(key, false);  // S4 step 1: miss event (the slot had to be loaded)
    return s;
}

/// Takes the pinned-RAM cache buffer of the (layer, expert) key: a hit only refreshes its LRU stamp; a miss
/// takes a free buffer, or evicts the least recently used one whose last H2D DMA completed.  Only the buffers
/// in hc_pending are probed with cudaEventQuery, so a miss stays plain-array work; when every buffer has an
/// upload in flight the oldest one is waited for.
int GpuForward::Impl::hc_acquire(int key, bool* hit) {
    *hit = false;
    if (hc_n <= 0) return -1;
    auto it = hc_map.find(key);
    if (it != hc_map.end()) {
        const int c = it->second;
        hc_stamp[(size_t)c] = ++hc_tick;
        *hit = true;
        ++hc_hits;
        return c;
    }
    ++hc_misses;
    int c = -1;
    for (int64_t i = 0; i < hc_n; ++i) {
        if (hc_key[(size_t)i] < 0) { c = (int)i; break; }
    }
    if (c < 0) {
        for (size_t pi = 0; pi < hc_pending.size();) {   // completed uploads leave the pending list
            const int b = hc_pending[pi];
            if (cudaEventQuery(hc_ev[(size_t)b]) == cudaSuccess) {
                hc_used[(size_t)b] = 0;
                hc_pending[pi] = hc_pending.back();
                hc_pending.pop_back();
            } else {
                ++pi;
            }
        }
        uint64_t best = UINT64_MAX;
        for (int64_t i = 0; i < hc_n; ++i) {
            if (hc_used[(size_t)i]) continue;   // upload in flight
            if (hc_stamp[(size_t)i] < best) { best = hc_stamp[(size_t)i]; c = (int)i; }
        }
        if (c < 0) {   // every buffer has an upload in flight: take the oldest and wait for its DMA
            uint64_t oldest = UINT64_MAX;
            for (int64_t i = 0; i < hc_n; ++i) {
                if (hc_stamp[(size_t)i] < oldest) { oldest = hc_stamp[(size_t)i]; c = (int)i; }
            }
            cu(cudaEventSynchronize(hc_ev[(size_t)c]), "hc ev sync");
            hc_used[(size_t)c] = 0;
        }
        hc_map.erase(hc_key[(size_t)c]);
    }
    hc_key[(size_t)c] = key;
    hc_stamp[(size_t)c] = ++hc_tick;
    hc_map[key] = c;
    return c;
}

/// Hands the expert blob to the staging: a cache hit returns a direct job (no copy workers, the H2D reads the
/// cache buffer as is); a miss splits the pack-file blob into four segments for the copy workers, written into
/// the expert's pinned cache buffer.  Returns the job id.
int64_t GpuForward::Impl::slot_publish(uint64_t il, int ex, int s) {
    (void)s;
    const bool sp = stage_prof_on();
    SpanTimer tm(sp);
    const LayerWeights& lw = w->layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t ff = (int64_t)g->expert_ff;
    const size_t up_row = strata::quant::row_bytes((int)lw.ffn_up_exps->type, e);
    const size_t dn_row = strata::quant::row_bytes((int)lw.ffn_down_exps->type, ff);
    if ((int64_t)up_row * ff + (int64_t)dn_row * e != slot_bytes)
        throw std::runtime_error("nemotron gpu: expert slot size mismatch in layer " + std::to_string(il));
    const int key = (int)il * (int)g->n_expert + ex;
    bool hit = false;
    const int hcs = hc_acquire(key, &hit);
    if (hcs < 0) throw std::runtime_error("nemotron gpu: the pinned expert cache has no buffer");
    uint8_t* dst = h_cache + (size_t)hcs * (size_t)slot_bytes;
    StageJob& jb = stage_jobs[(size_t)(job_pub % kStageJobs)];
    jb.ring = hcs;
    jb.direct = hit;
    if (!hit) {
        const uint8_t* up = f->tensor_data(*lw.ffn_up_exps) + (size_t)ex * (size_t)ff * up_row;
        const uint8_t* dn = f->tensor_data(*lw.ffn_down_exps) + (size_t)ex * (size_t)e * dn_row;
        const size_t up_bytes = (size_t)ff * up_row;
        const size_t dn_bytes = (size_t)e * dn_row;
        // the host copy is the bottleneck (5.35 MiB per expert): up and down are each split across half the
        // workers, so every worker copies one contiguous segment
        constexpr int kHalf = kCopyWorkers / 2;
        for (int h = 0; h < kHalf; ++h) {
            const size_t u0 = up_bytes * (size_t)h / kHalf, u1 = up_bytes * (size_t)(h + 1) / kHalf;
            jb.dst[h] = dst + u0;                          jb.src[h] = up + u0;   jb.sz[h] = u1 - u0;
            const size_t d0 = dn_bytes * (size_t)h / kHalf, d1 = dn_bytes * (size_t)(h + 1) / kHalf;
            jb.dst[kHalf + h] = dst + up_bytes + d0;       jb.src[kHalf + h] = dn + d0;   jb.sz[kHalf + h] = d1 - d0;
        }
    }
    {
        std::lock_guard<std::mutex> lk(copy_mu);
        job_armed[(size_t)(job_pub % kStageJobs)] = 0;   // ring-slot reuse: this job starts unarmed (STAGE-V2)
        ++job_pub;
    }
    if (!hit) copy_cv.notify_all();
    if (sp) slot_host_ms += tm.total();
    return job_pub - 1;
}

/// Waits for the four staging segments of the job (a direct job needs none), then uploads the slot from the
/// pinned cache buffer and makes the compute stream wait for it.
void GpuForward::Impl::slot_finish(int s, int64_t job) {
    const bool sp = stage_prof_on();
    SpanTimer tm(sp);
    const StageJob& jb = stage_jobs[(size_t)(job % kStageJobs)];
    if (!jb.direct) {
        std::unique_lock<std::mutex> lk(copy_mu);
        copy_cv.wait(lk, [&] {
            for (int w = 0; w < kCopyWorkers; ++w)
                if (job_cur[w] <= job) return false;
            return true;
        });
    }
    if (sp) copy_wait_ms += tm.stop();
    const int hcs = jb.ring;
    uint8_t* dst = d_slots + (size_t)s * (size_t)slot_bytes;
    cu(cudaStreamWaitEvent(st_copy, slots_free_ev, 0), "slot free wait");
    if (sp) stream_wait_ms += tm.stop();
    cu(cudaMemcpyAsync(dst, h_cache + (size_t)hcs * (size_t)slot_bytes, (size_t)slot_bytes, cudaMemcpyHostToDevice, st_copy),
       "slot h2d");
    cu(cudaEventRecord(hc_ev[(size_t)hcs], st_copy), "hc ev");   // the buffer is free for reuse once this DMA is done
    hc_used[(size_t)hcs] = 1;
    hc_pending.push_back(hcs);
    cu(cudaEventRecord(slot_ev[(size_t)s], st_copy), "slot ev");
    if (sp) { dma_enq_ms += tm.stop(); staged_bytes += (long long)slot_bytes; }
    cu(cudaStreamWaitEvent(st, slot_ev[(size_t)s], 0), "slot ready wait");
    if (sp) { stream_wait_ms += tm.stop(); slot_host_ms += tm.total(); }
}

/// STAGE-V2: enqueues the slot upload when all four workers already passed this job (a direct job always is);
/// returns false without enqueueing while the workers lag, then the caller falls back to the blocking slot_finish.
bool GpuForward::Impl::slot_arm(int s, int64_t job) {
    const size_t j = (size_t)(job % kStageJobs);
    if (job_armed[j]) return true;   // already enqueued: commit only needs the stream-side wait
    const StageJob& jb = stage_jobs[j];
    if (!jb.direct) {
        std::lock_guard<std::mutex> lk(copy_mu);
        for (int w = 0; w < kCopyWorkers; ++w)
            if (job_cur[w] <= job) return false;
    }
    const bool sp = stage_prof_on();
    SpanTimer tm(sp);
    const int hcs = jb.ring;
    uint8_t* dst = d_slots + (size_t)s * (size_t)slot_bytes;
    cu(cudaStreamWaitEvent(st_copy, slots_free_ev, 0), "slot free wait");
    cu(cudaMemcpyAsync(dst, h_cache + (size_t)hcs * (size_t)slot_bytes, (size_t)slot_bytes, cudaMemcpyHostToDevice, st_copy),
       "slot h2d");
    cu(cudaEventRecord(hc_ev[(size_t)hcs], st_copy), "hc ev");
    hc_used[(size_t)hcs] = 1;
    hc_pending.push_back(hcs);
    cu(cudaEventRecord(slot_ev[(size_t)s], st_copy), "slot ev");
    job_armed[j] = 1;
    if (sp) { dma_enq_ms += tm.stop(); staged_bytes += (long long)slot_bytes; }
    return true;
}

/// STAGE-V2: makes the compute stream wait for the slot upload without blocking the host - the upload is armed
/// now when the workers allow it, otherwise the old blocking slot_finish runs unchanged.
void GpuForward::Impl::slot_commit(int s, int64_t job) {
    if (slot_arm(s, job)) {
        const bool sp = stage_prof_on();
        SpanTimer tm(sp);
        cu(cudaStreamWaitEvent(st, slot_ev[(size_t)s], 0), "slot ready wait");
        if (sp) stream_wait_ms += tm.stop();
        return;
    }
    slot_finish(s, job);
}

int GpuForward::Impl::expert_slot(uint64_t il, int ex) {
    bool fresh = false;
    const int s = slot_reserve(il, ex, &fresh);
    if (!fresh) return s;
    slot_finish(s, slot_publish(il, ex, s));
    return s;
}
}  // namespace strata::nemotron
