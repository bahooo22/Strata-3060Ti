// gpu: expert slot LRU and H2D staging publish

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

/// Splits the expert into kCopyWorkers segments and hands them to the staging workers; returns the job id.
/// The pinned buffer is taken here, so the LRU slot stays unwritten until slot_finish.
int64_t GpuForward::Impl::slot_publish(uint64_t il, int ex, int s) {
    const bool sp = stage_prof_on();
    SpanTimer tm(sp);
    const LayerWeights& lw = w->layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t ff = (int64_t)g->expert_ff;
    const size_t up_row = strata::quant::row_bytes((int)lw.ffn_up_exps->type, e);
    const size_t dn_row = strata::quant::row_bytes((int)lw.ffn_down_exps->type, ff);
    if ((int64_t)up_row * ff + (int64_t)dn_row * e != slot_bytes)
        throw std::runtime_error("nemotron gpu: expert slot size mismatch in layer " + std::to_string(il));
    const uint8_t* up = f->tensor_data(*lw.ffn_up_exps) + (size_t)ex * (size_t)ff * up_row;
    const uint8_t* dn = f->tensor_data(*lw.ffn_down_exps) + (size_t)ex * (size_t)e * dn_row;
    // the expert weights live in an mmap-ed file: stage them through a pinned ring so the H2D DMA never touches
    // pageable pages (a pageable async DMA from a file mapping makes the driver register those pages, which fails
    // on this host and leaves them half-pinned)
    const size_t up_bytes = (size_t)ff * up_row;
    const size_t dn_bytes = (size_t)e * dn_row;
    const int k = stage_next++ % kStage;
    cu(cudaEventSynchronize(stage_ev[k]), "stage wait");
    if (sp) stage_wait_ms += tm.stop();
    // the host copy is the bottleneck (5.35 MiB per expert): up and down are each halved across the workers
    const size_t uh = up_bytes / 2, dh = dn_bytes / 2;
    StageJob& jb = stage_jobs[(size_t)(job_pub % kStageJobs)];
    jb.dst[0] = h_stage[k];                     jb.src[0] = up;        jb.sz[0] = uh;
    jb.dst[1] = h_stage[k] + uh;                jb.src[1] = up + uh;   jb.sz[1] = up_bytes - uh;
    jb.dst[2] = h_stage[k] + up_bytes;          jb.src[2] = dn;        jb.sz[2] = dh;
    jb.dst[3] = h_stage[k] + up_bytes + dh;     jb.src[3] = dn + dh;   jb.sz[3] = dn_bytes - dh;
    jb.ring = k;
    {
        std::lock_guard<std::mutex> lk(copy_mu);
        job_armed[(size_t)(job_pub % kStageJobs)] = 0;   // ring-slot reuse: this job starts unarmed (STAGE-V2)
        ++job_pub;
    }
    copy_cv.notify_all();
    if (sp) slot_host_ms += tm.total();
    return job_pub - 1;
}

/// Waits for the four staging segments of the job, then uploads the slot and makes the compute stream wait for it.
void GpuForward::Impl::slot_finish(int s, int64_t job) {
    const bool sp = stage_prof_on();
    SpanTimer tm(sp);
    {
        std::unique_lock<std::mutex> lk(copy_mu);
        copy_cv.wait(lk, [&] {
            for (int w = 0; w < kCopyWorkers; ++w)
                if (job_cur[w] <= job) return false;
            return true;
        });
    }
    if (sp) copy_wait_ms += tm.stop();
    const int k = stage_jobs[(size_t)(job % kStageJobs)].ring;
    uint8_t* dst = d_slots + (size_t)s * (size_t)slot_bytes;
    cu(cudaStreamWaitEvent(st_copy, slots_free_ev, 0), "slot free wait");
    if (sp) stream_wait_ms += tm.stop();
    cu(cudaMemcpyAsync(dst, h_stage[k], (size_t)slot_bytes, cudaMemcpyHostToDevice, st_copy), "slot h2d");
    cu(cudaEventRecord(stage_ev[k], st_copy), "stage ev");
    cu(cudaEventRecord(slot_ev[(size_t)s], st_copy), "slot ev");
    if (sp) { dma_enq_ms += tm.stop(); staged_bytes += (long long)slot_bytes; }
    cu(cudaStreamWaitEvent(st, slot_ev[(size_t)s], 0), "slot ready wait");
    if (sp) { stream_wait_ms += tm.stop(); slot_host_ms += tm.total(); }
}

/// STAGE-V2: enqueues the slot upload when all four workers already passed this job - the host never waits for the
/// copy here. Returns false without enqueueing while the workers lag; the caller then falls back to the blocking
/// slot_finish. Same enqueue sequence as slot_finish, same ring-slot (job % kStageJobs) assumption.
bool GpuForward::Impl::slot_arm(int s, int64_t job) {
    const size_t j = (size_t)(job % kStageJobs);
    if (job_armed[j]) return true;   // already enqueued: commit only needs the stream-side wait
    {
        std::lock_guard<std::mutex> lk(copy_mu);
        for (int w = 0; w < kCopyWorkers; ++w)
            if (job_cur[w] <= job) return false;
    }
    const bool sp = stage_prof_on();
    SpanTimer tm(sp);
    const int k = stage_jobs[j].ring;
    uint8_t* dst = d_slots + (size_t)s * (size_t)slot_bytes;
    cu(cudaStreamWaitEvent(st_copy, slots_free_ev, 0), "slot free wait");
    cu(cudaMemcpyAsync(dst, h_stage[k], (size_t)slot_bytes, cudaMemcpyHostToDevice, st_copy), "slot h2d");
    cu(cudaEventRecord(stage_ev[k], st_copy), "stage ev");
    cu(cudaEventRecord(slot_ev[(size_t)s], st_copy), "slot ev");
    job_armed[j] = 1;
    if (sp) { dma_enq_ms += tm.stop(); staged_bytes += (long long)slot_bytes; }
    return true;
}

/// STAGE-V2: makes the compute stream wait for the slot upload without blocking the host - the upload is armed
/// now if the workers already passed the job, otherwise the old blocking slot_finish runs unchanged.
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
