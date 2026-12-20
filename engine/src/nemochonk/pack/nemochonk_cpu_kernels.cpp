// pack: nemochonk_cpu_kernels.cpp
#include "nemochonk_cpu_kernels_part01.cuh"
#include "nemochonk_cpu_kernels_part02.cuh"
#include "nemochonk_cpu_kernels_part03.cuh"
// -----------------------------------------------------------------------------
CpuExpertThreadPool::~CpuExpertThreadPool() {
    stop();
}

void CpuExpertThreadPool::start(int num_threads) {
    stop();

    int target_threads = num_threads;
    if (target_threads <= 0) {
        static const HybridCpuTuningResult cached = auto_tune_hybrid_cpu_workers();
        target_threads = cached.recommended_threads;
        worker_cores_  = cached.worker_core_ids;
    } else {
        worker_cores_.clear();
    }
    target_threads = std::max(1, target_threads);

    stop_.store(false, std::memory_order_release);
    in_flight_.store(false, std::memory_order_release);
    epoch_seq_.store(0ull, std::memory_order_release);
    workers_.reserve(static_cast<size_t>(target_threads));
    for (int t = 0; t < target_threads; ++t) {
        workers_.emplace_back(&CpuExpertThreadPool::worker_loop, this, t);
    }
}

void CpuExpertThreadPool::wait_idle() noexcept {
    std::unique_lock<std::mutex> lk(mu_);
    done_cv_.wait(lk, [this]() {
        return !in_flight_.load(std::memory_order_acquire);
    });
}

void CpuExpertThreadPool::stop() noexcept {
    if (workers_.empty()) {
        return;
    }
    wait_idle();
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true, std::memory_order_release);
    }
    cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) {
            w.join();
        }
    }
    workers_.clear();
    worker_cores_.clear();
}

void CpuExpertThreadPool::dispatch_host_misses_async(
    const std::vector<CpuExpertTask>& tasks,
    uint32_t                          batch_rows,
    uint32_t                          latent_dim,
    uint32_t                          expert_hidden_dim,
    float                             clamp_scale,
    const uint8_t                     e8p_tab[256][8],
    float*                            host_combined_out,
    JoinWord*                         join_word,
    uint64_t                          target_epoch
) {
    if (workers_.empty()) {
        start(0);
    }
    wait_idle();

    if (tasks.empty()) {
        if (host_combined_out != nullptr && batch_rows > 0u && latent_dim > 0u) {
            std::fill_n(host_combined_out, static_cast<size_t>(batch_rows) * latent_dim, 0.0f);
        }
        if (join_word != nullptr) {
            if (join_word->pending_tasks.load(std::memory_order_acquire) == 0u) {
                join_word->arm(1u);
            }
            join_word->complete_one(target_epoch);
        }
        return;
    }

    cur_tasks_             = tasks;
    cur_batch_rows_        = batch_rows;
    cur_latent_dim_        = latent_dim;
    cur_hidden_dim_        = expert_hidden_dim;
    cur_clamp_scale_       = clamp_scale;
    cur_e8p_tab_           = e8p_tab ? e8p_tab : default_e8p_table();
    cur_host_combined_out_ = host_combined_out;
    cur_join_word_         = join_word;
    cur_target_epoch_      = target_epoch;

    task_partials_.resize(cur_tasks_.size());
    for (size_t i = 0; i < cur_tasks_.size(); ++i) {
        const size_t need = cur_tasks_[i].token_rows.size() * latent_dim;
        if (task_partials_[i].size() < need) {
            task_partials_[i].resize(need);
        }
    }

    if (cur_join_word_ != nullptr &&
        cur_join_word_->pending_tasks.load(std::memory_order_acquire) == 0u) {
        cur_join_word_->arm(1u);
    }

    next_task_.store(0u, std::memory_order_relaxed);
    remaining_workers_.store(static_cast<uint32_t>(workers_.size()), std::memory_order_relaxed);
    in_flight_.store(true, std::memory_order_release);

    {
        std::lock_guard<std::mutex> lk(mu_);
        epoch_seq_.fetch_add(1ull, std::memory_order_release);
    }
    cv_.notify_all();
}

void CpuExpertThreadPool::worker_loop(int tid) {
#if defined(__linux__)
    if (tid >= 0 && static_cast<size_t>(tid) < worker_cores_.size()) {
        pin_current_thread_to_cpu(worker_cores_[static_cast<size_t>(tid)]);
    }
#else
    (void)tid;
#endif

    uint64_t seen_epoch = 0ull;
    std::vector<float>    local_z;
    std::vector<uint32_t> local_rows;

    for (;;) {
        uint64_t cur_epoch = epoch_seq_.load(std::memory_order_acquire);
        if (cur_epoch == seen_epoch && !stop_.load(std::memory_order_acquire)) {
            for (int sp = 0; sp < 2000; ++sp) {
                cur_epoch = epoch_seq_.load(std::memory_order_acquire);
                if (cur_epoch != seen_epoch || stop_.load(std::memory_order_acquire)) {
                    break;
                }
            }
        }
        if (cur_epoch == seen_epoch && !stop_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this, seen_epoch]() {
                return epoch_seq_.load(std::memory_order_acquire) != seen_epoch ||
                       stop_.load(std::memory_order_acquire);
            });
            cur_epoch = epoch_seq_.load(std::memory_order_acquire);
        }
        if (stop_.load(std::memory_order_acquire) && cur_epoch == seen_epoch) {
            return;
        }
        seen_epoch = cur_epoch;

        const size_t n_tasks = cur_tasks_.size();
        for (;;) {
            const size_t ti = next_task_.fetch_add(1u, std::memory_order_relaxed);
            if (ti >= n_tasks) {
                break;
            }
            const CpuExpertTask& task = cur_tasks_[ti];
            const size_t m = task.token_rows.size();
            float* partial = task_partials_[ti].data();
            if (m == 0u || !task.slab_ptr || !task.z_in || task.gate_weights.size() < m) {
                std::fill_n(partial, m * cur_latent_dim_, 0.0f);
                continue;
            }
            local_z.resize(m * cur_latent_dim_);
            local_rows.resize(m);
            for (size_t r = 0; r < m; ++r) {
                const uint32_t row = task.token_rows[r];
                local_rows[r] = static_cast<uint32_t>(r);
                if (row < cur_batch_rows_) {
                    std::memcpy(
                        local_z.data() + r * cur_latent_dim_,
                        task.z_in + static_cast<size_t>(row) * cur_latent_dim_,
                        static_cast<size_t>(cur_latent_dim_) * sizeof(float));
                } else {
                    std::fill_n(local_z.data() + r * cur_latent_dim_, cur_latent_dim_, 0.0f);
                }
            }
            std::fill_n(partial, m * cur_latent_dim_, 0.0f);
            cpu_moe_expert_forward(
                task.slab_ptr,
                task.entry,
                local_z.data(),
                local_rows.data(),
                task.gate_weights.data(),
                static_cast<uint32_t>(m),
                cur_latent_dim_,
                cur_hidden_dim_,
                cur_clamp_scale_,
                partial,
                cur_e8p_tab_);
        }

        if (remaining_workers_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            if (cur_host_combined_out_ != nullptr && cur_batch_rows_ > 0u && cur_latent_dim_ > 0u) {
                const size_t total_out = static_cast<size_t>(cur_batch_rows_) * cur_latent_dim_;
                std::fill_n(cur_host_combined_out_, total_out, 0.0f);
                for (size_t ti = 0; ti < n_tasks; ++ti) {
                    const CpuExpertTask& task = cur_tasks_[ti];
                    const float* src = task_partials_[ti].data();
                    for (size_t r = 0; r < task.token_rows.size(); ++r) {
                        const uint32_t row = task.token_rows[r];
                        if (row >= cur_batch_rows_) {
                            continue;
                        }
                        float*       dst  = cur_host_combined_out_ + static_cast<size_t>(row) * cur_latent_dim_;
                        const float* srow = src + r * cur_latent_dim_;
                        for (uint32_t d = 0; d < cur_latent_dim_; ++d) {
                            dst[d] += srow[d];
                        }
                    }
                }
            }
            JoinWord*      jw = cur_join_word_;
            const uint64_t ep = cur_target_epoch_;
            {
                std::lock_guard<std::mutex> lk(mu_);
                in_flight_.store(false, std::memory_order_release);
            }
            done_cv_.notify_all();
            if (jw != nullptr) {
                jw->complete_one(ep);
            }
        }
    }
}

} // namespace strata::nemochonk
