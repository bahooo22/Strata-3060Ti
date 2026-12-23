// cpu_mxfp4: cpu_mxfp4.cpp
#include "cpu_mxfp4_kernels.cuh"
int nc_auto_cpu_threads() {
#if defined(__linux__)
    const std::vector<int> cpus = affinity_cpus();
    if (!cpus.empty()) {
        const int n = static_cast<int>(cpus.size());
        return std::max(1, n - 3);
    }
#endif
    const int hc = static_cast<int>(std::thread::hardware_concurrency());
    return std::max(1, hc > 4 ? hc - 2 : hc);   // previous default (non-Linux, or the mask could not be read)
}

CpuMxfp4Pool::CpuMxfp4Pool(int num_threads, bool stable, bool q8) : stable_(stable), q8_(q8) {
    use_avx2_ = nc_cpu_has_avx2();
    if (num_threads <= 0) {
        num_threads_ = nc_auto_cpu_threads();
    } else {
        num_threads_ = std::max(1, num_threads);
    }
    workers_.reserve(static_cast<size_t>(num_threads_ - 1));
    for (int t = 1; t < num_threads_; ++t) {
        workers_.emplace_back([this, t]() { worker_loop(t); });
    }
    async_thread_ = std::thread([this]() { async_loop(); });
}

CpuMxfp4Pool::~CpuMxfp4Pool() {
    wait_groups_async();
    stop_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(worker_mu_);
        epoch_.fetch_add(1, std::memory_order_release);
    }
    worker_cv_.notify_all();
    {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_epoch_.fetch_add(1, std::memory_order_release);
    }
    async_cv_.notify_all();
    if (async_thread_.joinable()) async_thread_.join();
    for (auto& w : workers_) if (w.joinable()) w.join();
}

void CpuMxfp4Pool::async_loop() {
    uint64_t seen = 0;
    while (true) {
        uint64_t cur = async_epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            bool woke = false;
            for (int spin = 0; spin < 2000; ++spin) {
                cur = async_epoch_.load(std::memory_order_acquire);
                if (cur != seen) { woke = true; break; }
                cpu_relax();
            }
            if (!woke && !stop_.load(std::memory_order_acquire)) {
                const auto yield_start = std::chrono::steady_clock::now();
                for (int y = 0; ; ++y) {
                    std::this_thread::yield();
                    cur = async_epoch_.load(std::memory_order_acquire);
                    if (cur != seen) { woke = true; break; }
                    if (stop_.load(std::memory_order_acquire)) break;
                    if ((y & 63) == 63 &&
                        std::chrono::steady_clock::now() - yield_start >= std::chrono::milliseconds(5)) {
                        break;
                    }
                }
            }
            if (!woke) {
                if (stop_.load(std::memory_order_acquire)) break;
                std::unique_lock<std::mutex> lk(async_mu_);
                async_sleeping_.fetch_add(1, std::memory_order_seq_cst);
                async_cv_.wait(lk, [&]() {
                    return async_epoch_.load(std::memory_order_seq_cst) != seen ||
                           stop_.load(std::memory_order_seq_cst);
                });
                async_sleeping_.fetch_sub(1, std::memory_order_relaxed);
                cur = async_epoch_.load(std::memory_order_acquire);
                if (cur == seen && stop_.load(std::memory_order_acquire)) break;
            }
        }
        seen = cur;
        if (stop_.load(std::memory_order_acquire)) break;
        run_groups(async_groups_, async_n_groups_, async_latent_all_, async_out_,
                   async_n_tokens_, async_latent_dim_, async_inter_dim_, async_clamp_);
        async_done_.store(true, std::memory_order_release);
    }
}

void CpuMxfp4Pool::start_groups_async(const CpuExpertGroup* groups, int n_groups,
                                      const float* latent_in_all, float* out_accum, int n_tokens,
                                      int latent_dim, int inter_dim, float clamp_scale) {
    if (n_groups <= 0) {
        async_done_.store(true, std::memory_order_release);
        return;
    }
    async_groups_ = groups;
    async_n_groups_ = n_groups;
    async_latent_all_ = latent_in_all;
    async_out_ = out_accum;
    async_n_tokens_ = n_tokens;
    async_latent_dim_ = latent_dim;
    async_inter_dim_ = inter_dim;
    async_clamp_ = clamp_scale;
    async_done_.store(false, std::memory_order_release);
    async_epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (async_sleeping_.load(std::memory_order_seq_cst) > 0) {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_cv_.notify_one();
    }
}

void CpuMxfp4Pool::wait_groups_async() {
    while (!async_done_.load(std::memory_order_acquire)) {
        for (int spin = 0; spin < 1000; ++spin) {
            if (async_done_.load(std::memory_order_acquire)) return;
            cpu_relax();
        }
        std::this_thread::yield();
    }
}

void CpuMxfp4Pool::worker_loop(int tid) {
    uint64_t seen = 0;
    while (true) {
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            bool woke = false;
            for (int spin = 0; spin < 2000; ++spin) {
                cur = epoch_.load(std::memory_order_acquire);
                if (cur != seen) { woke = true; break; }
                cpu_relax();
            }
            if (!woke && !stop_.load(std::memory_order_acquire)) {
                const auto yield_start = std::chrono::steady_clock::now();
                for (int y = 0; ; ++y) {
                    std::this_thread::yield();
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) { woke = true; break; }
                    if (stop_.load(std::memory_order_acquire)) break;
                    if ((y & 63) == 63 &&
                        std::chrono::steady_clock::now() - yield_start >= std::chrono::milliseconds(5)) {
                        break;
                    }
                }
            }
            if (!woke) {
                if (stop_.load(std::memory_order_acquire)) break;
                std::unique_lock<std::mutex> lk(worker_mu_);
                sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                worker_cv_.wait(lk, [&]() {
                    return epoch_.load(std::memory_order_seq_cst) != seen ||
                           stop_.load(std::memory_order_seq_cst);
                });
                sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
                cur = epoch_.load(std::memory_order_acquire);
                if (cur == seen && stop_.load(std::memory_order_acquire)) break;
            }
        }
        seen = cur;
        if (stop_.load(std::memory_order_acquire)) break;
        run_single_range(tid);
        done_count_.fetch_add(1, std::memory_order_release);
    }
}

void CpuMxfp4Pool::run_single_range(int tid) {
    const int p = phase_.load(std::memory_order_relaxed);
    const int n_groups = cur_n_groups_;
    const int H = cur_latent_dim_;
    const int I = cur_inter_dim_;
    const size_t w1_pstride = static_cast<size_t>(H >> 1);
    const size_t w1_sstride = static_cast<size_t>(H >> 5);
    const size_t w2_pstride = static_cast<size_t>(I >> 1);
    const size_t w2_sstride = static_cast<size_t>(I >> 5);
    const size_t q8_per_H = static_cast<size_t>(H >> 6);
    const size_t q8_per_I = static_cast<size_t>(I >> 6);

    if (p == 0) {
        constexpr int TILE = 64;
        const int tiles_per_grp = (I + TILE - 1) / TILE;
        const int total_work = n_groups * tiles_per_grp;
        std::vector<strata::quant::sk::BlockQ8_1_G64> qx_grp;
        std::vector<float> sk_tile_out;
        while (true) {
            int w = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (w >= total_work) break;
            int g_i = w / tiles_per_grp;
            int r0  = (w % tiles_per_grp) * TILE;
            int r1  = std::min(r0 + TILE, I);
            const auto& grp = cur_groups_[g_i];
            const int cnt = grp.count;
            const int ioff = grp_inter_off_[g_i];

#if defined(NC_HAVE_AVX2_TU)
            if(use_q8_){
                const CpuQ8* x[8];
                for(int j=0;j<cnt;j++)x[j]=q8_input_.data()+grp.token_idx[j]*(H/32);
                for(int r=r0;r<r1;r++){
                    float y[8];
                    dot_cpu_q8(grp.w1_packed+r*w1_pstride,grp.w1_scale+r*w1_sstride,x,cnt,H/32,y);
                    for(int j=0;j<cnt;j++)inter_buf_[size_t(ioff+j)*I+r]=clamped_relu2_scalar(y[j],cur_clamp_);
                }
                for(int j=0;j<cnt;j++){
                    size_t k=size_t(ioff+j)*I+r0;
                    pack_cpu_q8(inter_buf_.data()+k,q8_inter_.data()+k/32,r1-r0);
                }
                continue;
            }
#endif
            if (grp.fmt == ExpertFmt::MXFP4) {
                if (cnt == 1) {
                    const float* x = cur_latent_all_ + static_cast<size_t>(grp.token_idx[0]) * H;
                    float* dst = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        float o4[4];
                        mxfp4_gemv_4rows(
                            use_avx2_,
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride, w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, w1_sstride,
                            x, H, o4);
                        dst[r + 0] = clamped_relu2_scalar(o4[0], cur_clamp_);
                        dst[r + 1] = clamped_relu2_scalar(o4[1], cur_clamp_);
                        dst[r + 2] = clamped_relu2_scalar(o4[2], cur_clamp_);
                        dst[r + 3] = clamped_relu2_scalar(o4[3], cur_clamp_);
                    }
                    for (; r < r1; ++r) {
                        dst[r] = clamped_relu2_scalar(
                            mxfp4_dot_f32_avx2(grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                                               grp.w1_scale  + static_cast<size_t>(r) * w1_sstride, x, H),
                            cur_clamp_);
                    }
                } else {
                    const float* x_ptrs[8];
                    for (int m = 0; m < cnt; ++m) x_ptrs[m] = cur_latent_all_ + static_cast<size_t>(grp.token_idx[m]) * H;
                    float om[8];
                    for (int r = r0; r < r1; ++r) {
                        mxfp4_row_multi_tok(
                            use_avx2_,
                            grp.w1_packed + static_cast<size_t>(r) * w1_pstride,
                            grp.w1_scale  + static_cast<size_t>(r) * w1_sstride,
                            x_ptrs, cnt, H, om);
                        for (int m = 0; m < cnt; ++m) {
                            inter_buf_[static_cast<size_t>(ioff + m) * I + r] = clamped_relu2_scalar(om[m], cur_clamp_);
                        }
                    }
                }
            } else if (grp.fmt == ExpertFmt::KQUANT) {
                const size_t rb = nc_qtype_row_bytes(grp.w1_qtype, H);
                const size_t kq_per_H = static_cast<size_t>(H >> 5);
                const NcCpuActQ8_1* act_ptrs[8];
                for (int m = 0; m < cnt; ++m) {
                    act_ptrs[m] = kq_x_q8_.data() + static_cast<size_t>(grp.token_idx[m]) * kq_per_H;
                }
                float om[8];
                for (int r = r0; r < r1; ++r) {
                    nc_kquant_row_multi_tok_cpu(grp.w1_qtype, grp.w1_packed + static_cast<size_t>(r) * rb, act_ptrs, cnt, H, om);
                    for (int m = 0; m < cnt; ++m) {
                        inter_buf_[static_cast<size_t>(ioff + m) * I + r] = clamped_relu2_scalar(om[m], cur_clamp_);
                    }
                }
            } else {
                // Strata native S4_K / S3_K / S2_K with fwht64 + Q8_1_G64 (uses multi-token gemm_sk_q8_1 for cnt>1!)
                auto code = fmt_to_sk(grp.fmt);
                const size_t row_bytes = static_cast<size_t>(H / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(code);
                const int nrows = r1 - r0;
                if (cnt == 1) {
                    const auto* qx = sk_x_q8_.data() + static_cast<size_t>(grp.token_idx[0]) * q8_per_H;
                    float* dst = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    for (int r = r0; r < r1; ++r) {
                        float v = strata::quant::sk::dot_sk_q8_1_row(
                            grp.w1_packed + static_cast<size_t>(r) * row_bytes, code, qx, static_cast<size_t>(H));
                        dst[r] = clamped_relu2_scalar(v, cur_clamp_);
                    }
                } else {
                    qx_grp.resize(static_cast<size_t>(cnt) * q8_per_H);
                    for (int m = 0; m < cnt; ++m) {
                        std::memcpy(qx_grp.data() + static_cast<size_t>(m) * q8_per_H,
                                    sk_x_q8_.data() + static_cast<size_t>(grp.token_idx[m]) * q8_per_H,
                                    q8_per_H * sizeof(strata::quant::sk::BlockQ8_1_G64));
                    }
                    sk_tile_out.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nrows));
                    strata::quant::sk::gemm_sk_q8_1(
                        grp.w1_packed + static_cast<size_t>(r0) * row_bytes,
                        code, qx_grp.data(), sk_tile_out.data(),
                        static_cast<size_t>(nrows), static_cast<size_t>(H), static_cast<size_t>(cnt));
                    for (int m = 0; m < cnt; ++m) {
                        float* dst = inter_buf_.data() + static_cast<size_t>(ioff + m) * I + r0;
                        const float* src = sk_tile_out.data() + static_cast<size_t>(m) * nrows;
                        for (int j = 0; j < nrows; ++j) dst[j] = clamped_relu2_scalar(src[j], cur_clamp_);
                    }
                }
            }
        }
    } else if (p == 2) {
        const size_t kq_per_I = static_cast<size_t>(I >> 5);
        while (true) {
            int idx = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= cur_total_group_toks_) break;
            nc_quant_f32_to_q8_1_cpu(
                inter_buf_.data() + static_cast<size_t>(idx) * I,
                kq_inter_q8_.data() + static_cast<size_t>(idx) * kq_per_I, I);
        }
    } else if (p == 3) {
        const size_t out_elems = static_cast<size_t>(cur_n_tokens_) * static_cast<size_t>(H);
        const size_t span = (out_elems + static_cast<size_t>(num_threads_) - 1) / static_cast<size_t>(num_threads_);
        const size_t i0 = std::min(static_cast<size_t>(tid) * span, out_elems);
        const size_t i1 = std::min(i0 + span, out_elems);
        for (size_t b = i0; b < i1; b += 256) {
            const size_t e = std::min(b + 256, i1);
            for (int t = 0; t < num_threads_; ++t) {
                const float* src = tls_out_.data() + static_cast<size_t>(t) * out_elems;
                for (size_t i = b; i < e; ++i) cur_out_[i] += src[i];
            }
        }
    } else {
        constexpr int TILE = 32;
        const int tiles_per_grp = (H + TILE - 1) / TILE;
        const int total_work = n_groups * tiles_per_grp;
        float* my_out = nullptr;
        if (!stable_) {
            size_t span = static_cast<size_t>(cur_n_tokens_) * H;
            my_out = tls_out_.data() + static_cast<size_t>(tid) * span;
            std::memset(my_out, 0, span * sizeof(float));
        }

        std::vector<float> rot_tmp;
        std::vector<strata::quant::sk::BlockQ8_1_G64> qi_tmp;
        std::vector<float> sk_tile_out;
        int cached_sk_grp = -1;

        while (true) {
            int w = next_work_.fetch_add(1, std::memory_order_relaxed);
            if (w >= total_work) break;
            int g_i = w / tiles_per_grp;
            int r0  = (w % tiles_per_grp) * TILE;
            int r1  = std::min(r0 + TILE, H);
            const auto& grp = cur_groups_[g_i];
            const int cnt = grp.count;
            const int ioff = grp_inter_off_[g_i];

#if defined(NC_HAVE_AVX2_TU)
            if(use_q8_){
                const CpuQ8* x[8];
                for(int j=0;j<cnt;j++)x[j]=q8_inter_.data()+size_t(ioff+j)*(I/32);
                for(int r=r0;r<r1;r++){
                    float y[8];
                    dot_cpu_q8(grp.w2_packed+r*w2_pstride,grp.w2_scale+r*w2_sstride,x,cnt,I/32,y);
                    for(int j=0;j<cnt;j++)partial_[size_t(ioff+j)*H+r]=y[j]*grp.weight[j];
                }
                continue;
            }
#endif
            if (grp.fmt == ExpertFmt::MXFP4) {
                if (cnt == 1) {
                    const float* x = inter_buf_.data() + static_cast<size_t>(ioff) * I;
                    float* dst = stable_ ? partial_.data()+size_t(ioff)*H : my_out + size_t(grp.token_idx[0])*H;
                    const float wt = grp.weight[0];
                    int r = r0;
                    for (; r + 3 < r1; r += 4) {
                        float o4[4];
                        mxfp4_gemv_4rows(
                            use_avx2_,
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride, w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, w2_sstride,
                            x, I, o4);
                        dst[r + 0] += o4[0] * wt;
                        dst[r + 1] += o4[1] * wt;
                        dst[r + 2] += o4[2] * wt;
                        dst[r + 3] += o4[3] * wt;
                    }
                    for (; r < r1; ++r) {
                        dst[r] += mxfp4_dot_f32_avx2(
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride, x, I) * wt;
                    }
                } else {
                    const float* x_ptrs[8];
                    for (int m = 0; m < cnt; ++m) x_ptrs[m] = inter_buf_.data() + static_cast<size_t>(ioff + m) * I;
                    float om[8];
                    for (int r = r0; r < r1; ++r) {
                        mxfp4_row_multi_tok(
                            use_avx2_,
                            grp.w2_packed + static_cast<size_t>(r) * w2_pstride,
                            grp.w2_scale  + static_cast<size_t>(r) * w2_sstride,
                            x_ptrs, cnt, I, om);
                        for (int m = 0; m < cnt; ++m) {
                            (stable_ ? partial_[size_t(ioff+m)*H+r] : my_out[size_t(grp.token_idx[m])*H+r]) += om[m] * grp.weight[m];
                        }
                    }
                }
            } else if (grp.fmt == ExpertFmt::KQUANT) {
                const size_t rb = nc_qtype_row_bytes(grp.w2_qtype, I);
                const size_t kq_per_I = static_cast<size_t>(I >> 5);
                const NcCpuActQ8_1* act_ptrs[8];
                for (int m = 0; m < cnt; ++m) {
                    act_ptrs[m] = kq_inter_q8_.data() + static_cast<size_t>(ioff + m) * kq_per_I;
                }
                float om[8];
                for (int r = r0; r < r1; ++r) {
                    nc_kquant_row_multi_tok_cpu(grp.w2_qtype, grp.w2_packed + static_cast<size_t>(r) * rb, act_ptrs, cnt, I, om);
                    for (int m = 0; m < cnt; ++m) {
                        my_out[static_cast<size_t>(grp.token_idx[m]) * H + r] += om[m] * grp.weight[m];
                    }
                }
            } else {
                auto code = fmt_to_sk(grp.fmt);
                const size_t row_bytes = static_cast<size_t>(I / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(code);
                if (cached_sk_grp != g_i) {
                    rot_tmp.resize(static_cast<size_t>(I));
                    qi_tmp.resize(static_cast<size_t>(cnt) * q8_per_I);
                    for (int m = 0; m < cnt; ++m) {
                        const float* xm = inter_buf_.data() + static_cast<size_t>(ioff + m) * I;
                        strata::quant::sk::fwht64_f32(xm, rot_tmp.data(), static_cast<size_t>(I));
                        strata::quant::sk::quantize_q8_1_g64(rot_tmp.data(), qi_tmp.data() + static_cast<size_t>(m) * q8_per_I, static_cast<size_t>(I));
                    }
                    cached_sk_grp = g_i;
                }
                const int nrows = r1 - r0;
                if (cnt == 1) {
                    float* dst = stable_ ? partial_.data()+size_t(ioff)*H : my_out + size_t(grp.token_idx[0])*H;
                    const float wt = grp.weight[0];
                    for (int r = r0; r < r1; ++r) {
                        float v = strata::quant::sk::dot_sk_q8_1_row(
                            grp.w2_packed + static_cast<size_t>(r) * row_bytes, code, qi_tmp.data(), static_cast<size_t>(I));
                        dst[r] += v * wt;
                    }
                } else {
                    sk_tile_out.resize(static_cast<size_t>(cnt) * static_cast<size_t>(nrows));
                    strata::quant::sk::gemm_sk_q8_1(
                        grp.w2_packed + static_cast<size_t>(r0) * row_bytes,
                        code, qi_tmp.data(), sk_tile_out.data(),
                        static_cast<size_t>(nrows), static_cast<size_t>(I), static_cast<size_t>(cnt));
                    for (int m = 0; m < cnt; ++m) {
                        float* dst = (stable_ ? partial_.data()+size_t(ioff+m)*H : my_out+size_t(grp.token_idx[m])*H)+r0;
                        const float* src = sk_tile_out.data() + static_cast<size_t>(m) * nrows;
                        const float wt = grp.weight[m];
                        for (int j = 0; j < nrows; ++j) dst[j] += src[j] * wt;
                    }
                }
            }
        }
    }
}

void CpuMxfp4Pool::run_groups(const CpuExpertGroup* groups, int n_groups,
                              const float* latent_in_all, float* out_accum, int n_tokens,
                              int latent_dim, int inter_dim, float clamp_scale) {
    if (n_groups <= 0) return;
    cur_groups_ = groups;
    cur_n_groups_ = n_groups;
    cur_latent_all_ = latent_in_all;
    cur_out_ = out_accum;
    cur_n_tokens_ = n_tokens;
    cur_latent_dim_ = latent_dim;
    cur_inter_dim_ = inter_dim;
    cur_clamp_ = clamp_scale;

    grp_inter_off_.resize(static_cast<size_t>(n_groups));
    int total_toks = 0;
    has_sk_groups_ = false;
    has_kq_groups_ = false;
    for (int g = 0; g < n_groups; ++g) {
        grp_inter_off_[static_cast<size_t>(g)] = total_toks;
        total_toks += groups[g].count;
        if (groups[g].fmt == ExpertFmt::KQUANT) has_kq_groups_ = true;
        else if (groups[g].fmt != ExpertFmt::MXFP4) has_sk_groups_ = true;
    }
    cur_total_group_toks_ = total_toks;

    if (has_sk_groups_) {
        const size_t q8_per_H = static_cast<size_t>(latent_dim >> 6);
        sk_x_q8_.resize(static_cast<size_t>(n_tokens) * q8_per_H);
        std::vector<float> rot(static_cast<size_t>(latent_dim));
        for (int t = 0; t < n_tokens; ++t) {
            strata::quant::sk::fwht64_f32(latent_in_all + static_cast<size_t>(t) * latent_dim, rot.data(), static_cast<size_t>(latent_dim));
            strata::quant::sk::quantize_q8_1_g64(rot.data(), sk_x_q8_.data() + static_cast<size_t>(t) * q8_per_H, static_cast<size_t>(latent_dim));
        }
    }
    if (has_kq_groups_) {
        const size_t kq_per_H = static_cast<size_t>(latent_dim >> 5);
        kq_x_q8_.resize(static_cast<size_t>(n_tokens) * kq_per_H);
        for (int t = 0; t < n_tokens; ++t) {
            nc_quant_f32_to_q8_1_cpu(latent_in_all + static_cast<size_t>(t) * latent_dim,
                                     kq_x_q8_.data() + static_cast<size_t>(t) * kq_per_H, latent_dim);
        }
        const size_t kq_per_I = static_cast<size_t>(inter_dim >> 5);
        const size_t need_ki = static_cast<size_t>(total_toks) * kq_per_I;
        if (kq_inter_q8_.size() < need_ki) kq_inter_q8_.resize(need_ki);
    }

    const size_t need_inter = static_cast<size_t>(total_toks) * static_cast<size_t>(inter_dim);
    if (inter_buf_.size() < need_inter) inter_buf_.resize(need_inter);
    const size_t need_tls = static_cast<size_t>(num_threads_) * static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim);
    if (!stable_ && tls_out_.size() < need_tls) tls_out_.resize(need_tls);

#if defined(NC_HAVE_AVX2_TU)
    use_q8_ = stable_ && q8_ && use_avx2_ && !has_sk_groups_ && !(latent_dim%32) && !(inter_dim%32);
    if(use_q8_){
        q8_input_.resize(size_t(n_tokens)*latent_dim/32);
        if(q8_inter_.size()<need_inter/32)q8_inter_.resize(need_inter/32);
        pack_cpu_q8(latent_in_all,q8_input_.data(),n_tokens*latent_dim);
    }
#endif
    auto run_phase = [&](int ph) {
        phase_.store(ph, std::memory_order_relaxed);
        next_work_.store(0, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_release);
        if (num_threads_ > 1) {
            epoch_.fetch_add(1, std::memory_order_seq_cst);
            if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
                std::lock_guard<std::mutex> lk(worker_mu_);
                worker_cv_.notify_all();
            }
        }
        run_single_range(0);
        while (done_count_.load(std::memory_order_acquire) < num_threads_ - 1) {
            cpu_relax();
        }
    };

    // The Q8 down projection writes every element, unlike the additive float paths.
    if(use_q8_){
        size_t n=size_t(total_toks)*latent_dim;
        if(partial_.size()<n)partial_.resize(n);
    }else if(stable_) partial_.assign(size_t(total_toks)*latent_dim,0.f);
    run_phase(0);
    if (has_kq_groups_) {
        if (total_toks >= 4 && num_threads_ > 1) {
            run_phase(2);
        } else {
            const size_t kq_per_I = static_cast<size_t>(inter_dim >> 5);
            for (int i = 0; i < total_toks; ++i) {
                nc_quant_f32_to_q8_1_cpu(inter_buf_.data() + static_cast<size_t>(i) * inter_dim,
                                         kq_inter_q8_.data() + static_cast<size_t>(i) * kq_per_I, inter_dim);
            }
        }
    }
    run_phase(1);
    if(stable_){
        for(int g=0;g<n_groups;g++) for(int j=0;j<groups[g].count;j++){
            auto dst=out_accum+size_t(groups[g].token_idx[j])*latent_dim;
            auto src=partial_.data()+size_t(grp_inter_off_[g]+j)*latent_dim;
            for(int h=0;h<latent_dim;h++) dst[h]+=src[h];
        }
        return;
    }

    const size_t out_elems = static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim);
    if (out_elems >= 4096 && num_threads_ > 1) {
        run_phase(3);
    } else {
        for (int t = 0; t < num_threads_; ++t) {
            const float* src = tls_out_.data() + static_cast<size_t>(t) * out_elems;
            for (size_t i = 0; i < out_elems; ++i) out_accum[i] += src[i];
        }
    }
}

void CpuMxfp4Pool::run_tasks(const CpuExpertTask* tasks, int n_tasks,
                             float* out_accum, int n_tokens,
                             int latent_dim, int inter_dim, float clamp_scale) {
    if (n_tasks <= 0) return;
    std::vector<CpuExpertGroup> grps(static_cast<size_t>(n_tasks));
    std::vector<float> lat(static_cast<size_t>(n_tokens) * static_cast<size_t>(latent_dim), 0.0f);
    for (int i = 0; i < n_tasks; ++i) {
        std::memcpy(lat.data() + static_cast<size_t>(tasks[i].token_idx) * latent_dim, tasks[i].latent_in, static_cast<size_t>(latent_dim) * 4);
        grps[static_cast<size_t>(i)].fmt = ExpertFmt::MXFP4;
        grps[static_cast<size_t>(i)].w1_packed = tasks[i].w1_packed;
        grps[static_cast<size_t>(i)].w1_scale  = tasks[i].w1_scale;
        grps[static_cast<size_t>(i)].w2_packed = tasks[i].w2_packed;
        grps[static_cast<size_t>(i)].w2_scale  = tasks[i].w2_scale;
        grps[static_cast<size_t>(i)].count = 1;
        grps[static_cast<size_t>(i)].token_idx[0] = tasks[i].token_idx;
        grps[static_cast<size_t>(i)].weight[0] = tasks[i].weight;
    }
    run_groups(grps.data(), n_tasks, lat.data(), out_accum, n_tokens, latent_dim, inter_dim, clamp_scale);
}

}  // namespace strata::nemochonk
