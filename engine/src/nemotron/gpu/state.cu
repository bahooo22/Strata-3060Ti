// gpu: batch cap, prefix snapshot/resume, vram report

#include "internal.hpp"

namespace strata::nemotron {

void GpuForward::set_batch_cap(int n) {
    batch_cap_ = n;
    if (impl_) impl_->batch_cap = n;
}

void GpuForward::save_prefix_snapshot(const int32_t* tokens, int64_t n) {
    if (!impl_ || n <= 0) return;
    Impl& I = *impl_;
    I.sync();
    const size_t nc = (size_t)I.mamba_slots * (size_t)I.conv_state_per;
    const size_t ns = (size_t)I.mamba_slots * (size_t)I.ssm_state_per;
    I.snap_conv.resize(nc);
    I.snap_ssm.resize(ns);
    if (nc) cu(cudaMemcpy(I.snap_conv.data(), I.d_conv_st, nc * sizeof(float), cudaMemcpyDeviceToHost), "snap conv");
    if (ns) cu(cudaMemcpy(I.snap_ssm.data(), I.d_ssm_st, ns * sizeof(float), cudaMemcpyDeviceToHost), "snap ssm");
    I.snap_tokens.assign(tokens, tokens + n);
    I.snap_pos = n;
}

int64_t GpuForward::try_resume_prefix(const int32_t* tokens, int64_t n) {
    if (!impl_ || n <= 0) return 0;
    Impl& I = *impl_;
    const int64_t m = I.snap_pos;
    if (m <= 0 || n < m || (int64_t)I.snap_tokens.size() != m) return 0;
    if (std::memcmp(I.snap_tokens.data(), tokens, (size_t)m * sizeof(int32_t)) != 0) return 0;
    const size_t nc = (size_t)I.mamba_slots * (size_t)I.conv_state_per;
    const size_t ns = (size_t)I.mamba_slots * (size_t)I.ssm_state_per;
    if (nc) cu(cudaMemcpyAsync(I.d_conv_st, I.snap_conv.data(), nc * sizeof(float), cudaMemcpyHostToDevice, I.st), "restore conv");
    if (ns) cu(cudaMemcpyAsync(I.d_ssm_st, I.snap_ssm.data(), ns * sizeof(float), cudaMemcpyHostToDevice, I.st), "restore ssm");
    pos_ = m;
    I.pos = m;
    return m;
}

std::string GpuForward::vram_report() const {    if (!impl_) return "";
    const Impl& I = *impl_;
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "gpu: dense %.1f MiB, kv %.1f MiB (max_ctx %lld), slots %lld x %.2f MiB = %.1f MiB; free at init %.0f MiB of %.0f MiB; hits %llu misses %llu; pinned moe layers %d",
                  I.dense_bytes / 1048576.0, I.kv_bytes / 1048576.0, (long long)I.max_ctx, (long long)I.n_slots,
                  I.slot_bytes / 1048576.0, I.slots_bytes / 1048576.0, I.slices_free_b / 1048576.0,
                  I.slices_total_b / 1048576.0, (unsigned long long)I.hits, (unsigned long long)I.misses,
                  I.pinned_moe_layers);
    return buf;
}
}  // namespace strata::nemotron
