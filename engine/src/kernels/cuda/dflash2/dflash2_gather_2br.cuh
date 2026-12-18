// dflash2: its own anonymous namespace - gather_2br_rows_kernel and mtp_qsa_sparse_ids_kernel.

#pragma once

namespace {
__global__ void gather_2br_rows_kernel(const float* __restrict__ fn, int n_prefix, int m, int N, float* __restrict__ out) {
    const int dst_r = blockIdx.x;
    const int br = (dst_r < m) ? 0 : 1;
    const int src_r = br * kDf2Rows + n_prefix + (dst_r - br * m);
    const float* s = fn + (size_t) src_r * (size_t) N;
    float* d = out + (size_t) dst_r * (size_t) N;
    for (int i = threadIdx.x; i < N; i += blockDim.x) d[i] = s[i];
}

__global__ void __launch_bounds__(256) mtp_qsa_sparse_ids_kernel(
    int32_t* __restrict__ steps, const int32_t* __restrict__ qsa_sel_row, int sel_cap,
    int max_sparse, int local_win, int32_t* __restrict__ ids, long long ids_stride,
    const volatile int32_t* floor_cell) {
    __shared__ int32_t cand[2064];
    __shared__ int s_n_sp;
    const int q = blockIdx.y;
    const int tid = threadIdx.x;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    int fl = (floor_cell != nullptr) ? (int) (*floor_cell) : 0;
    if (fl < 0) fl = 0;
    if (fl > n_kv) fl = n_kv;
    const int avail = n_kv - fl;
    int32_t* out = ids + (size_t) q * (size_t) ids_stride;
    if (avail <= local_win + max_sparse || qsa_sel_row == nullptr || sel_cap <= 0 || max_sparse <= 0) {
        for (int j = tid; j < avail; j += 256) out[j] = fl + j;
        __syncthreads();
        if (tid == 0) st[3] = avail;
        return;
    }
    const int local_lo = n_kv - local_win;
    const int cap_c = (sel_cap > 2064) ? 2064 : sel_cap;
    for (int i = tid; i < cap_c; i += 256) cand[i] = qsa_sel_row[i];
    __syncthreads();
    if (tid == 0) {
        int cnt = 0;
        const int sink_end = (fl + 32 < local_lo) ? (fl + 32) : local_lo;
        for (int p = fl; p < sink_end && cnt < max_sparse; ++p) out[cnt++] = p;
        int n_u = 0;
        int32_t prev = sink_end - 1;
        for (int i = 0; i < cap_c; ++i) {
            const int32_t p = cand[i];
            if (p < sink_end || p >= local_lo) continue;
            if (p != prev) { cand[n_u++] = p; prev = p; }
        }
        const int rem = max_sparse - cnt;
        if (n_u <= rem) {
            for (int k = 0; k < n_u; ++k) out[cnt++] = cand[k];
        } else if (rem > 0) {
            const int n_tail = rem / 2;
            const int n_head = rem - n_tail;
            const int head_avail = n_u - n_tail;
            for (int k = 0; k < n_head; ++k) {
                const int idx = (int) (((int64_t) k * head_avail) / n_head);
                out[cnt++] = cand[idx];
            }
            for (int k = head_avail; k < n_u && cnt < max_sparse; ++k) out[cnt++] = cand[k];
        }
        s_n_sp = cnt;
    }
    __syncthreads();
    const int n_sp = s_n_sp;
    for (int j = tid; j < local_win; j += 256) out[n_sp + j] = local_lo + j;
    __syncthreads();
    if (tid == 0) st[3] = n_sp + local_win;
}
}  // namespace
