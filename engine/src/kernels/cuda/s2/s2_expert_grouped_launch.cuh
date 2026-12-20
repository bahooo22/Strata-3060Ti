// s2: part of the s2_expert_grouped monolith: the A/B path selection (STRATA_OLD_GROUPED), the scratch and alignment queries and the per-hit launch helpers for gu, swiglu-q8 and down (monolith lines 517-644)
// s2_expert_grouped_launch.cuh - part of the s2_expert_grouped monolith: the A/B path selection (STRATA_OLD_GROUPED), the scratch and alignment queries and the per-hit launch helpers for gu, swiglu-q8 and down (monolith lines 517-644)

#pragma once

constexpr int THREADS = 256;

void check(const char* who, void* stream) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s launch: %s\n", who, cudaGetErrorString(e));
        std::exit(1);
    }
    // Deliberately NOT synchronising for a non-null stream: this is called once per layer from a captured
    // graph's worth of work, and `finish()`'s null-stream sync in `s_gemv.cu` is the pattern that made a whole
    // round of measurements the driver's cost instead of the kernel's (Memory/ERRORS.md RC-7).
    (void) stream;
}

// The previous kernels stay selectable for A/B - `STRATA_OLD_GROUPED=1` in the environment, or
// `moe_grouped_select_old` (the parity test runs both in one process).  The environment is read once, on first use;
// the choice is made at each launch, so a captured graph keeps the kernels it was captured with.
std::atomic<int> g_select_old{-1};
// Which kernels the last launch of an entry point used: 1 = new, 0 = previous, -1 = none since the last query.
std::atomic<int> g_last_path{-1};

bool old_kernels() {
    const int s = g_select_old.load(std::memory_order_relaxed);
    if (s >= 0) return s != 0;
    static const bool env = [] {
        const char* e = std::getenv("STRATA_OLD_GROUPED");
        return e != nullptr && e[0] == '1';
    }();
    return env;
}

// `STRATA_GROUPED_PAIR_MIN_HITS=N`: the per-hit path keeps the previous one-warp-per-row kernels below N hits of
// capacity.  The new per-hit kernels launch half the warps (two rows each), so one hit's gate/up is 80 blocks - fewer
// than an RTX 5090's SMs - and whether that costs time at one to three hits is what `--bench` measures.  Bitwise
// the same either way; default 0 (always the new kernels).  Ignored while `moe_grouped_select_old` forces a choice.
long long pair_min_hits() {
    if (g_select_old.load(std::memory_order_relaxed) >= 0) return 0;
    static const long long n = [] {
        const char* e = std::getenv("STRATA_GROUPED_PAIR_MIN_HITS");
        return e != nullptr ? std::atoll(e) : 0LL;
    }();
    return n;
}

// The new kernels read the activations as aligned words (`load_x_chunk`), so they need 4-byte aligned activation
// rows - the input's and the intermediate's in `scratch`; the per-hit ones also read a blob's codes as uint2, which
// needs an 8-byte aligned arena and slot size (the grouped kernels above already did).  Anything else keeps the
// previous kernels rather than issuing a misaligned load.
bool new_grouped(const void* x_q8_0, const void* scratch) {
    const bool fast = !old_kernels() && ((uintptr_t) x_q8_0 & 3) == 0 && ((uintptr_t) scratch & 3) == 0;
    g_last_path.store(fast ? 1 : 0, std::memory_order_relaxed);
    return fast;
}

bool new_hit(const void* blob_base, long long blob_bytes, const void* x_q8_0, const void* scratch, long long cap) {
    const bool fast = new_grouped(x_q8_0, scratch) && ((uintptr_t) blob_base & 7) == 0 && (blob_bytes & 7) == 0 &&
                      cap >= pair_min_hits();
    g_last_path.store(fast ? 1 : 0, std::memory_order_relaxed);
    return fast;
}

// The per-hit path's two projections, previous or new kernels (one warp per row, or per pair of rows).
void launch_hit_gu(bool fast, const uint8_t* blob_base, const int32_t* slot_index, long long blob_bytes,
                   const uint8_t* x_q8_0, const float* x_scales, float* gate_up, long long cap,
                   const int32_t* d_count, const int32_t* dst_index, int tok_div, cudaStream_t cs) {
    const int warps = THREADS / 32;
    if (fast) {
        const long long pairs = cap * (long long) FF;
        gu_pair_kernel<<<(unsigned) ((pairs + warps - 1) / warps), THREADS, 0, cs>>>(
            blob_base, slot_index, blob_bytes, x_q8_0, x_scales, gate_up, (int) cap, d_count, dst_index, tok_div);
    } else {
        const long long rows = cap * 2LL * FF;
        gu_kernel<<<(unsigned) ((rows + warps - 1) / warps), THREADS, 0, cs>>>(
            blob_base, slot_index, blob_bytes, x_q8_0, x_scales, gate_up, (int) cap, d_count, dst_index, tok_div);
    }
}

bool swiglu_q8_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_S2_SWIGLU_Q8");
        return e == nullptr || e[0] != '0';
    }();
    return on;
}

void launch_hit_swiglu_q8(bool fast, float* gate_up, uint8_t* h_q8_0, float* h_scales, long long cap,
                          const float* x_scales, void* stream) {
    cudaStream_t cs = (cudaStream_t) stream;
    const long long pairs = cap * (long long) FF;
    if (fast && x_scales != nullptr && swiglu_q8_on()) {
        const long long n_blocks = pairs >> 5;
        const int warps = THREADS / 32;
        swiglu_quantize_q8_0_scaled_kernel<<<(unsigned) ((n_blocks + warps - 1) / warps), THREADS, 0, cs>>>(
            gate_up, pairs, h_q8_0, h_scales);
        check("moe_hit_grouped_s2/swiglu_q8", stream);
    } else {
#if defined(STRATA_EXPERIMENTAL_SM60)
        if (strata::kernels::fuse_decode()) {
            if (x_scales != nullptr)
                swilu_quantize_q8_0_scaled(gate_up, gate_up + pairs, gate_up, pairs, 1, h_q8_0, h_scales, stream);
            else
                swilu_quantize_q8_0(gate_up, gate_up + pairs, gate_up, pairs, 1, h_q8_0, stream);
        } else
#endif
        {
            swiglu_kernel<<<(unsigned) ((pairs + THREADS - 1) / THREADS), THREADS, 0, cs>>>(gate_up, pairs);
            check("moe_hit_grouped_s2/swiglu", stream);
            if (x_scales != nullptr) quantize_q8_0_scaled(gate_up, h_q8_0, h_scales, pairs, stream);
            else quantize_q8_0(gate_up, h_q8_0, pairs, stream);
        }
    }
}

void launch_hit_down(bool fast, const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                     long long blob_bytes, const uint8_t* h_q8_0, const float* h_scales, float* out, long long cap,
                     const int32_t* d_count, cudaStream_t cs) {
    const int warps = THREADS / 32;
    if (fast) {
        const long long pairs = cap * (long long) (H / 2);
        down_pair_kernel<<<(unsigned) ((pairs + warps - 1) / warps), THREADS, 0, cs>>>(
            blob_base, slot_index, dst_index, blob_bytes, h_q8_0, h_scales, out, (int) cap, d_count);
    } else {
        const long long rows = cap * (long long) H;
        down_kernel<<<(unsigned) ((rows + warps - 1) / warps), THREADS, 0, cs>>>(
            blob_base, slot_index, dst_index, blob_bytes, h_q8_0, h_scales, out, (int) cap, d_count);
    }
}

