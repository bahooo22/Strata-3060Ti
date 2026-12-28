// gpu: cpu lane - miss experts computed by the CPU pool (STRATA_NEMO_CPU_LANE)
//
// qwen4's cpu-expert lane for the nemotron missing experts: the miss path of decode.cu copies the 5.35 MiB
// expert to the VRAM slot over PCIe (4 copy workers + H2D + wait); the CPU lane instead runs the two IQ4_NL
// matvecs of the expert on a small CPU pool straight from the pack (mmap), using the shared AVX2 rows
// (strata::kernels::cpu::iq4nl256_down_rows, Q8_0 activations), and only the e-float result goes to the GPU.
// A layer usually misses only 1-4 experts, so one expert is split by rows across the pool (s.parts): a single
// thread is DRAM-bandwidth bound (~9 GB/s), the split reaches the dual-channel ceiling instead.
// Off by default: the CPU rows round the activation and the sums differently from the GPU mmvq, so the bits
// change.  STRATA_NEMO_CPU_FRAC decides the share of the (layer, expert) keys that take this lane.

#include "cpu_lane.hpp"

#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "geometry/geometry.hpp"
#include "weights/weights.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/types.hpp"

namespace strata::nemotron::cpu_lane {
namespace {

constexpr int kJudge = 20;    // ggml's IQ4_NL (type 20)
constexpr int kMaxBatch = 16;

struct Job {
    int il;
    int k;       // result slot in the batch
    int part;    // row part of the phase
    int phase;   // 0 = up rows, 1 = down rows
};

struct St {
    const Weights* w = nullptr;
    const Geometry* g = nullptr;
    bool ready = false;
    int frac_pct = 100;
    int e = 0;
    int ff = 0;
    int hbytes = 0;                 // Q8_0 bytes of one ff row
    int parts = 8;                  // row split of one expert across the pool (STRATA_NEMO_CPU_PARTS)
    std::vector<float> xh;          // host activation of the layer in flight (e)
    std::vector<float> out;         // kMaxBatch * e results
    // batch in flight
    int b_il = 0;
    int b_n = 0;
    int b_ex[kMaxBatch] = {};
    std::vector<uint8_t> a8;        // Q8_0 activation of xh (e)
    std::vector<float> ffv;         // kMaxBatch * ff hidden rows
    std::vector<uint8_t> h8;        // kMaxBatch * hbytes
    int phase = 0;
    int tasks_left = 0;
    int batch_pending = 0;
    // pool
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::deque<Job> q;
    bool stop = false;
};

St& st() {
    static St* s = new St();   // never destroyed: the detached workers die with the process, not with a static
    return *s;
}

inline void q8_0_quant(const float* x, uint8_t* y, int n) {
    const int nb = n / 32;
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = strata::quant::fp32_to_fp16(d);
        std::memcpy(y + (size_t)b * 34, &dh, 2);
        int8_t* qs = reinterpret_cast<int8_t*>(y + (size_t)b * 34 + 2);
        for (int i = 0; i < 32; ++i) {
            int v = (int)std::lrintf(xb[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            qs[i] = (int8_t)v;
        }
    }
}

void work_job(St& s, const Job& j) {
    const LayerWeights& lw = s.w->layers[(size_t)j.il];
    const int e = s.e, ff = s.ff;
    if (j.phase == 0) {
        const size_t up_row = strata::quant::row_bytes((int)lw.ffn_up_exps->type, e);
        const uint8_t* up = s.w->file->tensor_data(*lw.ffn_up_exps) + (size_t)s.b_ex[j.k] * (size_t)ff * up_row;
        const int r0 = j.part * ff / s.parts, r1 = (j.part + 1) * ff / s.parts;
        const void* ah[1] = { s.a8.data() };
        float* fo[1] = { s.ffv.data() + (size_t)j.k * (size_t)ff };
        strata::kernels::cpu::iq4nl256_down_rows(up, up_row, e, ah, 1, fo, r0, r1);
    } else {
        const size_t dn_row = strata::quant::row_bytes((int)lw.ffn_down_exps->type, ff);
        const uint8_t* dn = s.w->file->tensor_data(*lw.ffn_down_exps) + (size_t)s.b_ex[j.k] * (size_t)e * dn_row;
        const int r0 = j.part * e / s.parts, r1 = (j.part + 1) * e / s.parts;
        const void* hh[1] = { s.h8.data() + (size_t)j.k * (size_t)s.hbytes };
        float* oo[1] = { s.out.data() + (size_t)j.k * (size_t)e };
        strata::kernels::cpu::iq4nl256_down_rows(dn, dn_row, ff, hh, 1, oo, r0, r1);
    }
}

// Phase switch: the last up part prepares relu(x)^2 and the Q8_0 hidden of every expert of the batch, then
// queues the down parts.  Runs under s.mu.
void after_phase(St& s) {
    if (s.phase == 0) {
        for (int k = 0; k < s.b_n; ++k) {
            float* f = s.ffv.data() + (size_t)k * (size_t)s.ff;
            for (int r = 0; r < s.ff; ++r) {   // nemotron MoE activation: relu(x)^2, not SwiGLU
                const float v = f[r];
                f[r] = v > 0.0f ? v * v : 0.0f;
            }
            q8_0_quant(f, s.h8.data() + (size_t)k * (size_t)s.hbytes, s.ff);
        }
        s.phase = 1;
        s.tasks_left = s.b_n * s.parts;
        for (int k = 0; k < s.b_n; ++k)
            for (int p = 0; p < s.parts; ++p) s.q.push_back(Job{s.b_il, k, p, 1});
        s.cv_work.notify_all();
    } else {
        s.batch_pending = 0;
        s.cv_done.notify_all();
    }
}

void worker_main() {
    St& s = st();
    for (;;) {
        Job j{};
        {
            std::unique_lock<std::mutex> lk(s.mu);
            s.cv_work.wait(lk, [&s] { return s.stop || !s.q.empty(); });
            if (s.q.empty()) return;
            j = s.q.front();
            s.q.pop_front();
        }
        work_job(s, j);
        {
            std::lock_guard<std::mutex> lk(s.mu);
            if (--s.tasks_left == 0) after_phase(s);
        }
    }
}

}  // namespace

void init(const Weights* w, const Geometry* g) {
    St& s = st();
    s.w = w;
    s.g = g;
    const char* on = std::getenv("STRATA_NEMO_CPU_LANE");
    if (on == nullptr || std::atoi(on) == 0 || w == nullptr || g == nullptr) return;
    for (const auto& lw : w->layers) {   // the CPU rows are IQ4_NL's; any other expert format disables the lane
        if (!lw.is_moe) continue;
        if (lw.ffn_up_exps == nullptr || lw.ffn_down_exps == nullptr ||
            (int)lw.ffn_up_exps->type != kJudge || (int)lw.ffn_down_exps->type != kJudge) {
            std::fprintf(stderr, "nemotron cpu lane: off - experts are not IQ4_NL\n");
            return;
        }
    }
    s.e = (int)g->n_embd;
    s.ff = (int)g->expert_ff;
    if (s.e % 32 != 0 || s.ff % 32 != 0 || s.e <= 0) {
        std::fprintf(stderr, "nemotron cpu lane: off - geometry %dx%d is not Q8_0-block aligned\n", s.e, s.ff);
        return;
    }
    s.hbytes = (s.ff / 32) * 34;
    int frac = 100;
    if (const char* fr = std::getenv("STRATA_NEMO_CPU_FRAC")) {
        frac = std::atoi(fr);
        if (frac < 0) frac = 0;
        if (frac > 100) frac = 100;
    }
    if (frac == 0) {
        std::fprintf(stderr, "nemotron cpu lane: off - STRATA_NEMO_CPU_FRAC=0\n");
        return;
    }
    if (const char* pp = std::getenv("STRATA_NEMO_CPU_PARTS")) {
        const int v = std::atoi(pp);
        if (v >= 1 && v <= 16) s.parts = v;
    }
    int nw = 8;
    if (const char* ws = std::getenv("STRATA_NEMO_CPU_WORKERS")) {
        const int v = std::atoi(ws);
        if (v >= 1 && v <= 16) nw = v;
    }
    s.frac_pct = frac;
    s.xh.assign((size_t)s.e, 0.0f);
    s.out.assign((size_t)kMaxBatch * (size_t)s.e, 0.0f);
    s.a8.assign((size_t)(s.e / 32) * 34, 0);
    s.ffv.assign((size_t)kMaxBatch * (size_t)s.ff, 0.0f);
    s.h8.assign((size_t)kMaxBatch * (size_t)s.hbytes, 0);
    for (int i = 0; i < nw; ++i) {
        s.workers.emplace_back(worker_main);
        s.workers.back().detach();
    }
    s.ready = true;
    std::fprintf(stderr, "nemotron cpu lane: on - %d workers, %d parts, frac %d%%, IQ4_NL rows %dx%d (STRATA_NEMO_CPU_LANE)\n",
                 nw, s.parts, frac, s.e, s.ff);
    std::fflush(stderr);
}

bool enabled() { return st().ready; }

bool take_miss(int il, int ex) {
    const St& s = st();
    if (s.frac_pct >= 100) return true;
    uint32_t h = (uint32_t)il * 2654435761u + (uint32_t)ex * 40503u;
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    return (int)(h % 100u) < s.frac_pct;
}

float* host_x() { return st().xh.data(); }

void submit(uint64_t il, const int* ex_list, int n) {
    St& s = st();
    wait();
    if (n <= 0) return;
    if (n > kMaxBatch) n = kMaxBatch;
    q8_0_quant(s.xh.data(), s.a8.data(), s.e);
    std::lock_guard<std::mutex> lk(s.mu);
    s.b_il = (int)il;
    s.b_n = n;
    for (int k = 0; k < n; ++k) s.b_ex[k] = ex_list[k];
    s.phase = 0;
    s.tasks_left = n * s.parts;
    s.batch_pending = 1;
    for (int k = 0; k < n; ++k)
        for (int p = 0; p < s.parts; ++p) s.q.push_back(Job{(int)il, k, p, 0});
    s.cv_work.notify_all();
}

void wait() {
    St& s = st();
    std::unique_lock<std::mutex> lk(s.mu);
    s.cv_done.wait(lk, [&s] { return s.batch_pending == 0; });
}

const float* out(int k) { return st().out.data() + (size_t)k * (size_t)st().e; }

}  // namespace strata::nemotron::cpu_lane
