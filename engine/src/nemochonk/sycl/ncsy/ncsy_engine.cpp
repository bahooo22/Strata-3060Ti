// ncsy: ncsy_engine.cpp
#include "ncsy_engine_gguf.cuh"
#include "ncsy_engine_state.cuh"
#include "ncsy_engine_layers.cuh"
    if (want_logits) {
        const double t0 = now_s();
        run_readout_logits(n, nlog);
        tick("lm_head", t0);
    }
}

void Engine::forward_prompt_mtp(const int32_t* ids, int n) {
    if (!mtp.loaded) { forward(ids, n, nullptr, 1); return; }
    if (!kv_ensure_capacity(past + n)) {
        throw std::runtime_error("KV capacity growth failed (need " + std::to_string(past + n) + " cells, ctx=" + std::to_string(o.max_ctx) + ")");
    }
    mtp.reset_ring(0);
    const bool borrowed = pp_borrow_begin(n);
    const int first_cell = std::max(0, (n - 1) - mtp.W_mtp);
    float a[3];
    for (int s = 0; s < 3; ++s) a[s] = hc_read("wide_residual_readout.read_logit", s);
    bool have_prev = false;
    int done = 0;
    while (done < n) {
        const int c = std::min(CH, n - done);
        const bool last = (done + c == n);
        prefill_chunk(ids + done, c, last, last ? 1 : 0);
        if (done + c > first_cell || last) {
            wide_read_rms(q, cur, a[0], a[1], a[2], reinterpret_cast<const float*>(T("norm.weight").dev), hfin_raw, c, D, 1e-5f);
            mtp_prefill_tail(*this, ids, n, hfin_raw, done, c, have_prev);
        }
        done += c;
    }
    mtp_begin_request(*this, ids, n);
    if (borrowed) pp_borrow_end();
    else q.wait();
}

void Engine::forward(const int32_t* ids, int n, std::vector<float>* out, int nlog) {
    if (!kv_ensure_capacity(past + n)) {
        throw std::runtime_error("KV capacity growth failed (need " + std::to_string(past + n) + " cells, ctx=" + std::to_string(o.max_ctx) + ")");
    }
    const bool borrowed = (n >= 2048 && !all_cb) ? pp_borrow_begin(n) : false;
    int done = 0;
    while (done < n) {
        const int c = std::min(CH, n - done);
        const bool last = (done + c == n);
        prefill_chunk(ids + done, c, last, last ? std::min(nlog, std::min(c, 64)) : 0);
        done += c;
    }
    if (borrowed) pp_borrow_end();
    if (out) {
        out->resize(static_cast<size_t>(std::min(nlog, 64)) * V);
        q.memcpy(out->data(), logits, out->size() * 4).wait();
    } else if (n > 8) q.wait();  // prefill chunks wait for honest PP timing; decode & verify T=1..8 immediately follow with argmax_rows + pinned readback!
}

// expert hit / lookup counters of the no-sync decode path (device side) into n_hit / n_miss
void Engine::fold_counters() {
    if (!async_ok) return;
    unsigned long long c[2] = {0, 0};
    q.memcpy(c, cnt_d, 16).wait();
    if (c[1] == 0) return;
    q.memset(cnt_d, 0, 16).wait();
    n_hit += static_cast<long>(c[0]);
    n_miss += static_cast<long>(c[1] - c[0]);
    n_ram_hit += static_cast<long>(c[1] - c[0]);
}

int32_t Engine::next_token_greedy() {
    // argmax of the last logits row into pinned host memory (avoids pageable staging overhead)
    argmax_rows(q, logits, V, am_d, 1);
    q.memcpy(am_h, am_d, 4).wait();
    return am_h[0];
}

}  // namespace ncsy
