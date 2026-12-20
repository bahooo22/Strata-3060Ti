// ncsy: ncsy_engine.cpp
#include "ncsy_engine_part01.cuh"
    if (want_logits) {
        const double t0 = now_s();
        float a[3];
        for (int s = 0; s < 3; ++s) a[s] = static_cast<float>(sigm(hostf("wide_residual_readout.read_logit", s)));
        const int r0 = n - nlog;
        wide_read_rms(q, cur + static_cast<size_t>(r0) * 3 * D, a[0], a[1], a[2], reinterpret_cast<const float*>(T("norm.weight").dev), hfin, nlog, D, 1e-5f);
        const Tensor& to = T("output.weight");
        if (to.fwht) fwht128(q, hfin, static_cast<size_t>(nlog) * (D / 128));
        mm(to.code, to.dev, to.rows, to.cols, hfin, logits, nlog);
        tick("lm_head", t0);
    }
}

void Engine::forward(const int32_t* ids, int n, std::vector<float>* out, int nlog) {
    int done = 0;
    while (done < n) {
        const int c = std::min(CH, n - done);
        const bool last = (done + c == n);
        prefill_chunk(ids + done, c, last, last ? std::min(nlog, std::min(c, 64)) : 0);
        done += c;
    }
    if (out) {
        out->resize(static_cast<size_t>(std::min(nlog, 64)) * V);
        q.memcpy(out->data(), logits, out->size() * 4).wait();
    } else if (n > 1) q.wait();  // a single token is followed by the argmax / logits read (one wait per token); the counters of the no-sync MoE are folded by fold_counters()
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
    // argmax of the last logits row (row index = number of rows computed - 1 is handled by the caller: nlog==1 -> row 0)
    argmax_rows(q, logits, V, am_d, 1);
    int32_t r;
    q.memcpy(&r, am_d, 4).wait();
    return r;
}

}  // namespace ncsy
