// ncx: ncx_main_engine_decl_part02.cuh - part 02 of the ncx_main split. Segment

#pragma once

    template <typename T>
    T* dalloc(size_t n, size_t* acct = nullptr) {
        if (dmode) {
            const size_t b = (n * sizeof(T) + 255) & ~(size_t)255;
            void* q = nullptr;
            if (dmode == 2) {
                if (arena_used + b > arena_cap) { std::fprintf(stderr, "[pp-pool] arena overflow (%zu + %zu > %zu)\n", arena_used, b, arena_cap); std::exit(2); }
                q = d_arena + arena_used;
            }
            arena_used += b;
            return (T*)q;
        }
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, n * sizeof(T));
        if (e != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc %.2f MiB failed: %s\n", n * sizeof(T) / 1048576.0, cudaGetErrorString(e));
            std::exit(2);
        }
        if (acct) *acct += n * sizeof(T);
        return (T*)p;
    }

    // KV buffers: plain device memory, or (HIP, VMM available, NCX_ELASTIC_KV=1) a reserved address range whose physical memory follows the context
#if defined(STRATA_USE_HIP)
    std::vector<ncx::ElasticBuf> ekv;
    std::vector<size_t> ekv_bpt;  // bytes per token of each elastic buffer
    bool elastic_kv = false;
    bool hip_dyn_kv = false;      // #11860: dynamic 8K->max_ctx hipMalloc KV with elastic pool-tail borrow (0 static idle reserve)
    int kv_cap_ctx = 0;
    bool hip_dyn_kv_borrowed = false;
    int kv_old_nhot = 0;
    size_t kv_pool_end = 0;
    size_t kv_pool_lo = 0;
    std::vector<VisEvict> kv_ev;
    size_t ekv_logged = 0;
#endif
    uint8_t* kv_alloc_bytes(size_t total_bytes, size_t per_token_bytes, size_t* acct) {
#if defined(STRATA_USE_HIP)
        if (elastic_kv) {
            ncx::ElasticBuf b;
            if (b.reserve(0, total_bytes)) {
                *acct += total_bytes;
                ekv_bpt.push_back(per_token_bytes);
                ekv.push_back(b);
                if (std::getenv("NCX_EKV_LOG")) std::fprintf(stderr, "[ekv] buffer %zu base %p reserved %zu\n", ekv.size() - 1, (void*)b.base(), b.reserved_bytes());
                return reinterpret_cast<uint8_t*>(b.base());
            }
            std::fprintf(stderr, "[ncx] elastic KV reserve failed, falling back to plain allocations\n");
            elastic_kv = false;
        }
#endif
        (void)per_token_bytes;
        uint8_t* pk = dalloc<uint8_t>(total_bytes, acct);
        if (const char* kf = std::getenv("NCX_KV_FILL")) CK(cudaMemset(pk, std::atoi(kf), total_bytes));
        return pk;
    }
    bf16* kv_alloc(size_t n, int per_token_elems, size_t* acct) {
        return reinterpret_cast<bf16*>(kv_alloc_bytes(n * sizeof(bf16), (size_t)per_token_elems * sizeof(bf16), acct));
    }
    void kv_ensure(int upto);
    void kv_trim();

    const ncx::Tensor* tensor(const std::string& n) {
        if (auto* t = P->find(n)) return t;
        if (auto* t = P->find("model." + n)) return t;
        return nullptr;
    }
    const ncx::Tensor* need(const std::string& n) {
        auto* t = tensor(n);
        if (!t) {
            std::fprintf(stderr, "missing tensor %s in pack\n", n.c_str());
            std::exit(3);
        }
        return t;
    }

    // CPU-expert pair indices -> device through a pinned ring slot (a pageable cudaMemcpyAsync is synchronous on HIP)
    void copy_cpidx(const std::vector<int>& v) {
        // the host waits for the router ids of every layer, so the previous layer's copy has run by now (same argument as the table ring in pool_group)
        std::memcpy(h_cpidx_pin, v.data(), v.size() * 4);
        CK(cudaMemcpyAsync(d_cpidx, h_cpidx_pin, v.size() * 4, cudaMemcpyHostToDevice, st));
    }

    size_t dense_staged = 0, dense_fallback = 0, dense_peak = 0;
    void upload_dense(void* dst, const ncx::Tensor& t) {
#if defined(__linux__) && !defined(STRATA_USE_HIP) && defined(NCX_GGUF_DENSE_STAGE) && NCX_GGUF_DENSE_STAGE
        if (P == &pack && pack.is_gguf && !pack.sec1buf && t.synth_idx < 0 && t.bytes >= (1u << 20)) {
            if (!pack.map || t.off > pack.size || t.bytes > pack.size - t.off) {
                std::fprintf(stderr, "[ncx] invalid GGUF dense tensor span\n");
                std::exit(3);
            }
            const size_t cap = std::min<size_t>(t.bytes, 8u << 20);
            std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[cap]);
            if (buf) dense_peak = std::max(dense_peak, cap);
            size_t pos = 0;
            while (pos < t.bytes) {
                const size_t n = std::min<size_t>(cap, t.bytes - pos);
                auto* out = static_cast<uint8_t*>(dst) + pos;
                if (!buf || !pack.pread_all(buf.get(), t.off + pos, n)) {
                    // Discard any partial read. The original mapping owns the entire remaining suffix.
                    CK(cudaMemcpy(out, pack.map + t.off + pos, t.bytes - pos, cudaMemcpyHostToDevice));
                    dense_fallback += t.bytes - pos;
                    return;
                }
                // Synchronous API with a pageable source. No queued copy retains the caller's buffer.
                CK(cudaMemcpy(out, buf.get(), n, cudaMemcpyHostToDevice));
                dense_staged += n;
                pos += n;
            }
            return;
        }
#endif
        CK(cudaMemcpy(dst, P->ptr(t), t.bytes, cudaMemcpyHostToDevice));
    }

