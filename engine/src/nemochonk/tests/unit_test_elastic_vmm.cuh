// tests: unit_test_elastic_vmm.cuh - part 10 of the unit_test split. elastic VMM borrow/return checks (region moved out of unit_test_mqa_prefix.cuh + unit_test_sampling.cuh)
static bool test_elastic_vmm() {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t gran = nc_vmm_granularity(dev);
    if (gran == 0) {
        std::printf("[SKIP] Elastic VMM test: CUDA VMM unsupported on device %d\n", dev);
        return true;
    }
    NcVmmRange exp_r, kv_r;
    if (!exp_r.reserve(dev, 4 * gran) || !kv_r.reserve(dev, 4 * gran)) {
        std::printf("[FAIL] Elastic VMM reserve failed\n");
        return false;
    }
    if (!exp_r.map_range(0, 4, [&]() { return nc_vmm_chunk_new(dev, gran); })) {
        std::printf("[FAIL] Elastic VMM initial map_range failed\n");
        return false;
    }
    // Write sentinel into expert chunk 0 and chunk 3
    uint32_t w0 = 0xCAFEBABEu, w3 = 0xDEADBEEFu, r0 = 0, r3 = 0;
    cudaMemcpy(exp_r.base(), &w0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(exp_r.base() + 3 * gran, &w3, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r3, exp_r.base() + 3 * gran, 4, cudaMemcpyDeviceToHost);
    if (r0 != w0 || r3 != w3 || exp_r.mapped_prefix() != 4) {
        std::printf("[FAIL] Elastic VMM initial RW mismatch\n");
        return false;
    }
    // Borrow 2 tail chunks from exp_r -> kv_r
    auto borrow_fn = [&]() -> uint64_t {
        int64_t m = exp_r.mapped_prefix();
        return m > 0 ? exp_r.unmap(m - 1) : 0;
    };
    if (!kv_r.map_range(0, 2, borrow_fn)) {
        std::printf("[FAIL] Elastic VMM borrow failed\n");
        return false;
    }
    if (exp_r.mapped_prefix() != 2 || kv_r.mapped_prefix() != 2) {
        std::printf("[FAIL] Elastic VMM count mismatch after borrow\n");
        return false;
    }
    uint32_t kv_w = 0x12345678u, kv_rval = 0;
    cudaMemcpy(kv_r.base() + gran, &kv_w, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&kv_rval, kv_r.base() + gran, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    if (kv_rval != kv_w || r0 != w0) {
        std::printf("[FAIL] Elastic VMM RW mismatch after borrow\n");
        return false;
    }
    // Return 1 chunk from kv_r -> exp_r
    uint64_t ret_h = kv_r.unmap(1);
    if (ret_h == 0 || !exp_r.map_range(2, 3, [&]() { return ret_h; })) {
        std::printf("[FAIL] Elastic VMM return failed\n");
        return false;
    }
    bool pass = (exp_r.mapped_prefix() == 3 && kv_r.mapped_prefix() == 1);
    // Reserve-floor borrowing check (#10711): when reserve >= free VRAM, borrowing from exp_r must
    // take chunks from exp_r instead of consuming fresh VRAM, and cuBLAS with pre-allocated workspace must succeed.
    size_t fb0 = 0, tb0 = 0;
    cudaMemGetInfo(&fb0, &tb0);
    const size_t tight_reserve = fb0 + 4 * gran;
    int borrowed_for_reserve = 0;
    auto reserve_take = [&]() -> uint64_t {
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < tight_reserve + gran) {
            int64_t m = exp_r.mapped_prefix();
            if (m > 0) {
                ++borrowed_for_reserve;
                return exp_r.unmap(m - 1);
            }
        }
        return nc_vmm_chunk_new(dev, gran);
    };
    if (!kv_r.map_range(1, 3, reserve_take) || borrowed_for_reserve != 2 || exp_r.mapped_prefix() != 1 || kv_r.mapped_prefix() != 3) {
        std::printf("[FAIL] Elastic VMM reserve-floor borrow failed (borrowed=%d exp=%lld kv=%lld)\n",
                    borrowed_for_reserve, (long long)exp_r.mapped_prefix(), (long long)kv_r.mapped_prefix());
        return false;
    }
    std::printf("[%s] Elastic CUDA VMM (dev=%d, gran=%llu MiB): borrow, return & reserve-floor borrow OK\n",
                pass ? "PASS/CHECK" : "FAIL", dev, (unsigned long long)(gran >> 20));
    return pass;
}
