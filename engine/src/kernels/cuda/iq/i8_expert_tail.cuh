// iq: part of the i8_expert monolith: the shared-memory probe, the limit query, the Volta launch wrapper and the generic i8_launch dispatch (monolith lines 1252-1308)
// i8_expert_tail.cuh - part of the i8_expert monolith: the shared-memory probe, the limit query, the Volta launch wrapper and the generic i8_launch dispatch (monolith lines 1252-1308)

#pragma once

#if !defined(__HIPCC__)
// Diagnostic only (native_expert_i8_probe_launch, used by native_i8_parity): does a launch of an empty kernel with this much dynamic shared memory run?  The
// attribute call is made first and its refusal ignored (the launch decides, as in the real launch path); every failed attempt is read and cleared at once and an
// accepted launch is waited for, so the probe leaves the context clean.  Nothing in the engine's path calls it.
__global__ void i8_smem_probe_kernel() {
    extern __shared__ uint4 i8_probe_dyn[];
    if (threadIdx.x == 0xFFFFu) i8_probe_dyn[0] = make_uint4(0, 0, 0, 0);
}
bool i8_smem_launches(size_t bytes) {
    cudaGetLastError();
    if (bytes > 48 * 1024 && cudaFuncSetAttribute(i8_smem_probe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) != cudaSuccess) cudaGetLastError();
    i8_smem_probe_kernel<<<1, 1, bytes>>>();
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}
#endif
size_t i8_smem_limit() {
    int dev = 0, v = 0;
    size_t lim = 48 * 1024;
    if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && v > 0) lim = (size_t) v;
    const int o = i8_env_int("STRATA_I8_SMEM_LIMIT", 0);   // research / the parity test: pretend a smaller device
    return o > 0 && (size_t) o < lim ? (size_t) o : lim;
}
#if !defined(__HIPCC__)
template <int T, bool GU>
void i8h_launch(const I8Args& a, cudaStream_t s) {
    constexpr size_t smem = I8HSmem<T>::bytes;
    if (smem > 48 * 1024) cudaFuncSetAttribute(i8h_kernel<T, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    const dim3 grid((unsigned) a.tiles_ub, (unsigned) (GU ? a.L.n_ff / 32 : a.L.n_embd / 64));
    if constexpr (GU)
        i8h_kernel<T, true><<<grid, I8_NT, smem, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_tok, a.x, a.hq, a.out, a.L);
    else
        i8h_kernel<T, false><<<grid, I8_NT, smem, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_dst, a.hq, nullptr, a.out, a.L);
    i8_note_launch(GU, 5, smem);
}
#endif
template <int T, bool GU>
void i8_launch(int tm, const I8Args& a, cudaStream_t s) {
#if !defined(__HIPCC__)
    if constexpr (i8h_type(T)) {
        if (tm == 5) { i8h_launch<T, GU>(a, s); return; }   // the Volta tensor-core form (native_expert_i8 takes tile 5 only on a compute capability 7.0 card)
    }
#endif
    if constexpr (T != 10 && T != 11) {
        if (tm == 8) { i8b_launch<T, GU>(a, s); return; }
    }
    if (tm <= 2) i8_launch_tm<T, GU, 2>(a, s);
    else if (tm == 3) i8_launch_tm<T, GU, 3>(a, s);
    else i8_launch_tm<T, GU, 4>(a, s);
}

int i8_env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' ? std::atoi(v) : dflt;
}
