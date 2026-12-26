// iq: part of the i8_expert monolith: the host side: I8Args, the last-launch record and the per-tile launch functions (monolith lines 1157-1251)
// i8_expert_launch.cuh - part of the i8_expert monolith: the host side: I8Args, the last-launch record and the per-tile launch functions (monolith lines 1157-1251)

#pragma once


// ---------------------------------------------------------------- host side
struct I8Args {
    const unsigned long long* grp_ptr;
    const int32_t *grp_start, *n_groups, *tile_off, *ent_tok, *ent_dst;
    const block_q8_1* x;
    block_q8_1* hq;
    float* out;
    NativeExpertLayout L;
    int64_t tiles_ub;
    int bisect;
    bool n8 = false;     // tile codes 2-4: 8-entry slices with two weight rows per thread (see i8_kernel, NR)
    bool gg = false;     // tile codes 2-4, a big-grid format (i8_gg_type): the grid read from global memory (see I8Smem, GG; Volta)
};

// what the last native_expert_i8 call asked its two launches for (the tile code, the dynamic shared memory in bytes passed as the launch's third argument, and
// the launch's own status, read without clearing it): native_expert_i8_last_launch, printed by the bench
struct I8LastLaunch {
    int tile = 0, gu_err = 0, down_err = 0;
    size_t gu_bytes = 0, down_bytes = 0;
};
I8LastLaunch g_i8_last;
void i8_note_launch(bool gu, int tile, size_t bytes) {
    const int e = (int) cudaPeekAtLastError();
    g_i8_last.tile = tile;
    if (gu) { g_i8_last.gu_bytes = bytes; g_i8_last.gu_err = e; }
    else { g_i8_last.down_bytes = bytes; g_i8_last.down_err = e; }
}

template <int T, bool GU, int TM, bool GG>
void i8_launch_tm_g(const I8Args& a, cudaStream_t s) {
    constexpr size_t smem = I8Smem<T, TM, GG>::bytes;
#if !defined(__HIPCC__)
    if (smem > 48 * 1024) {
        cudaFuncSetAttribute(i8_kernel<T, GU, TM, false, GG>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        cudaFuncSetAttribute(i8_kernel<T, GU, TM, true, GG>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    }
#endif
    const dim3 grid((unsigned) a.tiles_ub, (unsigned) (GU ? a.L.n_ff / 32 : a.L.n_embd / 64));
    if (a.n8) {   // 8-entry slices (i8_n8_takes)
        if constexpr (GU)
            i8_kernel<T, true, TM, true, GG><<<grid, I8_NT, smem, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_tok, a.x, a.hq, a.out, a.L, a.bisect);
        else
            i8_kernel<T, false, TM, true, GG><<<grid, I8_NT, smem, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_dst, a.hq, nullptr, a.out, a.L, a.bisect);
    } else {
        if constexpr (GU)
            i8_kernel<T, true, TM, false, GG><<<grid, I8_NT, smem, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_tok, a.x, a.hq, a.out, a.L, a.bisect);
        else
            i8_kernel<T, false, TM, false, GG><<<grid, I8_NT, smem, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_dst, a.hq, nullptr, a.out, a.L, a.bisect);
    }
    i8_note_launch(GU, TM, smem);
}
template <int T, bool GU, int TM>
void i8_launch_tm(const I8Args& a, cudaStream_t s) {
    if constexpr (i8_gg_type(T)) {
        if (a.gg) { i8_launch_tm_g<T, GU, TM, true>(a, s); return; }
    }
    i8_launch_tm_g<T, GU, TM, false>(a, s);
}
template <int T, bool GU>
void i8b_launch(const I8Args& a, cudaStream_t s) {
    constexpr size_t smem = I8BSmem<T>::bytes;
#if !defined(__HIPCC__)
    if (smem > 48 * 1024) cudaFuncSetAttribute(i8b_kernel<T, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
#endif
    const dim3 grid((unsigned) a.tiles_ub, (unsigned) (GU ? a.L.n_ff / 64 : a.L.n_embd / 128));
    if constexpr (GU)
        i8b_kernel<T, true><<<grid, I8_NT, smem, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_tok, a.x, a.hq, a.out, a.L, a.bisect);
    else
        i8b_kernel<T, false><<<grid, I8_NT, smem, s>>>(a.grp_ptr, a.grp_start, a.n_groups, a.tile_off, a.ent_dst, a.hq, nullptr, a.out, a.L, a.bisect);
    i8_note_launch(GU, 8, smem);
}
// shared memory of the instances of a gate/up and a down type for tile code tm (2, 3, 4: rows of 16 entries; 8: variant B), and the device's limit per block
template <int T>
size_t i8_sm(int tm, bool gg = false) {
#if !defined(__HIPCC__)
    if (tm == 5) return I8HSmem<T>::bytes;
#endif
    if (gg && i8_gg_type(T) && tm != 8) return tm <= 2 ? I8Smem<T, 2, true>::bytes : tm == 3 ? I8Smem<T, 3, true>::bytes : I8Smem<T, 4, true>::bytes;
    return tm == 8 ? I8BSmem<T>::bytes : tm <= 2 ? I8Smem<T, 2>::bytes : tm == 3 ? I8Smem<T, 3>::bytes : I8Smem<T, 4>::bytes;
}
size_t i8_smem_bytes(int gu, int dt, int tm, bool gg = false) {
    const size_t a = gu == 16 ? i8_sm<16>(tm, gg) : gu == 17 ? i8_sm<17>(tm, gg) : gu == 18 ? i8_sm<18>(tm, gg) : gu == 21 ? i8_sm<21>(tm, gg) : gu == 23 ? i8_sm<23>(tm, gg) :
                     gu == 19 ? i8_sm<19>(tm, gg) : gu == 29 ? i8_sm<29>(tm, gg) : gu == 42 ? i8_sm<42>(tm, gg) : gu == 12 ? i8_sm<12>(tm, gg) : gu == 13 ? i8_sm<13>(tm, gg) : gu == 14 ? i8_sm<14>(tm, gg) :
                     gu == 10 ? i8_sm<10>(tm, gg) : gu == 11 ? i8_sm<11>(tm, gg) : gu == 8 ? i8_sm<8>(tm, gg) : i8_sm<22>(tm, gg);
    const size_t b = dt == 20 ? i8_sm<20>(tm, gg) : dt == 6 ? i8_sm<6>(tm, gg) : dt == 8 ? i8_sm<8>(tm, gg) : dt == 7 ? i8_sm<7>(tm, gg) : dt == 12 ? i8_sm<12>(tm, gg) : dt == 13 ? i8_sm<13>(tm, gg) :
                     dt == 10 ? i8_sm<10>(tm, gg) : dt == 11 ? i8_sm<11>(tm, gg) : dt == 14 ? i8_sm<14>(tm, gg) : dt == 16 ? i8_sm<16>(tm, gg) : dt == 17 ? i8_sm<17>(tm, gg) : dt == 18 ? i8_sm<18>(tm, gg) :
                     dt == 21 ? i8_sm<21>(tm, gg) : dt == 22 ? i8_sm<22>(tm, gg) : dt == 23 ? i8_sm<23>(tm, gg) : i8_sm<42>(tm, gg);   // (the i-quant downs)
    return a > b ? a : b;
}
int i8_env_int(const char* name, int dflt);
