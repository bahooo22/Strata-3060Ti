// s2: part of the s2_expert_grouped monolith: the device-built resident groups for the MTP layer, in their own anonymous namespace (monolith lines 1198-1243)
// s2_expert_grouped_resident.cuh - part of the s2_expert_grouped monolith: the device-built resident groups for the MTP layer, in their own anonymous namespace (monolith lines 1198-1243)

#pragma once


namespace {
// Plan v0.3 P6: groups built on the device when every expert is resident at `base + id * blob` (the MTP layer):
// one block of 128 threads, groups in first-appearance order, entries of a group in routing order.
__global__ void group_resident_kernel(const int32_t* __restrict__ ids, int n, int k_per_tok, const uint8_t* base,
                                      long long blob, unsigned long long* __restrict__ grp_ptr,
                                      int32_t* __restrict__ grp_start, int32_t* __restrict__ counts,
                                      int32_t* __restrict__ ent_dst, int32_t* __restrict__ ent_tok) {
    __shared__ int e_s[128], first_s[128], size_s[128], gidx_s[128], gstart_s[129];
    const int i = threadIdx.x;
    const int e = i < n ? ids[i] : -1;
    e_s[i] = e;
    s2_sync_lds();
    int first = i, rank = 0, size = 0;
    if (i < n) {
        for (int j = 0; j < i; ++j)
            if (e_s[j] == e) { if (first == i) first = j; ++rank; }
        if (first == i)
            for (int j = i; j < n; ++j) size += e_s[j] == e;
    }
    first_s[i] = first;
    size_s[i] = (i < n && first == i) ? size : 0;
    s2_sync_lds();
    if (i == 0) {
        int gi = 0, acc = 0;
        for (int j = 0; j < n; ++j)
            if (first_s[j] == j) {
                gidx_s[j] = gi;
                gstart_s[gi] = acc;
                grp_ptr[gi] = (unsigned long long) (base + (size_t) e_s[j] * (size_t) blob);
                grp_start[gi] = acc;
                acc += size_s[j];
                ++gi;
            }
        grp_start[gi] = acc;
        counts[0] = gi;
        counts[1] = acc;
    }
    s2_sync_lds();
    if (i < n) {
        const int at = gstart_s[gidx_s[first]] + rank;
        ent_dst[at] = i;
        ent_tok[at] = i / k_per_tok;
    }
}
__global__ void group_resident_wide_kernel(const int32_t* __restrict__ ids, int n, int k_per_tok, const uint8_t* base,
                                           long long blob, unsigned long long* __restrict__ grp_ptr,
                                           int32_t* __restrict__ grp_start, int32_t* __restrict__ counts,
                                           int32_t* __restrict__ ent_dst, int32_t* __restrict__ ent_tok) {
    __shared__ int e_s[1024], first_s[1024], rank_s[1024], size_s[1024], gidx_s[1024], gstart_s[1025];
    for (int i = threadIdx.x; i < n; i += blockDim.x) e_s[i] = ids[i];
    s2_sync_lds();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int e = e_s[i];
        int first = i, rank = 0, size = 0;
        for (int j = 0; j < i; ++j)
            if (e_s[j] == e) { if (first == i) first = j; ++rank; }
        if (first == i)
            for (int j = i; j < n; ++j) size += (e_s[j] == e);
        first_s[i] = first;
        rank_s[i] = rank;
        size_s[i] = (first == i) ? size : 0;
    }
    s2_sync_lds();
    if (threadIdx.x == 0) {
        int gi = 0, acc = 0;
        for (int j = 0; j < n; ++j)
            if (first_s[j] == j) {
                gidx_s[j] = gi;
                gstart_s[gi] = acc;
                grp_ptr[gi] = (unsigned long long) (base + (size_t) e_s[j] * (size_t) blob);
                grp_start[gi] = acc;
                acc += size_s[j];
                ++gi;
            }
        grp_start[gi] = acc;
        counts[0] = gi;
        counts[1] = acc;
    }
    s2_sync_lds();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int at = gstart_s[gidx_s[first_s[i]]] + rank_s[i];
        ent_dst[at] = i;
        ent_tok[at] = i / k_per_tok;
    }
}
}  // namespace
