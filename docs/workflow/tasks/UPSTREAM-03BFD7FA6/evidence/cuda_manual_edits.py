#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Merge-wave edits for the four manual CUDA hunks (upstream 03bfd7fa6).

1. dflash2: the calibrated Tree-16 lattice kernels land as a new part, the launcher goes into the
   api part, and the entry gains the include.
2. i8_expert: the #8706 null-blob guard (lost when the monolith was split) comes back in i8_kernel
   and i8b_kernel in upstream form, with the HIP branch hint.
3. iq_kernels: native_expert_null_hits_take (lost in the split) plus upstream's mapped counter.

Idempotent: every edit asserts its anchor and skips when the new text is already present.
"""
import pathlib
import re
import sys

WT = pathlib.Path("C:/Projects/Strata-3060Ti/tmp/wt-merge-03bfd/engine/src/kernels/cuda")
DIFF = pathlib.Path("E:/eXample/Documents/Source/Github/_work_with_llm/glm/2026-12-31_session/merge-03bfd7fa6/diffs/dflash2.cu.diff")
applied = []


def read(path):
    raw = path.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    return text, bom


def write(path, text, bom):
    out = (b"\xef\xbb\xbf" if bom else b"") + text.replace("\n", "\r\n").encode("utf-8")
    path.write_bytes(out)
    applied.append(str(path.relative_to(WT)))


# ---- 1. dflash2: split the upstream hunk into the kernel block and the launcher block ----
hunk = DIFF.read_text(encoding="utf-8").split("@@", 2)[2].splitlines()
blocks, cur = [], []
for ln in hunk:
    if ln.startswith("+"):
        cur.append(ln[1:])
    elif ln.startswith(" "):
        if cur:
            blocks.append(cur)
            cur = []
if cur:
    blocks.append(cur)
kern, launcher = None, None
for b in blocks:
    body = "\n".join(x for x in b if x.strip())
    if "void df2_select_tree16_calibrated" in body:
        launcher = b
    elif "df2_build_prob_lattice_kernel" in body and "from_lattice_kernel" in body:
        kern = b
assert kern and launcher, [len(b) for b in blocks]
# the kernel block ends before the "}  // namespace" context line: keep only the #if..#endif region
start = next(i for i, x in enumerate(kern) if x.startswith("#if defined(STRATA_Q4_LITE)"))
end = next(i for i, x in enumerate(kern) if x.startswith("#endif"))
kern_region = kern[start:end + 1]
lstart = next(i for i, x in enumerate(launcher) if x.startswith("#if defined(STRATA_Q4_LITE)"))
lend = next(i for i, x in enumerate(launcher) if x.startswith("#endif"))
launcher_region = launcher[lstart:lend + 1]

part = WT / "dflash2" / "dflash2_tree16_calibrated.cuh"
if not part.exists():
    header = ("// dflash2: the calibrated probability-lattice Tree-16 kernels (upstream 03bfd7fa6): the multi-CTA lattice\n"
              "// builder and the exact best-first selector over it, for the STRATA_Q4_LITE RTX30 path.\n\n#pragma once\n\n")
    write(part, header + "namespace {\n\n" + "\n".join(kern_region) + "\n}  // namespace\n", False)

p, bom = read(WT / "dflash2" / "dflash2_api_tree16.cuh")
if "df2_select_tree16_calibrated" not in p:
    anchor = "void df2_select_tree16(const float* hp,"
    assert p.count(anchor) == 1
    p = p.replace(anchor, "\n".join(launcher_region) + "\n\n" + anchor, 1)
    write(WT / "dflash2" / "dflash2_api_tree16.cuh", p, bom)

p, bom = read(WT / "dflash2" / "dflash2.cu")
inc = '#include "dflash2_tree16.cuh"\n'
if "dflash2_tree16_calibrated.cuh" not in p:
    assert p.count(inc) == 1
    p = p.replace(inc, inc + '#include "dflash2_tree16_calibrated.cuh"\n', 1)
    write(WT / "dflash2" / "dflash2.cu", p, bom)

# ---- 2. i8_expert: the null-blob guard with the HIP branch hint ----
guard = """#if defined(STRATA_Q4_LITE) && defined(__HIPCC__)
    if (__builtin_expect(blob == nullptr, 0)) {
#else
    if (blob == nullptr) {
#endif
        if (blockIdx.y == 0u && tid == 0) atomicAdd(&g_decode_null_expert_hits, 1u);
        if constexpr (GU) {
{zeros}
        } else {
{downs}
        }
        return;
    }
"""
for fname, tid_line, zeros, downs in (
    ("i8_expert_tiles.cuh", "    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;",
     "            iq_zero_hq_tile(hq, (int) (L.n_ff / 32), (int) blockIdx.y, e_lo, e_hi, tid, I8_NT);",
     "            iq_zero_down_rows(out, ent_idx, (int) L.n_embd, (int) blockIdx.y * 64, 64, e_lo, e_hi, tid, I8_NT);"),
    ("i8_expert_bp.cuh", "    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;",
     "            const int nb_h = (int) (L.n_ff / 32);\n"
     "            iq_zero_hq_tile(hq, nb_h, (int) blockIdx.y * 2, e_lo, e_hi, tid, I8_NT);\n"
     "            iq_zero_hq_tile(hq, nb_h, (int) blockIdx.y * 2 + 1, e_lo, e_hi, tid, I8_NT);",
     "            iq_zero_down_rows(out, ent_idx, (int) L.n_embd, (int) blockIdx.y * 64, 64, e_lo, e_hi, tid, I8_NT);"),
):
    p, bom = read(WT / "iq" / fname)
    if "__builtin_expect(blob == nullptr" in p or "if (blob == nullptr) {" in p:
        continue
    assert p.count(tid_line) == 1, fname
    block = guard.replace("{zeros}", zeros).replace("{downs}", downs)
    p = p.replace(tid_line, tid_line + "\n" + block, 1)
    write(WT / "iq" / fname, p, bom)

# ---- 3. iq_kernels: take() restored from the merge-base plus upstream's mapped counter ----
p, bom = read(WT / "iq" / "iq_kernels.cu")
if "native_expert_null_hits_take" not in p:
    anchor = '#include "iq_amd.cuh"\n'
    assert p.count(anchor) == 1
    block = anchor + """
uint32_t native_expert_null_hits_take() noexcept {
    unsigned int prev = 0u;
    if (cudaMemcpyFromSymbol(&prev, g_decode_null_expert_hits, sizeof(prev)) != cudaSuccess) {
        cudaGetLastError();
        return 0u;
    }
    if (prev != 0u) {
        unsigned int zero = 0u;
        if (cudaMemcpyToSymbol(g_decode_null_expert_hits, &zero, sizeof(zero)) != cudaSuccess) {
            cudaGetLastError();
        }
    }
    return static_cast<uint32_t>(prev);
}
#ifdef STRATA_Q4_LITE
volatile uint32_t* native_expert_null_hits_mapped(int device) noexcept {
    if (device < 0 || device >= 16) return nullptr;
    static std::mutex mu;
    static uint32_t* host_ptrs[16] = {};
    static bool tried[16] = {};
    std::lock_guard<std::mutex> lk(mu);
    if (!tried[device]) {
        tried[device] = true;
        int prev_dev = -1;
        (void) cudaGetDevice(&prev_dev);
        if (cudaSetDevice(device) == cudaSuccess) {
            uint32_t* h = nullptr;
            void* m = nullptr;
            if (cudaHostAlloc(reinterpret_cast<void**>(&h), sizeof(uint32_t) * 4u, cudaHostAllocMapped) == cudaSuccess &&
                cudaHostGetDevicePointer(&m, h, 0) == cudaSuccess) {
                h[0] = 0u;
                unsigned int* dev_p = reinterpret_cast<unsigned int*>(m);
                if (cudaMemcpyToSymbol(g_decode_null_expert_mapped, &dev_p, sizeof(dev_p)) == cudaSuccess) {
                    host_ptrs[device] = h;
                } else {
                    cudaGetLastError();
                    cudaFreeHost(h);
                }
            } else {
                cudaGetLastError();
                if (h != nullptr) cudaFreeHost(h);
            }
            if (prev_dev >= 0 && prev_dev != device) (void) cudaSetDevice(prev_dev);
        } else {
            cudaGetLastError();
        }
    }
    return host_ptrs[device];
}
#endif
"""
    p = p.replace(anchor, block, 1)
    write(WT / "iq" / "iq_kernels.cu", p, bom)

print("written:", *applied, sep="\n  ")
print("kern_region lines", len(kern_region), "launcher lines", len(launcher_region))
