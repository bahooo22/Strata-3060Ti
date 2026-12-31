#!/usr/bin/env python3
"""anchors_scan: для каждой темы мержа сверяет якорь в ours (HEAD), upstream (MERGE_HEAD)
и candidate (рабочее дерево) - основа матрицы решений merge-plan.json."""
from __future__ import annotations

import subprocess
import sys

WT = "C:/Projects/Strata-3060Ti/tmp/wt-merge-03bfd"
OURS, UP = "HEAD", "MERGE_HEAD"

# id, якорь (фиксированная подстрока), путь-фильтр (пусто = всё дерево)
CUDA = "engine/src/kernels/cuda"
TOPICS = [
    ("cuda-dflash2-tree16-calibrated", "df2_select_tree16_calibrated", CUDA),
    ("cuda-dflash2-prob-lattice", "df2_build_prob_lattice_kernel", CUDA),
    ("cuda-iq-null-expert-guard", "g_decode_null_expert_hits", CUDA),
    ("cuda-iq-hits-take-mapped", "native_expert_null_hits_mapped", CUDA),
    ("cuda-qsa-select-lsa", "w2_bitonic_sort_u32_cuda", CUDA),
    ("cuda-qsa-k8v4-attn", "prompt_attn_i8v3_q4_kernel", CUDA),
    ("cuda-mmvq-il75-tables", "kIlPf58_75", CUDA),
    ("cuda-mmvq-il75-env", "STRATA_MMVQ_IL_75_PF", CUDA),
    ("ncx-main-run-dsa", "run_dsa", "engine/src/nemochonk"),
    ("ncx-kv-hot-forget", "k_kv_hot_forget", "engine/src/nemochonk"),
    ("ncx-kv-hot-scatter-staged", "launch_kv_hot_scatter_staged", "engine/src/nemochonk"),
    ("ncx-pack-marker", "self-contained reader for NemoChonk", "engine/src/nemochonk/ncx/ncx_pack.hpp"),
    ("ncx-avx2q-marker", "optional int8-activation row kernels", "engine/src/nemochonk/ncx/ncx_cpu_expert_avx2q.cpp"),
    ("ncsy-serve-dual-pipelined", "prefill_dual_pipelined", "engine/src/nemochonk/sycl"),
    ("ncsy-engine-multi-slot", "forward_stage0_multi", "engine/src/nemochonk/sycl"),
    ("ncsy-pinned-stage-buf", "PinnedStageBuf", "engine/src/nemochonk/sycl"),
    ("mjs-kv-policy-dtype", "kvPolicyDtype", "app/host/server"),
    ("mjs-upstream-withkv", "withKv", "app/host/server"),
    ("isa-object-source", "def object_source", "tools/check_isa_guard.py"),
    ("isa-sk-codecs-tier", "sk_codecs_avx512.cpp", "tools/check_isa_guard.py"),
    ("cmake-version-0199", "VERSION 0.1.99", "engine/CMakeLists.txt"),
    ("backends-workflow-file", "expert-support", "terminal/strata_control/local_engine.py"),
    ("unit-test-kv-ssd", "unit_test_kv_ssd.cuh", "engine/src/nemochonk"),
]


def hit(ref: str | None, needle: str, path: str) -> str:
    cmd = ["git", "grep", "-l", "-F", "--quiet", "-e", needle]
    if ref:
        cmd.append(ref)
    cmd += ["--", path] if path else []
    r = subprocess.run(cmd, cwd=WT, capture_output=True)
    if r.returncode == 0:
        return "yes"
    if r.returncode == 1:
        return "no"
    return "err:" + r.stderr.decode("utf-8", "replace").strip()[:60]


def main() -> int:
    print("topic\tours\tupstream\tcandidate")
    for tid, needle, path in TOPICS:
        row = [tid, hit(OURS, needle, path), hit(UP, needle, path), hit(None, needle, path)]
        print("\t".join(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
