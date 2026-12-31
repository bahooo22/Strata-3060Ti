#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""redelta_03bfd.py - пересъёмка evidence/merge-delta-stat.txt из фактического staged-дифа.

Мерка одна: git diff --cached --numstat de6e712b9. Никаких чисел из памяти: файл-артефакт
строится целиком выводом, поэтому перед merge-коммитом достаточно перезапустить скрипт.
"""
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

WT = Path("C:/Projects/Strata-3060Ti/tmp/wt-merge-03bfd")
BASE = "de6e712b9"
TASK = "docs/workflow/tasks/UPSTREAM-03BFD7FA6"
OUT = WT / TASK / "evidence" / "merge-delta-stat.txt"


def numstat() -> list[tuple[str, int, int]]:
    out = subprocess.run(["git", "diff", "--cached", "--numstat", BASE, "--"],
                         cwd=WT, capture_output=True, text=True, encoding="utf-8",
                         errors="replace").stdout
    rows = []
    for line in out.splitlines():
        a, d, *rest = line.split("\t")
        if not rest:
            continue
        path = rest[-1]
        rows.append((path, 0 if a == "-" else int(a), 0 if d == "-" else int(d)))
    return rows


def key(path: str) -> str:
    parts = path.split("/")
    if len(parts) < 2:
        return path
    if "." in parts[1]:
        return path
    return "/".join(parts[:2])


def agg(rows) -> tuple[int, int, int]:
    return len(rows), sum(r[1] for r in rows), sum(r[2] for r in rows)


def table(rows, ins_only=False) -> list[str]:
    groups = defaultdict(lambda: [0, 0, 0])
    for path, a, d in rows:
        g = groups[key(path)]
        g[0] += 1
        g[1] += a
        g[2] += d
    lines = []
    for k, (n, a, d) in sorted(groups.items(), key=lambda kv: (-kv[1][1], kv[0])):
        if ins_only:
            lines.append(f"{n:6d} путей  +{a:7d}  {k}")
        else:
            lines.append(f"{n:6d} путей  +{a:7d}  -{d:6d}  {k}")
    return lines


def main() -> None:
    rows = numstat()
    code = [r for r in rows if not r[0].startswith(TASK + "/")]
    task = [r for r in rows if r[0].startswith(TASK + "/")]
    tf, ti, td = agg(rows)
    cf, ci, cd = agg(code)
    kf, ki, kd = agg(task)
    eng = [r for r in rows if r[0].startswith("engine/")]
    lines = [
        "# merge delta vs our main (HEAD до merge-коммита), CR-insensitive",
        f"  полная дельта: {tf} files changed, {ti} insertions(+), {td} deletions(-)",
        f"  код без каталога задачи: {cf} files changed, {ci} insertions(+), {cd} deletions(-)",
        f"  каталог задачи (evidence + merge-plan): {kf} files changed, {ki} insertions(+), {kd} deletions(-)",
        "  снято: git diff --cached --numstat de6e712b9 -- (2026-12-31, пересъёмка перед merge-коммитом,",
        "         после добавления benchmarksResources.txt, host-ps-encoding.txt, темы host-ps-encoding-oem",
        "         и финальной сборки merge-plan.json; скрипт пересъёмки - redelta_03bfd.py)",
        "",
        "# by area (пути / +строк / -строк)",
        *table(rows),
        "",
        "# engine by zone",
        *table(eng, ins_only=True),
    ]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"WRITTEN {OUT.name}: {tf} путей +{ti}/-{td}; код {cf} +{ci}/-{cd}; задача {kf} +{ki}")


if __name__ == "__main__":
    main()
