#!/usr/bin/env python3
"""combo_mjs_prep: раскладывает три варианта native-control.mjs по изолированным деревьям
(app/host/server + app/host/tests) для раздельных прогонов node:test в node_repl."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

WT = Path("C:/Projects/Strata-3060Ti/tmp/wt-merge-03bfd")
OUT = Path("E:/tmp/combo-mjs")
REFS = {"upstream-only": "upstream/main", "ours-only": "HEAD"}
# затронутая зона целиком: control + словарь полей + тесты, опирающиеся на оба файла
ZONE = [
    "app/host/server/native-control.mjs",
    "app/host/server/native-settings.mjs",
    "app/host/tests/native-settings-file.test.mjs",
    "app/host/tests/fixapp-0217-settings-keep-drafting.test.mjs",
    "app/host/tests/helpers/native-fixture.mjs",
]


def variant_bytes(name: str, rel: str) -> bytes:
    if name == "hybrid":
        return (WT / rel).read_bytes()
    ref = REFS[name]
    p = subprocess.run(["git", "show", f"{ref}:{rel}"], cwd=WT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise SystemExit(f"{name} {rel}: git show failed: {p.stderr.decode('utf-8', 'replace')[:200]}")
    return p.stdout


def build(name: str) -> Path:
    root = OUT / name
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(WT / "app/host/server", root / "app/host/server")
    shutil.copytree(WT / "app/host/tests", root / "app/host/tests")
    for rel in ZONE:
        (root / rel).write_bytes(variant_bytes(name, rel))
    return root


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("upstream-only", "ours-only", "hybrid"):
        root = build(name)
        ctl = (root / ZONE[0]).read_bytes().decode("utf-8", "replace")
        setg = (root / ZONE[1]).read_bytes().decode("utf-8", "replace")
        print(
            f"{name}: ctl_lines={ctl.count(chr(10))} ctl_kv={ctl.count('kv_policy')} ctl_withKv={ctl.count('withKv')}"
            f" settings_kv={setg.count('kv_policy')} root={root}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
