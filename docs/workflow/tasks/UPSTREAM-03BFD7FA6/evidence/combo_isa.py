#!/usr/bin/env python3
"""combo_isa: раздельные прогоны tools/test_check_isa_guard.py (14 тестов, без бинарника)
на трёх реализациях tools/check_isa_guard.py: upstream-only, ours-only, hybrid."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

WT = Path("C:/Projects/Strata-3060Ti/tmp/wt-merge-03bfd")
OUT = Path("E:/tmp/combo-isa")
REFS = {"upstream-only": "upstream/main", "ours-only": "HEAD"}
SRC = ["tools/check_isa_guard.py", "tools/test_check_isa_guard.py"]


def blob(ref: str, rel: str) -> bytes:
    p = subprocess.run(["git", "show", f"{ref}:{rel}"], cwd=WT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        raise SystemExit(f"{ref}:{rel} missing: {p.stderr.decode('utf-8', 'replace')[:120]}")
    return p.stdout


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    for name in ("upstream-only", "ours-only", "hybrid"):
        d = OUT / name
        d.mkdir(parents=True)
        for rel in SRC:
            data = (WT / rel).read_bytes() if name == "hybrid" else blob(REFS[name], rel)
            (d / Path(rel).name).write_bytes(data)
        text = (d / "check_isa_guard.py").read_text(encoding="utf-8", errors="replace")
        proc = subprocess.run([sys.executable, "-m", "unittest", "-v", "test_check_isa_guard"], cwd=d,
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        tail = [l for l in (proc.stdout + proc.stderr).splitlines() if "OK" in l or "FAILED" in l or "Ran " in l]
        print(f"{name}: sk_names={'sk_names' in text} object_source={'def object_source' in text} "
              f"endswith_sk={'sk_codecs_avx512.cpp' in text} -> {' '.join(tail)} (rc={proc.returncode})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
