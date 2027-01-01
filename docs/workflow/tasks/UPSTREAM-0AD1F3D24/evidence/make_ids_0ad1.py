#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Четыре ids-файла для GPU-parity: естественный текст, encode против каждого GGUF.

Корпус фиксирован: все .md дерева кандидата, отсортированные по пути, первые MAX_CHARS символов.
Для каждой модели берётся её собственный словарь (Tokenizer.from_gguf), потому что pre-tokenizer
у qwen35moe и qwen4exp разный - один и тот же текст даёт разные ids.

usage: python make_ids_0ad1.py <WT_ROOT> <OUT_DIR>
"""
import hashlib
import pathlib
import sys

sys.path.insert(0, r"C:/Projects/Strata-3060Ti/engine/terminal/tools")
from strata_tokenizer import Tokenizer  # noqa: E402

MAX_CHARS = 400_000
MODELS = {
    "kat": "D:/Strata/models/katcoder/KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf",
    "q4": "D:/Strata/models/Abiray/Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf",
}
CTX = {"4k": 4096, "32k": 32768}
MAX_NEW = 64


def main() -> int:
    root = pathlib.Path(sys.argv[1])
    out = pathlib.Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(root.glob("docs/**/*.md"))
    text = "\n".join(f.read_text(encoding="utf-8", errors="replace") for f in files)[:MAX_CHARS]
    print("corpus files=%d chars=%d sha16=%s" % (
        len(files), len(text), hashlib.sha256(text.encode()).hexdigest()[:16]))
    for tag, model in MODELS.items():
        tk = Tokenizer.from_gguf(model)
        ids = tk.encode(text, parse_special=True)
        print("%s vocab=%d encoded=%d" % (tag, len(tk.tokens), len(ids)))
        for name, ctx in CTX.items():
            need = ctx - MAX_NEW
            if len(ids) < need:
                print("FAIL %s-%s: only %d ids for %d needed" % (tag, name, len(ids), need))
                return 1
            path = out / ("ids-%s-%s.txt" % (tag, name))
            path.write_text(" ".join(map(str, ids[:need])) + "\n", encoding="utf-8")
            print("wrote %s prompt=%d sha16=%s" % (
                path.name, need, hashlib.sha256(path.read_bytes()).hexdigest()[:16]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
