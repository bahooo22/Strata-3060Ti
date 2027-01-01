#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GPU-parity для мержа 0ad1f3d24: q36 serve-протокол (GEN -> T... -> DONE), одна рука.

Мера переиспользует w13_full_parity.py (2026-12-23), меняя только набор аргументов:
обе модели (qwen35moe и qwen4exp) грузатся одним strata-q36.exe через --model.

usage: python parity_q36_0ad1.py --exe PATH --model GGUF --ids-file PATH --ctx 4096 \
       --max-new 64 --tag base-kat-4k --out DIR
"""
import argparse
import hashlib
import json
import os
import pathlib
import queue
import re
import subprocess
import threading
import time

CUDA_PATH = r"F:/CUDA/cuda-13.3/bin"
CUDA_X64 = r"F:/CUDA/cuda-13.3/bin/x64"
CUDA_LIB = r"F:/CUDA/cuda-13.3/lib/x64"
# strata-q36 грузит только qwen35moe ("strata-q36 runs Qwen3.6-35B-A3B (qwen35moe) files only"),
# поэтому qwen4exp идёт через strata.exe с тем же serve-протоколом GEN -> T -> DONE
PACK = r"D:/Strata/packs/qwen4-abiray-iq4"
TRUNK = r"D:/Strata/models/Abiray/trunk-abiray-iq4.gguf"
EXPERT_PROFILE = r"C:/Projects/Strata-3060Ti/tmp/qwen4-profile.bin"
T_RE = re.compile(r"^T (\d+)")
DONE_RE = re.compile(r"^DONE (\d+) (\d+) ([\d.]+) ([\d.]+) (\w+)")
ERR_RE = re.compile(r"^ERR (.*)")
IGN_RE = re.compile(r"ignoring (\S+).*\(not an option")


def sha16(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--route", choices=("q36", "q4"), default="q36")
    ap.add_argument("--deadline", type=int, default=900)
    ap.add_argument("--q4-cache", default="auto", help="--expert-cache значение (число фиксирует слоты)")
    ap.add_argument("--extra", action="append", default=[], help="дополнительный флаг движку, повторяемый")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE в окружение прогона, повторяемый")
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = [int(x) for x in pathlib.Path(a.ids_file).read_text(encoding="utf-8").split()]
    if a.route == "q4":
        args = [a.exe, "--pack", PACK, "--native", TRUNK, "--native-dense-gguf", TRUNK,
                "--ple-gguf", a.model, "--expert-profile", EXPERT_PROFILE, "--expert-cache", a.q4_cache,
                "--spec", "2", "--prefill", "4096", "--ple-io", "direct",
                "--max-context", str(a.ctx), "--kv", "fp16", "--vram-reserve-mib", "256"]
    else:
        args = [a.exe, "--model", a.model, "--max-context", str(a.ctx),
                "--kv", "q4_0", "--chunk", "128", "--batch", "1", "--prefill", "2048",
                "--super-chunk", "8", "--att-mb", "256", "--vram-reserve-mib", "512",
                "--mtp", "0"]
    args += sum((e.split() for e in a.extra), []) + ["--serve"]
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([CUDA_PATH, CUDA_X64, CUDA_LIB, env.get("PATH", "")])
    for pair in a.env:
        k, _, v = pair.partition("=")
        env[k] = v

    log = out / (a.tag + ".log")
    gen: list[int] = []
    done_m: tuple | None = None
    err = ""
    ignored: list[str] = []
    t0 = time.time()
    with open(log, "wb", buffering=0) as fh:
        p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, env=env)
        q: queue.Queue = queue.Queue()

        def _reader():
            try:
                for line in iter(p.stdout.readline, b""):
                    q.put(line)
            except Exception:
                pass
            finally:
                q.put(None)

        payload = ("GEN %d %s\n" % (a.max_new, ",".join(map(str, ids)))).encode()

        def _writer():
            try:
                p.stdin.write(payload)
                p.stdin.flush()
            except Exception:
                pass

        threading.Thread(target=_writer, daemon=True).start()
        threading.Thread(target=_reader, daemon=True).start()
        deadline = t0 + a.deadline
        while True:
            remain = deadline - time.monotonic()
            if remain <= 0:
                err = (err + " deadline").strip()
                break
            try:
                line = q.get(timeout=min(remain, 5.0))
            except queue.Empty:
                continue
            if line is None:
                break
            fh.write(line)
            s = line.decode("utf-8", "replace").strip()
            m = T_RE.match(s)
            if m:
                gen.append(int(m.group(1)))
                continue
            m = DONE_RE.match(s)
            if m:
                done_m = m.groups()
                break
            m = ERR_RE.match(s)
            if m:
                err = m.group(1)
                continue
            m = IGN_RE.search(s)
            if m:
                ignored.append(m.group(1))
        if p.poll() is None:
            try:
                p.stdin.write(b"QUIT\n")
                p.stdin.close()
            except Exception:
                pass
        try:
            rc = p.wait(timeout=90)
        except subprocess.TimeoutExpired:
            p.kill()
            rc = p.wait(timeout=30)
            err = (err + " killed").strip()
    wall = round(time.time() - t0, 1)
    rec = {"tag": a.tag, "exe": a.exe, "exe_sha256_16": sha16(pathlib.Path(a.exe)),
           "model": a.model, "ctx": a.ctx, "prompt_ids": len(ids), "max_new": a.max_new,
           "route": a.route, "engine_args": args[1:], "env_extra": list(a.env),
           "rc": rc, "wall_s": wall, "n_gen": len(gen),
           "gen_sha256": hashlib.sha256("\n".join(map(str, gen)).encode()).hexdigest() if gen else "",
           "gen_head": gen[:16], "done": done_m or (), "err": err,
           "ignored_flags": sorted(set(ignored)), "log": str(log),
           "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(out / "runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False))
    return 0 if (rc == 0 and gen and not err) else 1


if __name__ == "__main__":
    raise SystemExit(main())
