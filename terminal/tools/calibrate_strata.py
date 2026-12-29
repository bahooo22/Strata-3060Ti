"""tools/calibrate_strata.py - domain-tagged routing traces for the GGUF Guillotine calibrator.

Runs the engine once per corpus prompt with `--dump-routing` and files the traces by domain, which is
what `scanner_strata/build_map.py` in the guillotine repository turns into a calibration map:

    python tools/calibrate_strata.py CONFIG.json OUTDIR [--corpus FILE] [--max-new 250] [--domains code,math]
    python tools/calibrate_strata.py CONFIG.json OUTDIR --build-map --keep 160

CONFIG.json is a run config setup wrote (strata-*.json: "exe", "args", "env", "tokenizer", "cwd"). The engine
runs as `exe args... --tokens-file F --max-new N --greedy` (--serve and --batch dropped), so the trace carries
the router's own weights: the serve and verify paths write unit weights instead (generate.cpp:2058-2068).
`--prompt-phase` adds a `--max-new 1` run per prompt to capture the routing of the prompt itself, which
`collect_profile_traces.py` deliberately does not count.

Traces go to OUTDIR/<domain>/cNN.trace (NN is the corpus index, so a restart continues where it stopped),
plus OUTDIR/manifest.json with token counts and wall clock. --build-map needs --guillotine (default
$GUILLOTINE_HOME) and writes the map, the text profile and the rank STRP into OUTDIR.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import strata_tokenizer as ST  # noqa: E402

GEOMETRY_WARNING = "outside 0.."


def load_tokenizer(tdir):
    tdir = Path(tdir)
    vocab = json.loads((tdir / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    return ST.Tokenizer(toks, (tdir / "merges.txt").read_text(encoding="utf-8").split("\n"),
                        json.loads((tdir / "token_type.json").read_text()))


def drop(args, flag, with_value=False):
    args = list(args)
    while flag in args:
        i = args.index(flag)
        del args[i:i + (2 if with_value else 1)]
    return args


def guillotine_scanner(home):
    path = Path(home) / "scanner_strata"
    if not (path / "build_map.py").exists():
        sys.exit(f"ERROR: no scanner_strata/build_map.py under {home} (pass --guillotine or set GUILLOTINE_HOME)")
    sys.path.insert(0, str(path))
    return path


def model_geometry(home, model):
    if model is None:
        return "unknown (the config carries no --native and --model was not passed)"
    sys.path.insert(0, str(Path(home)))
    import gguf_guillotine as GG  # noqa: E402

    meta = GG.analyze_model([GG.parse_gguf(Path(model))])
    return (f"{meta['arch']}: {len(meta['moe_layers'])} MoE layers x {meta['n_experts']} experts, "
            f"top_k={meta['top_k']}, expert_groups={meta['n_expert_groups']}")


def dll_dirs(exe):
    """strata.exe needs the shared DLLs from <Strata>/bin and the CUDA bins named in BUILD.json."""
    here = Path(exe).resolve().parent
    found, seen = [], set()

    def add(candidate):
        text = str(candidate)
        if os.path.isdir(text) and text.lower() not in seen:
            seen.add(text.lower())
            found.append(text)

    build = here / "BUILD.json"
    if build.exists():
        for d in json.loads(build.read_text(encoding="utf-8")).get("cuda_dirs", []):
            add(Path(d))
    for up in range(4):
        add(here.parents[up] / "bin")
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("outdir")
    ap.add_argument("--corpus", default=str(ROOT.parent / "tools" / "bench" / "profile_corpus.json"))
    ap.add_argument("--guillotine", default=os.environ.get("GUILLOTINE_HOME",
                        r"E:\eXample\Documents\Source\Github\Fork\gguf-guillotine"))
    ap.add_argument("--max-new", type=int, default=250)
    ap.add_argument("--domains", help="comma-separated corpus tags to run (default: every tag in the corpus)")
    ap.add_argument("--only", help="comma-separated prompt numbers (default all)")
    ap.add_argument("--prompt-phase", action="store_true", help="also trace the prompt's own routing (--max-new 1)")
    ap.add_argument("--force", action="store_true", help="re-run prompts whose trace already exists")
    ap.add_argument("--build-map", action="store_true", help="call build_map.py when the traces are done")
    ap.add_argument("--model", help="source GGUF for the map geometry (default: --native from the config)")
    ap.add_argument("--keep", type=int, default=160)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the first command, run nothing")
    a = ap.parse_args()

    scanner = guillotine_scanner(a.guillotine)
    import domains as D  # noqa: E402

    cfg = json.load(open(a.config, encoding="utf-8-sig"))
    corpus = json.load(open(a.corpus, encoding="utf-8"))
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    model = a.model or (cfg["args"][cfg["args"].index("--native") + 1] if "--native" in cfg["args"] else None)
    wanted = {x.strip().lower() for x in a.domains.split(",")} if a.domains else None
    only = {int(x) for x in a.only.split(",")} if a.only else None

    plan = []
    for n, c in enumerate(corpus):
        tag = str(c.get("d", "custom")).lower()
        if wanted and tag not in wanted:
            continue
        if only is not None and n not in only:
            continue
        domain = D.domain_of_tag(tag)
        plan.append((n, domain, tag, str(c.get("p") or c.get("prompt") or "")))
    if not plan:
        sys.exit(f"ERROR: no corpus prompt matched --domains {a.domains} in {a.corpus}")

    per_domain = {}
    for n, domain, tag, _text in plan:
        per_domain.setdefault(domain, []).append(n)
    print("[calibrate] " + ", ".join(f"{d}: {len(v)} prompts" for d, v in sorted(per_domain.items())))
    print(f"[calibrate] {len(plan)} runs x ~{a.max_new} tokens, engine {cfg['exe']}")
    print(f"[calibrate] model geometry: {model_geometry(a.guillotine, model)}")
    if a.dry_run:
        print(f"[calibrate] dry run, model={model}, traces in {out}")
        first = sorted(per_domain)[0]
        print(f"[calibrate] would run: {cfg['exe']} ... --tokens-file F --max-new {a.max_new} --greedy "
              f"--dump-routing {out / first / f'c{per_domain[first][0]:02d}.trace'}")
        return

    tok = load_tokenizer(cfg["tokenizer"])
    args0 = drop(drop(cfg["args"], "--serve"), "--batch", True)
    env0 = dict(os.environ)
    env0.update({k: str(v) for k, v in cfg.get("env", {}).items()})
    extra = dll_dirs(cfg["exe"])
    if extra:
        env0["PATH"] = os.pathsep.join(extra + [env0.get("PATH", "")])
        print(f"[calibrate] DLL dirs prepended to PATH: {', '.join(extra)}", flush=True)
    cwd = cfg.get("cwd") or None
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"domains": {}}
    started = time.time()

    for n, domain, tag, text in plan:
        folder = out / domain
        folder.mkdir(parents=True, exist_ok=True)
        runs = [(folder / f"c{n:02d}.trace", a.max_new)]
        if a.prompt_phase:
            runs.append((folder / f"c{n:02d}.prefill.trace", 1))
        for trace, max_new in runs:
            entry = {"trace": str(trace.relative_to(out)), "domain": domain, "tag": tag,
                     "max_new": max_new, "prompt_tokens": 0, "elapsed_s": 0, "rc": None}
            if trace.exists() and trace.stat().st_size > 0 and not a.force:
                print(f"[skip] {entry['trace']}", flush=True)
                continue
            ids = tok.encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                             parse_special=True)
            tf = trace.with_suffix(".tok")
            tf.write_text(",".join(str(i) for i in ids))
            entry["prompt_tokens"] = len(ids)
            cmd = [cfg["exe"]] + args0 + ["--tokens-file", str(tf), "--max-new", str(max_new), "--greedy",
                                          "--dump-routing", str(trace)]
            t0 = time.time()
            r = subprocess.run(cmd, cwd=cwd, env=env0, capture_output=True, text=True)
            entry["elapsed_s"] = round(time.time() - t0, 1)
            entry["rc"] = r.returncode
            if GEOMETRY_WARNING in (r.stderr or ""):
                line = next(l for l in r.stderr.splitlines() if GEOMETRY_WARNING in l)
                print(f"[warn] {line.strip()} - the compiled geometry does not match this model", file=sys.stderr)
            if r.returncode != 0 or not trace.exists() or trace.stat().st_size == 0:
                print(f"[fail] {entry['trace']} rc={r.returncode}: {(r.stderr or '')[-400:]}", file=sys.stderr)
                json.dump(manifest, open(manifest_path, "w", encoding="utf-8"), indent=1)
                sys.exit(1)
            tf.unlink(missing_ok=True)
            print(f"[{len(manifest['domains'].get(domain, [])) + 1}] {domain}/c{n:02d} "
                  f"({max_new} tok window): {entry['elapsed_s']}s, {trace.stat().st_size} B", flush=True)
            manifest["domains"].setdefault(domain, []).append(entry)
            json.dump(manifest, open(manifest_path, "w", encoding="utf-8"), indent=1)

    print(f"[calibrate] done in {time.time() - started:.0f} s, traces in {out}")
    if not a.build_map:
        print(f"[calibrate] next: python {scanner / 'build_map.py'} --traces {out} --model <gguf> "
              f"--out-mri calib.json --out-prof q.prof --out-strp q-{a.keep}e.bin --keep {a.keep}")
        return
    if not model:
        sys.exit("ERROR: --build-map needs --model (the config carries no --native path)")
    import build_map as BM  # noqa: E402

    sys.argv = ["build_map.py", "--traces", str(out), "--model", str(model), "--keep", str(a.keep),
                "--out-mri", str(out / f"calib_{a.keep}e.json"),
                "--out-prof", str(out / f"q{a.keep}e.prof"),
                "--out-strp", str(out / f"q{a.keep}e.strp"),
                "--note", f"calibrate_strata.py on {Path(a.config).name}"]
    BM.main()


if __name__ == "__main__":
    main()
