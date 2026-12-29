#!/usr/bin/env python
"""Fork START-HERE config door: one persistent config (terminal/strata-fork-config.json) for the engine, the
model paths and the launch params -- confirmed field by field on the first start, then reused until the person
says to change it.  (owner directive 2026-12-20, plan item 1.2)

    START-HERE.bat              -> this script: config check/create/confirm flow, then serve
    START-HERE.bat --list       -> the compiled engines and the config's state, no server
    START-HERE.bat --check      -> verify the config's files, no server
    START-HERE.bat --dry-run    -> print the serve config, no server
    START-HERE.bat --yes        -> never ask: use the config and the flags as they stand
    START-HERE.bat --reconfigure -> run the field-confirmation flow even for a confirmed config

The flow (the owner's spec): no config -> create the default one and offer to change it; a config that exists
but is still the default (unconfirmed) -> read it and confirm every field; a confirmed config -> ask
"Менять конфиг?", no starts it, yes re-confirms the fields.  The engines are the ones compiled into
terminal/engine (not a fixed model list); after the engine pick, the model paths are asked one by one.

fork_setup.py keeps working as before when called directly; this door serves the same engines with the same
args templates (qwen4 / q36 / nemochonk) and the same images support (sakura).  Exit codes follow
START-HERE.bat: 0 = done (server exited, dry-run, list or check), 1 = error, 3 = nothing local is ready
(the normal setup.py starts instead).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
IMAGE_EXE = HERE.parent / "engine-image" / "strata-image.exe"
sys.path.insert(0, str(HERE / "tools" / "image"))
try:
    import sakura  # noqa: E402  (the fork's image profile; the door still works without it)
except Exception:                                    # pragma: no cover - a checkout without tools/image
    sakura = None

SCHEMA = "strata.fork-config/1"

# exe stem in terminal/engine -> (kind, default arch, required model fields, title)
ENGINE_KINDS = {
    "strata":           ("qwen4",     "qwen4exp_q4_lite", ["pack", "trunk", "ple", "tokenizer"],
                         "Qwen4 q4_lite (strata.exe)"),
    "strata-q36":       ("q36",       "qwen35moe",        ["gguf", "tokenizer"],
                         "Qwen3.6 q36 (strata-q36.exe)"),
    "strata-nemochonk": ("nemochonk", "nemochonk",        ["model"],
                         "Mistral 5 NemoChonk (strata-nemochonk.exe)"),
}
ENGINE_ORDER = ["strata", "strata-q36", "strata-nemochonk"]   # the default pick and the list order
VISION_STEMS = ("strata-vision", "strata-vision-cpu")         # helpers for serve_cfg, not engines to serve
REQUIRED_FIELDS = {kind: fields for kind, _, fields, _ in ENGINE_KINDS.values()}
FIELD_LABELS = {
    "pack": "pack (каталог q4_lite-пака)",
    "trunk": "trunk (GGUF)",
    "ple": "PLE (GGUF)",
    "tokenizer": "tokenizer (каталог)",
    "gguf": "модель (GGUF)",
    "model": "модель (GGUF-файл или каталог чекпойнта)",
}
OPTIONAL_FIELDS = {
    "qwen4": [("mmproj", "mmproj (vision, опционально)"),
              ("expert_profile", "expert profile .bin (опционально)"),
              ("draft_pack", "DFlash2 pack .pack (опционально)")],
}


def engine_dir() -> pathlib.Path:
    return pathlib.Path(os.environ.get("STRATA_FORK_ENGINE_DIR", str(HERE / "engine")))


def config_path() -> pathlib.Path:
    return pathlib.Path(os.environ.get("STRATA_FORK_CONFIG", str(HERE / "strata-fork-config.json")))


def build_json_dirs() -> list[str]:
    """The CUDA runtime dirs of the compiled engines: BUILD.json next to them, else the env override."""
    try:
        data = json.loads((engine_dir() / "BUILD.json").read_text(encoding="utf-8"))
        dirs = [str(pathlib.Path(d)) for d in data.get("cuda_dirs", []) if d]
        if dirs:
            return dirs
    except (OSError, ValueError):
        pass
    env = os.environ.get("STRATA_FORK_CUDA_DIR", "")
    return [env] if env else []


def load_build_info() -> str:
    try:
        return str(json.loads((engine_dir() / "BUILD.json").read_text(encoding="utf-8")).get("version", ""))
    except (OSError, ValueError):
        return ""


def enumerate_engines() -> list[dict]:
    """The engines compiled into terminal/engine, in ENGINE_ORDER; the vision helpers are not serve engines."""
    d = engine_dir()
    out = []
    if d.is_dir():
        found = {p.stem.lower(): str(p) for p in d.glob("*.exe")}
        for stem in ENGINE_ORDER:
            if stem in found:
                kind, arch, fields, title = ENGINE_KINDS[stem]
                out.append({"id": stem, "exe": found[stem], "kind": kind, "arch": arch,
                            "fields": fields, "title": title})
    return out


def unknown_exes() -> list[str]:
    d = engine_dir()
    if not d.is_dir():
        return []
    return sorted(p.stem.lower() for p in d.glob("*.exe")
                  if p.stem.lower() not in ENGINE_KINDS and p.stem.lower() not in VISION_STEMS)


def load_config() -> dict | None:
    try:
        data = json.loads(config_path().read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("schema") == SCHEMA:
            return data
    except (OSError, ValueError):
        pass
    return None


def save_config(cfg: dict) -> None:
    p = config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def stamp() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def default_config(engines: list[dict]) -> dict:
    e = engines[0] if engines else None
    return {"schema": SCHEMA, "confirmed": False, "confirmed_at": None,
            "engine": e["id"] if e else "", "exe": e["exe"] if e else "",
            "kind": e["kind"] if e else "", "arch": e["arch"] if e else "",
            "model_paths": {f: "" for f in (e["fields"] if e else [])},
            "params": {"context": 0, "port": 8080, "kv": "auto", "ssd": False, "draft": "auto",
                       "vision": "auto", "images": "auto", "images_profile": "quality"}}


def ask(question: str, default: str = "") -> str:
    try:
        s = input(f"  {question}").strip()
    except (EOFError, KeyboardInterrupt):
        return default
    return s or default


def ask_yes(question: str, default: bool = True) -> bool:
    hint = "[Y/n]" if default else "[y/N]"
    try:
        s = input(f"  {question} {hint}: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return default
    if not s:
        return default
    return s in ("y", "yes", "да", "д")


def ask_int(question: str, default: int) -> int:
    s = ask(f"{question} [{default}]: ", str(default))
    try:
        return int(s)
    except ValueError:
        return default


def ask_choice(question: str, choices: list[str], default: str) -> str:
    while True:
        s = ask(f"{question} [{'/'.join(choices)}] [{default}]: ", default)
        if s in choices:
            return s
        print("  ? — введи одно из: " + ", ".join(choices))


def confirm_engine(cfg: dict, engines: list[dict]) -> dict:
    if not engines:
        print("  в terminal/engine нет распознанных движков — укажи путь к exe вручную")
        cfg["exe"] = ask(f"путь к exe (Enter — оставить) [{cfg.get('exe', '')}]: ", cfg.get("exe", ""))
        return cfg
    print("  Движки (скомпилированы в terminal/engine):")
    for i, e in enumerate(engines, 1):
        mark = "*" if e["id"] == cfg.get("engine") else " "
        print(f"    {i}){mark} {e['id']:18s} {e['title']}")
    ids = [e["id"] for e in engines]
    cur = cfg.get("engine") or ""
    default = cur if cur in ids else ids[0]
    while True:
        s = ask(f"Выбери номер или имя [{default}]: ", default)
        if s.isdigit() and 1 <= int(s) <= len(ids):
            s = ids[int(s) - 1]
        if s in ids:
            break
        print("  ? — введи номер из списка или имя движка")
    e = engines[ids.index(s)]
    cfg["engine"], cfg["exe"], cfg["kind"], cfg["arch"] = e["id"], e["exe"], e["kind"], e["arch"]
    cfg["exe"] = ask(f"путь к exe (Enter — оставить) [{cfg['exe']}]: ", cfg["exe"])
    cfg["arch"] = ask(f"arch (Enter — оставить) [{cfg['arch']}]: ", cfg["arch"])
    return cfg


def clean_path(value: str) -> str:
    """Explorer's "Copy path" pastes the value wrapped in double quotes; pathlib then reads it as a missing file."""
    s = value.strip()
    while len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1].strip()
    return s


def confirm_model_paths(cfg: dict) -> dict:
    mp = cfg.setdefault("model_paths", {})
    for f in REQUIRED_FIELDS.get(cfg.get("kind", ""), []):
        cur = mp.get(f, "")
        state = cur if cur else "(не задано — введи путь)"
        mp[f] = clean_path(ask(f"{FIELD_LABELS.get(f, f)} (Enter — оставить) [{state}]: ", cur))
    for f, label in OPTIONAL_FIELDS.get(cfg.get("kind", ""), []):
        cur = mp.get(f, "")
        mp[f] = clean_path(ask(f"{label} (Enter — оставить/пусто) [{cur}]: ", cur))
    return cfg


def confirm_params(cfg: dict) -> dict:
    p = cfg.setdefault("params", {})
    p["context"] = ask_int("context (0 = авто под машину)", int(p.get("context", 0) or 0))
    p["port"] = ask_int("port", int(p.get("port", 8080) or 8080))
    p["kv"] = ask_choice("kv (qwen4; auto = дефолт движка: fp8-микс по слоям + kv-resident)",
                         ["auto", "fp16", "fp8", "k8v4", "q4_0"],
                         p.get("kv", "auto"))
    p["ssd"] = ask_yes("experts stream с SSD (--ssd-experts)?", bool(p.get("ssd", False)))
    p["draft"] = ask_choice("draft (qwen4 drafter)", ["auto", "mtp", "dflash2"], p.get("draft", "auto"))
    p["vision"] = ask_choice("vision", ["auto", "on", "off"], p.get("vision", "auto"))
    return cfg


def confirm_all(cfg: dict, engines: list[dict]) -> dict:
    return confirm_params(confirm_model_paths(confirm_engine(cfg, engines)))


def mark_confirmed(cfg: dict) -> None:
    cfg["confirmed"] = True
    cfg["confirmed_at"] = stamp()


def tokenizer_stop_ok(tok_dir: str) -> bool:
    """A stripped vocab writes <|im_end|> as six ordinary tokens, so no EOS is ever seen; the pack's has it whole."""
    try:
        vocab = json.loads((pathlib.Path(tok_dir) / "vocab.json").read_text(encoding="utf-8"))
    except Exception:
        return False
    return "<|im_end|>" in vocab


def check(cfg: dict) -> tuple[bool, list[str]]:
    missing = []
    exe = cfg.get("exe", "")
    if not exe or not pathlib.Path(exe).exists():
        missing.append(exe or "(exe не задан)")
    mp = cfg.get("model_paths", {})
    for f in REQUIRED_FIELDS.get(cfg.get("kind", ""), []):
        p = mp.get(f, "")
        if not p or not pathlib.Path(p).exists():
            missing.append(f"{f}: {p or '(пусто)'}")
    tok = mp.get("tokenizer", "")
    if tok and pathlib.Path(tok).is_dir() and not tokenizer_stop_ok(tok):
        missing.append(tok + " (vocab без <|im_end|>)")
    return (not missing), missing


def auto_context() -> int:
    """The window this machine can actually hold.  Rule measured on this rig: 8 GiB VRAM + 32 GiB RAM carries
    204800 tokens at kv q4_0; smaller cards or less RAM get 32768 at fp16."""
    vram = 0
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                      text=True, timeout=10)
        vram = max(int(x) for x in out.split() if x.strip().isdigit())
    except Exception:
        pass
    ram_gib = 0
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            ram_gib = m.ullTotalPhys / (1024 ** 3)
    except Exception:
        pass
    if vram >= 7500 and ram_gib >= 28:
        return 204800
    return 32768


def ensure_deps() -> bool:
    """The venv START-HERE made has no serve packages until setup.py runs; install the pinned runtime set
    (requirements.txt) the first time, as fork_setup.py does."""
    try:
        import jinja2  # noqa: F401
        return True
    except Exception:
        pass
    req = HERE / "requirements.txt"
    if not req.exists():
        print(f"  {req} not found")
        return False
    print("  installing the serve runtime packages (first start) ...")
    rc = subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-r", str(req)])
    if rc != 0:
        print("  pip install failed; run: python -m pip install -r terminal/requirements.txt")
        return False
    return True


def images_ready(profile: str = "quality") -> tuple[bool, list[str]]:
    if sakura is None:
        return False, ["tools/image/sakura.py not found"]
    missing = [] if IMAGE_EXE.exists() else [str(IMAGE_EXE)]
    dit, te = sakura.PROFILES[profile][0], sakura.PROFILES[profile][5]
    for name in (dit, te, "vae"):
        p = sakura.path(sakura.MODELS_DIR, name)
        if not p.exists() or p.stat().st_size != sakura.FILES[name][1]:
            missing.append(str(p))
    return (not missing), missing


def warm_images(profile: str) -> None:
    """IMG-WARM: page the image profile's weights in, in the background, so the first request is warm."""
    if sakura is None or not IMAGE_EXE.is_file():
        return
    try:
        sec = sakura.section(sakura.MODELS_DIR, IMAGE_EXE, profile=profile)
        cmd = [str(IMAGE_EXE), "--warm", "--te", sec["te"], "--dit", sec["dit"], "--vae", sec["vae"]]
        env = {**os.environ, "PATH": os.pathsep.join(build_json_dirs()) + os.pathsep + os.environ.get("PATH", "")}
        subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
    except Exception:
        pass


def serve_cfg(cfg: dict, ctx: int, port: int, ssd: bool = False, draft: str = "auto",
              vision: str = "auto", images: bool = False, images_profile: str = "quality") -> dict:
    """The serve.server run config for the engine kind, with the same args templates fork_setup.py measured."""
    kind = cfg.get("kind", "")
    mp = cfg.get("model_paths", {})
    exe = cfg.get("exe", "")
    name = cfg.get("engine", "model")
    kv = cfg.get("params", {}).get("kv", "auto")
    if kind == "qwen4":
        args = ["--pack", mp.get("pack", ""),
                "--native", mp.get("trunk", ""),
                "--native-dense-gguf", mp.get("trunk", ""),
                "--ple-gguf", mp.get("ple", "")]
        if mp.get("expert_profile"):
            args += ["--expert-profile", mp["expert_profile"]]
        args += ["--expert-cache", "auto", "--mmap-experts", "--resident-cpu-experts",
                 "--prefill", "4096", "--ple-io", "direct", "--max-context", str(ctx)]
        # --resident-cpu-experts alone is all-or-nothing: it needs the whole complement to fit in available RAM
        # minus a fixed 8 GiB, so a 200K context (the KV leaves ~21 GiB of a 32 GB PC) refuses to start.  A budget
        # caps the same copy at its 4 GiB headroom and clamps with a warning instead, keeping the hottest experts
        # resident.  24 GiB is above the 14.08 GiB complement, so the engine clamps it to what the RAM allows.
        resident_gib = cfg.get("params", {}).get("resident_gib")
        if resident_gib is None:
            resident_gib = 24 if ctx > 32768 else 0
        if int(resident_gib) > 0:
            args += ["--resident-budget-gib", str(int(resident_gib))]
        # an explicit kv wins; auto leaves --kv to the engine, whose default since 1ad0a16b6 is the fp8 per-layer
        # mix + kv-resident - faster than --kv q4_0 and the arm the accuracy policy allows (q4 KV is banned)
        if kv in ("fp16", "fp8", "k8v4", "q4_0"):
            args += ["--kv", kv]
            if ctx > 32768:
                args += ["--vram-reserve-mib", "512"]
        elif ctx <= 32768:
            args += ["--kv", "fp16"]
        if ssd:
            args += ["--ssd-experts"]        # colibri-style cold tier, already in generate.cpp
        draft_on = draft == "dflash2" and bool(mp.get("draft_pack"))
        if draft == "dflash2" and not draft_on:
            print("  draft dflash2: draft_pack не задан — остаётся MTP (--spec 2)")
        args += ["--draft-model", mp["draft_pack"]] if draft_on else ["--spec", "2"]
    elif kind == "q36":
        args = ["--native", mp.get("gguf", ""),
                "--max-context", str(ctx), "--chunk", "128", "--batch", "1", "--prefill", "2048",
                "--mtp", "0", "--draft-vocab", "8192", "--kv-type", "q4_0",
                "--vram-reserve-mib", "512", "--att-mb", "256"]
        if ctx > 32768:
            args += ["--no-graph"]
    elif kind == "nemochonk":
        # the Strata engine line protocol over stdin/stdout: --model is a GGUF file or a checkpoint directory
        args = ["--model", mp.get("model", ""), "--serve", "--ctx", str(ctx)]
    else:
        args = []
    cfgd = {"exe": exe, "cwd": str(pathlib.Path(exe).parent) if exe else "", "args": args,
            "tokenizer": mp.get("tokenizer", ""), "model_name": name, "arch": cfg.get("arch", ""),
            "lib_dirs": ([str(pathlib.Path(exe).parent)] if exe else []) + build_json_dirs(),
            "log": str(pathlib.Path(tempfile.gettempdir()) / f"strata-fork-{name}-{port}.log"),
            "port": port, "lazy_load": False, "min_free_vram_mib": 0}
    if kind == "qwen4":
        if draft_on:
            cfgd["drafting"] = "dflash2"     # drafting.apply: --draft dflash2, the pack, --spec 6, --draft-conf
        vexe = os.environ.get("STRATA_FORK_VISION_EXE", str(engine_dir() / "strata-vision.exe"))
        mmproj = os.environ.get("STRATA_FORK_VISION_MMPROJ") or mp.get("mmproj", "")
        env_off = os.environ.get("STRATA_FORK_VISION", "").lower() in ("off", "no", "0")
        if vision != "off" and not env_off:
            if pathlib.Path(vexe).is_file() and mmproj and pathlib.Path(mmproj).is_file():
                args += ["--vision"]         # pictures: strata-vision reads them from the mmproj
                cfgd["vision"] = {"exe": vexe, "mmproj": mmproj, "model": mp.get("ple", ""),
                                  "gpu": os.environ.get("STRATA_FORK_VISION_GPU", "1").lower()
                                         not in ("0", "off", "cpu")}
            elif vision == "on":
                print("  vision: on, но strata-vision.exe или mmproj нет — картинки выключены")
    if images and sakura is not None:
        # the image job shares the GPU through gpu_policy; "profiles" lets one request pick another model/steps
        img = sakura.section(sakura.MODELS_DIR, IMAGE_EXE, profile=images_profile)
        img["profiles"] = {pname: sakura.section(sakura.MODELS_DIR, IMAGE_EXE, profile=pname)
                           for pname in sakura.PROFILES}
        cfgd["images"] = img
    return cfgd


def show_list(engines: list[dict]) -> int:
    version = load_build_info()
    print(f"  Движки (terminal/engine{', engine ' + version if version else ''}):")
    for e in engines:
        print(f"    {e['id']:18s} {e['title']}")
    for stem in unknown_exes():
        print(f"    {stem:18s} (не распознан — движок форка)")
    if not engines:
        print("    (нет распознанных — собери движки в terminal/engine или укажи exe в конфиге)")
    cfg = load_config()
    if cfg is None:
        print(f"  конфиг: нет — первый запуск создаст {config_path()}")
    else:
        ok, missing = check(cfg)
        state = "ready" if ok else "не готов: " + ", ".join(missing)
        print(f"  конфиг: {config_path()}")
        print(f"    движок: {cfg.get('engine') or '(не задан)'}  подтверждён: {cfg.get('confirmed')}  [{state}]")
    if sakura is not None:
        iok, imiss = images_ready("quality")
        print(f"  images  {sakura.MODEL_NAME} ({'ready' if iok else 'off: ' + ', '.join(imiss)})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Fork START-HERE config door: engine, model paths and launch params from "
                    "terminal/strata-fork-config.json, confirmed field by field")
    ap.add_argument("--engine", default=None,
                    help="engine id from --list; skips the engine pick and is written to the config")
    ap.add_argument("--context", type=int, default=0,
                    help="0 = the config's context (the config's 0 = auto_context(), this machine's window)")
    ap.add_argument("--port", type=int, default=None, help="override the config's port for this run")
    ap.add_argument("--list", action="store_true", help="the compiled engines and the config's state, no server")
    ap.add_argument("--check", action="store_true", help="verify the config's files, no server")
    ap.add_argument("--dry-run", action="store_true", help="print the serve config (engine, files, flags) and exit")
    ap.add_argument("--yes", action="store_true", help="never ask: use the config and the flags as they stand")
    ap.add_argument("--reconfigure", action="store_true",
                    help="run the field-confirmation flow even for a confirmed config")
    ap.add_argument("--ssd", action="store_true", default=None,
                    help="experts stream from the SSD (--ssd-experts) for this run")
    ap.add_argument("--draft", choices=["auto", "mtp", "dflash2"], default=None,
                    help="qwen4 drafter for this run: auto = MTP (--spec 2); dflash2 needs the config's draft_pack")
    ap.add_argument("--vision", choices=["auto", "on", "off"], default=None,
                    help="vision for this run (auto: on when strata-vision.exe and the mmproj are there)")
    ap.add_argument("--images", choices=["auto", "on", "off"], default=None,
                    help="image generation through strata-image for this run")
    ap.add_argument("--images-profile", dest="images_profile", default=None,
                    choices=(sorted(sakura.PROFILES) if sakura else ["quality"]),
                    help="image profile for this run (quality, viggle4/viggle4_q8, chatr_bf16, ...)")
    a = ap.parse_args(argv)

    engines = enumerate_engines()
    if a.list:
        return show_list(engines)

    interactive = not a.yes and (sys.stdin.isatty() or os.environ.get("STRATA_FORK_INTERACTIVE") == "1")
    cfg = load_config()
    created = cfg is None
    if created:
        cfg = default_config(engines)
        save_config(cfg)
        print(f"  создан конфиг по умолчанию: {config_path()}")
    talk = interactive and not (a.dry_run or a.check)
    if talk and (created or not cfg.get("confirmed") or a.reconfigure):
        if created and not ask_yes("Изменить его сейчас?", True):
            print("  конфиг остаётся по умолчанию")
        else:
            print("  подтверди поля конфига (Enter оставляет значение)")
            cfg = confirm_all(cfg, engines)
        mark_confirmed(cfg)
        save_config(cfg)
    elif talk and ask_yes("Менять конфиг?", False):
        cfg = confirm_all(cfg, engines)
        mark_confirmed(cfg)
        save_config(cfg)

    if a.engine:
        e = next((x for x in engines if x["id"] == a.engine), None)
        if e is None:
            print(f"  ? — движок {a.engine} не найден в {engine_dir()} (см. --list)")
            return 1
        cfg["engine"], cfg["exe"], cfg["kind"], cfg["arch"] = e["id"], e["exe"], e["kind"], e["arch"]
        save_config(cfg)

    p = cfg.get("params", {})
    ctx = a.context if a.context > 0 else int(p.get("context", 0) or 0)
    if ctx <= 0:
        ctx = auto_context()
        print(f"  context: {ctx} (auto for this machine)")
    port = a.port if a.port is not None else int(p.get("port", 8080) or 8080)
    ssd = a.ssd if a.ssd is not None else bool(p.get("ssd", False))
    draft = a.draft or p.get("draft", "auto")
    vision = a.vision or p.get("vision", "auto")
    images = a.images or p.get("images", "auto")
    images_profile = a.images_profile or p.get("images_profile", "quality")

    ok, missing = check(cfg)
    if not ok:
        print(f"  конфиг {config_path()}: missing {', '.join(missing)}")
        print("  falling back to the normal setup")
        return 3
    if a.check:
        iok, imiss = images_ready(images_profile)
        print(f"  {cfg.get('engine')}: ready ({cfg.get('exe')})")
        print(f"  images: {'ready' if iok else 'off (' + ', '.join(str(x) for x in imiss) + ')'}")
        return 0
    iok, imiss = images_ready(images_profile)
    if images == "on" and not iok:
        print(f"  image generation: missing {', '.join(str(x) for x in imiss)}")
        return 1
    images_on = iok if images == "auto" else images == "on"
    run_cfg = serve_cfg(cfg, ctx, port, ssd=ssd, draft=draft, vision=vision,
                        images=images_on, images_profile=images_profile)
    if a.dry_run:
        print(json.dumps(run_cfg, ensure_ascii=False, indent=1))
        return 0
    if not ensure_deps():
        return 1
    cfgp = pathlib.Path(tempfile.gettempdir()) / f"strata-fork-{cfg.get('engine', 'model')}-{port}.json"
    cfgp.write_text(json.dumps(run_cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    cuda_dirs = build_json_dirs()
    env = {**os.environ, "PATH": os.pathsep.join(cuda_dirs) + os.pathsep + os.environ.get("PATH", "")} \
        if cuda_dirs else os.environ
    if images_on:
        warm_images(images_profile)          # the first picture then reads no weights from the SSD
    print(f"  {cfg.get('engine')} ({cfg.get('arch')})")
    print(f"  files: {', '.join(f for f in REQUIRED_FIELDS.get(cfg.get('kind', ''), []))}"
          f"{' + mmproj (vision)' if 'vision' in run_cfg else ''}")
    print(f"  flags: {' '.join(run_cfg['args'])}")
    print(f"  OpenAI base URL: http://127.0.0.1:{port}/v1")
    print(f"  web UI: http://127.0.0.1:{port}/")
    return subprocess.call([sys.executable, "-m", "serve.server", "--engine", "strata",
                            "--config", str(cfgp), "--port", str(port)], cwd=str(HERE), env=env)


if __name__ == "__main__":
    raise SystemExit(main())