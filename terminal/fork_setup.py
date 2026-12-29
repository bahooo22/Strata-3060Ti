#!/usr/bin/env python
"""Fork START-HERE: serve the local Qwen4 q4_lite builds (Abiray / bartowski IQ4_XS) or KAT (qwen35moe) on the fork engines.

The upstream setup.py installs the upstream engines from the signed feed; this fork keeps its own engines and
packs on disk. This script is the fork's front door: it checks the local engine binaries and model files, writes
the serve.server config and starts the model. Without --model it first prints the list of models to pick from,
then starts the chosen one with its measured best settings.

    START-HERE.bat                -> this script: pick a model from the list, start it with the best settings
    START-HERE.bat --list         -> what is installed and where
    START-HERE.bat --check        -> verify files, no server
    START-HERE.bat --model bartowski -> skip the menu
    START-HERE.bat --port 8090

Best settings measured on an RTX 3060 Ti 8 GiB / 32 GiB RAM (engine 0.1.80, 15.12.2026), both IQ4_XS models:
  --expert-cache auto --mmap-experts --resident-cpu-experts  (page-locked RAM expert copy + GPU cache; the
      resident-arena default does not fit 32 GiB RAM; --resident-experts hits the pinned-memory limit)
  --prefill 4096 --spec 2 --ple-io direct --expert-profile tmp/qwen4-profile.bin
  --kv fp16 at 32k; --kv q4_0 --vram-reserve-mib 512 above 32k (160k/200k run with these)
  --vision (GPU picture reader; with little VRAM free, STRATA_VIT_VRAM_MIB=200 streams the reader's layers, 195 MiB)
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
CUDA = r"C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.3/bin/x64"
IMAGE_EXE = HERE.parent / "engine-image" / "strata-image.exe"
sys.path.insert(0, str(HERE / "tools" / "image"))
import sakura  # noqa: E402  (the fork's image profile: Sakura Qwen-Image-2.1-Turbo Uncensored)
ENGINE_DIR = HERE / "engine"                     # the merged engines shipped next to this file
STRATA_EXE = os.environ.get("STRATA_FORK_STRATA_EXE", str(ENGINE_DIR / "strata.exe"))
Q36_EXE = os.environ.get("STRATA_FORK_Q36_EXE", str(ENGINE_DIR / "strata-q36.exe"))
QWEN4_PROFILE = r"C:/Projects/Strata-3060Ti/tmp/qwen4-profile.bin"
VISION_EXE = os.environ.get("STRATA_FORK_VISION_EXE", str(ENGINE_DIR / "strata-vision.exe"))

MODELS = {
    "abiray": {
        "title": "Abiray Qwen4-35B-A3B IQ4_XS (q4_lite)",
        "engine": "qwen4",
        "exe": STRATA_EXE,
        "pack": r"D:/Strata/packs/qwen4-abiray-iq4",
        "trunk": r"D:/Strata/qwen4/trunk-abiray-iq4.gguf",
        "ple": r"D:/Strata/models/Abiray/Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf",
        "tokenizer": r"D:/Strata/packs/qwen4-abiray-iq4/tokenizer",
        "mmproj": r"D:/Strata/models/Abiray/mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf",
        "arch": "qwen4exp_q4_lite",
    },
    "bartowski": {
        "title": "bartowski OpenUncensored Qwen4-35B-A3B IQ4_XS (q4_lite)",
        "engine": "qwen4",
        "exe": STRATA_EXE,
        "pack": r"D:/Strata/packs/qwen4-bartowski-iq4",
        "trunk": r"D:/Strata/qwen4/trunk-bartowski-iq4.gguf",
        "ple": r"D:/Strata/models/bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf",
        "tokenizer": r"D:/Strata/packs/qwen4-bartowski-iq4/tokenizer",
        "mmproj": r"D:/Strata/models/bartowski/mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-bf16.gguf",
        "arch": "qwen4exp_q4_lite",
    },
    "kat": {
        "title": "KAT-Coder Qwen3.6-35B-A3B IQ4_XS (qwen35moe)",
        "engine": "q36",
        "exe": Q36_EXE,
        "gguf": r"D:/Strata/models/katcoder/KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf",
        "tokenizer": r"D:/Strata/packs/qwen36-iq4xs/tokenizer",
        "arch": "qwen35moe",
    },
}


def present(path: str) -> bool:
    return pathlib.Path(path).exists()


def model_files(m: dict) -> list[str]:
    if m["engine"] == "qwen4":
        return [m["pack"], m["trunk"], m["ple"], m["tokenizer"]]
    return [m["gguf"], m["tokenizer"]]


def model_mmproj(m: dict) -> str:
    return os.environ.get("STRATA_FORK_VISION_MMPROJ") or m.get("mmproj", "")


def ensure_deps() -> bool:
    """The venv START-HERE made has no serve packages until setup.py runs; the fork front door installs the pinned
    runtime set itself (requirements.txt) the first time."""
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


def auto_context() -> int:
    """The window this machine can actually hold (the model's metadata allows 1M).
    Rule measured on this rig: 8 GiB VRAM + 32 GiB RAM carries 204800 tokens at kv q4_0 (the 200k acceptances);
    smaller cards or less RAM get 32768 at fp16."""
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
        m = MEMORYSTATUSEX(); m.dwLength = ctypes.sizeof(m)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            ram_gib = m.ullTotalPhys / (1024 ** 3)
    except Exception:
        pass
    if vram >= 7500 and ram_gib >= 28:
        return 204800
    return 32768


def tokenizer_stop_ok(tok_dir: str) -> bool:
    """A stripped vocab writes <|im_end|> as six ordinary tokens, so no EOS is ever seen; the pack's has it whole."""
    try:
        vocab = json.loads((pathlib.Path(tok_dir) / "vocab.json").read_text(encoding="utf-8"))
    except Exception:
        return False
    return "<|im_end|>" in vocab


def check(model: str) -> tuple[bool, list[str]]:
    m = MODELS[model]
    missing = [p for p in model_files(m) if not present(p)]
    if not present(m["exe"]):
        missing.append(m["exe"])
    if present(m["tokenizer"]) and not tokenizer_stop_ok(m["tokenizer"]):
        missing.append(m["tokenizer"] + " (vocab без <|im_end|>)")
    return (not missing), missing


def choose_model() -> str:
    names = sorted(MODELS)
    print("  Модели:")
    for i, name in enumerate(names, 1):
        ok, missing = check(name)
        state = "готова" if ok else "нет: " + ", ".join(str(x) for x in missing)[:110]
        print(f"    {i}) {name:10s} {MODELS[name]['title']}  [{state}]")
    while True:
        try:
            s = input("  Выбери номер или имя [1]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return ""
        if not s:
            s = "1"
        if s.isdigit() and 1 <= int(s) <= len(names):
            return names[int(s) - 1]
        if s in MODELS:
            return s
        print("  ? — введи номер из списка или имя модели")


def show_list(profile: str = "quality") -> int:
    ok_any = False
    for name, m in MODELS.items():
        ok, missing = check(name)
        ok_any = ok_any or ok
        state = "ready" if ok else "MISSING " + ", ".join(str(x) for x in missing)
        print(f"  {name:9s} {m['title']}\n          {state}")
        print(f"          engine: {m['exe']}")
    iok, imiss = images_ready(profile)
    print(f"  images  {sakura.MODEL_NAME} ({'ready' if iok else 'off: ' + ', '.join(imiss)})")
    if not ok_any:
        print("\n  nothing local is ready: the normal setup (setup.py) would download the upstream engine and a model")
        return 3
    return 0


def images_ready(profile: str = "quality") -> tuple[bool, list[str]]:
    missing = [] if IMAGE_EXE.exists() else [str(IMAGE_EXE)]
    dit, te = sakura.PROFILES[profile][0], sakura.PROFILES[profile][5]
    for name in (dit, te, "vae"):
        p = sakura.path(sakura.MODELS_DIR, name)
        if not p.exists() or p.stat().st_size != sakura.FILES[name][1]:
            missing.append(str(p))
    return (not missing), missing


def warm_images(profile: str) -> None:
    """IMG-WARM: page the image profile's weights in, in the background, so the first request is warm."""
    if not IMAGE_EXE.is_file():
        return
    try:
        sec = sakura.section(sakura.MODELS_DIR, IMAGE_EXE, profile=profile)
        cmd = [str(IMAGE_EXE), "--warm", "--te", sec["te"], "--dit", sec["dit"], "--vae", sec["vae"]]
        env = {**os.environ, "PATH": CUDA + os.pathsep + os.environ.get("PATH", "")}
        subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
    except Exception:
        pass


def serve_cfg(model: str, ctx: int, port: int, ssd: bool = False, images: bool = False,
              images_profile: str = "quality", draft_mode: str = "auto"):
    m = MODELS[model]
    if m["engine"] == "qwen4":
        q4_pack = pathlib.Path(r"D:/Strata/dflash2/qwen4-35b-a3b-dflash2.q4_0.pack")
        draft_on = draft_mode == "dflash2"      # measured 2026-12-12: DFlash2 is not faster on 8 GiB; opt-in only
        args = ["--pack", m["pack"],
                "--native", m["trunk"],
                "--native-dense-gguf", m["trunk"],
                "--ple-gguf", m["ple"],
                "--expert-profile", QWEN4_PROFILE, "--expert-cache", "auto", "--mmap-experts", "--resident-cpu-experts", "--prefill", "4096",
                "--ple-io", "direct", "--max-context", str(ctx)]
        # above 32k the engine default (fp8 per-layer mix + kv-resident, 1ad0a16b6) is both faster and the arm the
        # accuracy policy allows; --kv q4_0 there left 0 expert-cache slots once the image models share the card
        if ctx <= 32768:
            args += ["--kv", "fp16"]
        if ctx > 32768:
            args += ["--vram-reserve-mib", "512"]
        if ssd:
            args += ["--ssd-experts"]   # colibri-style cold tier, already in generate.cpp (GPU+SSD / CPU+SSD mode)
        if draft_on:
            args += ["--draft-model", str(q4_pack)]          # DFlash2 for Qwen4: serve/drafting.apply adds --draft dflash2, --spec 6, --draft-conf
        else:
            args += ["--spec", "2"]                          # the MTP sidecar
        mmproj = model_mmproj(m)
        if (os.environ.get("STRATA_FORK_VISION", "auto").lower() not in ("off", "no", "0")
                and pathlib.Path(VISION_EXE).is_file() and pathlib.Path(mmproj).is_file()):
            args += ["--vision"]                             # pictures: the engine reads image= (SVE1) keys, strata-vision reads them from the mmproj
        tokenizer = m["tokenizer"]
    else:
        args = ["--native", m["gguf"],
                "--max-context", str(ctx), "--chunk", "128", "--batch", "1", "--prefill", "2048",
                "--mtp", "0", "--draft-vocab", "8192", "--kv-type", "q4_0",
                "--vram-reserve-mib", "512", "--att-mb", "256"]
        if ctx > 32768:
            args += ["--no-graph"]
        tokenizer = m["tokenizer"]
    cfg = {"exe": m["exe"], "cwd": str(pathlib.Path(m["exe"]).parent), "args": args,
           "tokenizer": tokenizer, "model_name": model, "arch": m["arch"],
           "lib_dirs": [str(pathlib.Path(m["exe"]).parent), CUDA],
           "log": str(pathlib.Path(tempfile.gettempdir()) / f"strata-fork-{model}-{port}.log"),
           "port": port, "lazy_load": False, "min_free_vram_mib": 0}
    if m["engine"] == "qwen4" and draft_mode == "dflash2":
        cfg["drafting"] = "dflash2"                     # drafting.apply: --draft dflash2, the pack, --spec 6, --draft-conf
    if m["engine"] == "qwen4" and "--vision" in args:
        cfg["vision"] = {"exe": VISION_EXE, "mmproj": model_mmproj(m),
                         "model": m["ple"],
                         "gpu": os.environ.get("STRATA_FORK_VISION_GPU", "1").lower() not in ("0", "off", "cpu")}
    if images:
        # the image job shares the GPU through gpu_policy (auto -> unload the text engine on an 8 GiB card);
        # "profiles" lets one request pick another model/steps (viggle4 / quality / chatr_bf16) from the UI
        img = sakura.section(sakura.MODELS_DIR, IMAGE_EXE, profile=images_profile)
        img["profiles"] = {name: sakura.section(sakura.MODELS_DIR, IMAGE_EXE, profile=name)
                           for name in sakura.PROFILES}
        cfg["images"] = img
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--model", choices=sorted(MODELS), default=None,
                    help="model to serve; without it the list is shown and you pick one")
    ap.add_argument("--context", type=int, default=0, help="0 = the window this machine holds (auto_context)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print the serve config (model, files, flags) and exit")
    ap.add_argument("--ssd", action="store_true", help="experts stream from the SSD (--ssd-experts) instead of staying in RAM")
    ap.add_argument("--draft", choices=["auto", "mtp", "dflash2"], default="auto",
                    help="qwen4 drafter: auto = MTP (--spec 2); dflash2 = the DFlash2 pack in D:/Strata/dflash2 (opt-in, slower on 8 GiB)")
    ap.add_argument("--images-profile", choices=sorted(sakura.PROFILES), default="quality",
                    help="image profile: quality (Sakura Q8+TE8, 8 steps), viggle4/viggle4_q8 (Viggle Q8+TE8, 4 steps) or chatr_bf16 (BF16+TE8); viggle4_q5 is an optional low-quant probe")
    ap.add_argument("--images", choices=["auto", "on", "off"], default="auto",
                    help="image generation through strata-image (auto: on when the program and the model files are there)")
    a = ap.parse_args()
    if a.list:
        return show_list(a.images_profile)
    if a.model is None:
        a.model = choose_model()
        if not a.model:
            print("  модель не выбрана; --model abiray|bartowski|kat пропускает меню")
            return 1
    if a.context <= 0:
        a.context = auto_context()
        print(f"  context: {a.context} (auto for this machine)")
    ok, missing = check(a.model)
    if not ok:
        print(f"  fork model {a.model}: missing {', '.join(str(x) for x in missing)}")
        print("  falling back to the normal setup")
        return 3
    iok, imiss = images_ready(a.images_profile)
    if a.check:
        print(f"  {a.model}: ready ({MODELS[a.model]['exe']})")
        print(f"  images: {'ready' if iok else 'off (' + ', '.join(str(x) for x in imiss) + ')'}")
        return 0
    images_on = iok if a.images == "auto" else a.images == "on"
    if a.images == "on" and not iok:
        print(f"  image generation: missing {', '.join(str(x) for x in imiss)}")
        return 1
    cfg = serve_cfg(a.model, a.context, a.port, ssd=a.ssd, images=images_on,
                    images_profile=a.images_profile, draft_mode=a.draft)
    if a.dry_run:
        print(json.dumps(cfg, ensure_ascii=False, indent=1))
        return 0
    if not ensure_deps():
        return 1
    cfgp = pathlib.Path(tempfile.gettempdir()) / f"strata-fork-{a.model}-{a.port}.json"
    cfgp.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    env = {**os.environ, "PATH": CUDA + os.pathsep + os.environ.get("PATH", "")}
    if images_on:
        warm_images(a.images_profile)                  # the first picture then reads no weights from the SSD
    print(f"  {MODELS[a.model]['title']}")
    print(f"  files: pack/trunk/ple/tokenizer + {'mmproj (vision)' if 'vision' in cfg else 'no mmproj'}")
    print(f"  flags: {' '.join(cfg['args'])}")
    print(f"  OpenAI base URL: http://127.0.0.1:{a.port}/v1")
    print(f"  web UI: http://127.0.0.1:{a.port}/")
    return subprocess.call([sys.executable, "-m", "serve.server", "--engine", "strata",
                            "--config", str(cfgp), "--port", str(a.port)], cwd=str(HERE), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
