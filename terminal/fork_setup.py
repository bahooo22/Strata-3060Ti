#!/usr/bin/env python
"""Fork START-HERE: serve the local Abiray (Qwen4 q4_lite) / KAT (qwen35moe) builds on the fork engines.

The upstream setup.py installs the upstream engines from the signed feed; this fork keeps its own engines and
packs on disk. This script is the fork's front door: it checks the local engine binaries and model files, writes
the serve.server config and starts the model.

    START-HERE.bat                -> this script (falls through to setup.py only when nothing local is installed)
    START-HERE.bat --list         -> what is installed and where
    START-HERE.bat --check        -> verify files, no server
    START-HERE.bat --model kat    -> start KAT instead of the default
    START-HERE.bat --port 8090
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
CUDA = r"F:/CUDA/cuda-13.3/bin"
IMAGE_EXE = HERE.parent / "engine-image" / "strata-image.exe"
# VIDEO-MINIMAX: the separate sd-cli build for video (sd.cpp master in the project tree; the image pin is untouched)
VIDEO_EXE = pathlib.Path(os.environ.get("STRATA_VIDEO_EXE", r"C:/Projects/Strata-3060Ti/sd.cpp/build/bin/sd-cli.exe"))
VIDEO_DIR = pathlib.Path(os.environ.get("STRATA_VIDEO_DIR", r"D:/Strata/video/minimax"))
VIDEO_TE_DIR = pathlib.Path(os.environ.get("STRATA_VIDEO_TE_DIR", r"C:/Strata/video/minimax"))
VIDEO_FILES = {
    "diffusion_model": VIDEO_DIR / "minimax_h3_fl2va_pruned-Q4_K_M.gguf",
    "vae": VIDEO_DIR / "vae" / "minimax_h3_video_vae_fp16.safetensors",
    "audio_vae": VIDEO_DIR / "vae" / "minimax_h3_audio_vae_fp32.safetensors",
    "llm": VIDEO_TE_DIR / "Sakura-MiniMax-H3-TextEncoder-Uncensored-Q4_K_M-14.05GiB.gguf",
}
# V2: LTX-2.5 through DGL scripts (model Q8 on C:, the Q4/Q8 text encoders and the upscaler on D:)
VIDEO_LTX_DIR = pathlib.Path(os.environ.get("STRATA_VIDEO_LTX_DIR", r"C:/Strata/video/ltx"))
VIDEO_LTX_TE_DIR = pathlib.Path(os.environ.get("STRATA_VIDEO_LTX_TE_DIR", r"D:/Strata/video/ltx"))
VIDEO_LTX_FILES = {
    "model_path": VIDEO_LTX_DIR / "ltx25_uncensored_v1.1-Q8_0.gguf",
    "text_path_q4": VIDEO_LTX_TE_DIR / "gemma4_12b_ltx25_uncensored-Q4_K_M.gguf",
    "text_path_q8": VIDEO_LTX_TE_DIR / "gemma4_12b_ltx25_uncensored-Q8_0.gguf",
    "vae_path": VIDEO_LTX_DIR / "vae" / "ltx25_video_vae_conv_bf16.safetensors",
    "audio_vae_path": VIDEO_LTX_DIR / "vae" / "ltx25_uncensored_audio_vae.safetensors",
    "hires_model_path": VIDEO_LTX_TE_DIR / "upscaler" / "ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
}
VIDEO_DGL_DIR = pathlib.Path(os.environ.get("STRATA_VIDEO_DGL_DIR",
                                            r"C:/Projects/Strata-3060Ti/sd.cpp/src/dgl-templates/ltx2"))


def video_profiles() -> dict:
    """The video models the UI offers: MiniMax-H3 (native, video+audio, 4 steps) and LTX-2.5 via DGL
    (Q8 model; Q4 or Q8 text encoder; a hires pass with the x2 latent upscaler)."""
    ltx = {k: str(v) for k, v in VIDEO_LTX_FILES.items()}
    mm = {k: str(v) for k, v in VIDEO_FILES.items()}
    dgl = lambda name: str(VIDEO_DGL_DIR / name)          # noqa: E731
    return {
        "video_minimax": {"engine": "native", "model_name": "MiniMax-H3 Q4_K_M",
                          **mm, "args": ["--backend", "te=cpu", "--diffusion-fa"],
                          "fps": 24, "steps": 4, "frames": 25},
        "ltx_q8_te4": {"engine": "native", "model_name": "LTX-2.5 Q8 + TE Q4", "gpu_policy": "unload",
                       "diffusion_model": ltx["model_path"], "llm": ltx["text_path_q4"],
                       "vae": ltx["vae_path"], "audio_vae": ltx["audio_vae_path"],
                       "args": ["--backend", "te=cpu"],
                       "fps": 24, "steps": 8, "cfg_scale": 3.0, "frames": 25},
        "ltx_q8_te8": {"engine": "native", "model_name": "LTX-2.5 Q8 + TE Q8 (quality)", "gpu_policy": "unload",
                       "diffusion_model": ltx["model_path"], "llm": ltx["text_path_q8"],
                       "vae": ltx["vae_path"], "audio_vae": ltx["audio_vae_path"],
                       "args": ["--backend", "te=cpu"],
                       "fps": 24, "steps": 8, "cfg_scale": 3.0, "frames": 25},
        "ltx_hires": {"engine": "dgl", "model_name": "LTX-2.5 Q8 + x2 hires", "gpu_policy": "unload",
                      "model_path": ltx["model_path"], "text_path": ltx["text_path_q4"],
                      "vae_path": ltx["vae_path"], "audio_vae_path": ltx["audio_vae_path"],
                      "hires_model_path": ltx["hires_model_path"], "hires_steps": 4, "hires_scheduler_steps": 4,
                      "dgl_script": dgl("ltx-2-5-spatial-upscale.dgl"),
                      "fps": 24, "steps": 8, "frames": 25},
    }
sys.path.insert(0, str(HERE / "tools" / "image"))
import sakura  # noqa: E402  (the fork's image profile: Sakura Qwen-Image-2.1-Turbo Uncensored)
STRATA_EXE = os.environ.get("STRATA_FORK_STRATA_EXE", r"G:/tmp/build-sync7db/strata.exe")
Q36_EXE = os.environ.get("STRATA_FORK_Q36_EXE", r"G:/tmp/build-sync7db/strata-q36.exe")
QWEN4_TOKENIZER = r"D:/Strata/packs/qwen4-abiray-iq4/tokenizer"
Q36_TOKENIZER = r"D:/Strata/packs/qwen36-iq4xs/tokenizer"

MODELS = {
    "abiray": {
        "title": "Abiray Qwen4-35B-A3B IQ4_XS (q4_lite)",
        "engine": "qwen4",
        "exe": STRATA_EXE,
        "files": [r"D:/Strata/packs/qwen4-abiray-iq4",
                  r"D:/Strata/qwen4/trunk-abiray-iq4.gguf",
                  r"D:/Strata/models/Abiray/Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf",
                  QWEN4_TOKENIZER],
        "tokenizer": QWEN4_TOKENIZER,
        "arch": "qwen4exp_q4_lite",
    },
    "kat": {
        "title": "KAT-Coder Qwen3.6-35B-A3B IQ4_XS (qwen35moe)",
        "engine": "q36",
        "exe": Q36_EXE,
        "files": [r"G:/Strata/models/katcoder/KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf",
                  Q36_TOKENIZER],
        "tokenizer": Q36_TOKENIZER,
        "arch": "qwen35moe",
    },
}


def present(path: str) -> bool:
    return pathlib.Path(path).exists()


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
    missing = [p for p in m["files"] if not present(p)]
    if not present(m["exe"]):
        missing.append(m["exe"])
    if present(m["tokenizer"]) and not tokenizer_stop_ok(m["tokenizer"]):
        missing.append(m["tokenizer"] + " (vocab без <|im_end|>)")
    return (not missing), missing


def show_list(images_profile: str = "quality") -> int:
    ok_any = False
    for name, m in MODELS.items():
        ok, missing = check(name)
        ok_any = ok_any or ok
        state = "ready" if ok else "MISSING " + ", ".join(missing)
        print(f"  {name:7s} {m['title']}\n          {state}")
        print(f"          engine: {m['exe']}")
    iok, imiss = images_ready(images_profile)
    print(f"  images  {sakura.MODEL_NAME} ({'ready' if iok else 'off: ' + ', '.join(imiss)})")
    vok, vmiss = videos_ready()
    print(f"  video   MiniMax-H3 ({'ready' if vok else 'off: ' + ', '.join(vmiss)})")
    tok_, tmiss = tts_ready()
    print(f"  tts     Kokoro-82M ({'ready' if tok_ else 'off: ' + ', '.join(tmiss)})")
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


def videos_ready() -> tuple[bool, list[str]]:
    """VIDEO-MINIMAX: the separate sd-cli for video and the MiniMax-H3 files (model + 2 VAEs on D:, TE on G:)."""
    missing = [] if VIDEO_EXE.exists() else [str(VIDEO_EXE)]
    missing += [str(p) for p in VIDEO_FILES.values() if not p.exists()]
    return (not missing), missing


def videos_section() -> dict:
    """serve/videos.py's config: the base is the MiniMax-H3 card command (640x384, 25 frames at 24 fps, 4 steps,
    CFG 1, the text encoder on the CPU, --diffusion-fa); "profiles" holds every video model the UI may pick."""
    return {"exe": str(VIDEO_EXE), "model_name": "MiniMax-H3", "profile": "video_minimax",
            "profiles": video_profiles(),
            "backend": "cuda", "quant": "Q4_K_M",
            "server_exe": str(VIDEO_EXE.parent / "sd-server.exe"), "daemon_port": 8767,
            **{k: str(v) for k, v in VIDEO_FILES.items()},
            "args": ["--backend", "te=cpu", "--diffusion-fa"],
            "env": {"SD_FFMPEG_PATH": r"C:/ffmpeg/bin/ffmpeg.exe"},   # webm with audio needs FFmpeg (media_io.cpp)
            "fps": 24, "steps": 4, "frames": 25, "cfg_scale": 1.0, "timeout_s": 7200}


def ensure_tts() -> bool:
    """V3 speech: install requirements-tts.txt into the venv on the first --tts run (torch CPU, kokoro and friends)."""
    try:
        import kokoro  # noqa: F401
        import soundfile  # noqa: F401
        import torch  # noqa: F401
        return True
    except Exception:
        pass
    req = HERE / "requirements-tts.txt"
    if not req.exists():
        print(f"  {req} not found")
        return False
    print("  installing the speech packages (torch CPU + kokoro, about 200 MB, once) ...")
    return subprocess.call([sys.executable, "-m", "pip", "install", "-q", "-r", str(req)]) == 0


def tts_ready() -> tuple[bool, list[str]]:
    """V3 TTS: Kokoro-82M on the CPU needs the kokoro/soundfile/torch packages (no model files: the hub caches weights)."""
    try:
        import kokoro  # noqa: F401
        import soundfile  # noqa: F401
        import torch  # noqa: F401
    except Exception as e:  # noqa: BLE001 - the reason is what the user needs
        return False, [str(e)]
    return True, []


def tts_section() -> dict:
    """serve/tts.py's config: Kokoro-82M (CPU), OpenAI-shaped POST /v1/audio/speech, mp3 through the local
    FFmpeg; "xtts" names the separate coqui-tts environment that speaks Russian (voice ru_xtts)."""
    return {"engine": "kokoro", "model_name": "Kokoro-82M",
            "env": {"SD_FFMPEG_PATH": r"C:/ffmpeg/bin/ffmpeg.exe"},
            "xtts": {"python": r"C:/Strata/tts-xtts/Scripts/python.exe",
                     "script": str(HERE / "tools" / "audio" / "xtts_say.py"),
                     "language": "ru", "speaker": "Daisy Studious", "timeout_s": 900}}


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
              images_profile: str = "quality", draft_mode: str = "auto", video: bool = False,
              tts: bool = False):
    m = MODELS[model]
    if m["engine"] == "qwen4":
        q4_pack = pathlib.Path(r"D:/Strata/dflash2/qwen4-35b-a3b-dflash2.q4_0.pack")
        draft_on = draft_mode == "dflash2"      # measured 2026-12-12: DFlash2 is not faster on 8 GiB; opt-in only
        args = ["--pack", r"D:/Strata/packs/qwen4-abiray-iq4",
                "--native", r"D:/Strata/qwen4/trunk-abiray-iq4.gguf",
                "--native-dense-gguf", r"D:/Strata/qwen4/trunk-abiray-iq4.gguf",
                "--ple-gguf", r"D:/Strata/models/Abiray/Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf",
                "--expert-profile", r"C:/Projects/Strata-3060Ti/tmp/qwen4-profile.bin", "--expert-cache", "auto", "--prefill", "4096",
                "--ple-io", "direct", "--max-context", str(ctx),
                "--kv", "fp16" if ctx <= 32768 else "q4_0"]
        if ctx > 32768:
            args += ["--vram-reserve-mib", "512"]
        if ssd:
            args += ["--ssd-experts"]   # colibri-style cold tier, already in generate.cpp (GPU+SSD / CPU+SSD mode)
        if draft_on:
            args += ["--draft-model", str(q4_pack)]          # DFlash2 for Qwen4: serve/drafting.apply adds --draft dflash2, --spec 6, --draft-conf
        else:
            args += ["--spec", "2"]                          # the MTP sidecar
        tokenizer = QWEN4_TOKENIZER
    else:
        args = ["--native", r"G:/Strata/models/katcoder/KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf",
                "--max-context", str(ctx), "--chunk", "128", "--batch", "1", "--prefill", "2048",
                "--mtp", "0", "--draft-vocab", "8192", "--kv-type", "q4_0",
                "--vram-reserve-mib", "512", "--att-mb", "256"]
        if ctx > 32768:
            args += ["--no-graph"]
        tokenizer = Q36_TOKENIZER
    cfg = {"exe": m["exe"], "cwd": str(pathlib.Path(m["exe"]).parent), "args": args,
           "tokenizer": tokenizer, "model_name": model, "arch": m["arch"],
           "lib_dirs": [str(pathlib.Path(m["exe"]).parent), CUDA],
           "log": str(pathlib.Path(tempfile.gettempdir()) / f"strata-fork-{model}-{port}.log"),
           "port": port, "lazy_load": False, "min_free_vram_mib": 0}
    if m["engine"] == "qwen4" and draft_on:
        cfg["drafting"] = "dflash2"                     # drafting.apply: --draft dflash2, the pack, --spec 6, --draft-conf
    if images:
        # the image job shares the GPU through gpu_policy (auto -> unload the text engine on an 8 GiB card);
        # "profiles" lets one request pick another model/steps (viggle4 / quality / chatr_bf16) from the UI
        img = sakura.section(sakura.MODELS_DIR, IMAGE_EXE, profile=images_profile)
        img["profiles"] = {name: sakura.section(sakura.MODELS_DIR, IMAGE_EXE, profile=name)
                           for name in sakura.PROFILES}
        cfg["images"] = img
    if video:                                   # VIDEO-MINIMAX: POST /v1/videos through the separate sd-cli build
        cfg["videos"] = videos_section()
    if tts:                                     # V3: Kokoro-82M on the CPU, POST /v1/audio/speech
        cfg["tts"] = tts_section()
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--model", choices=sorted(MODELS), default="abiray")
    ap.add_argument("--context", type=int, default=0, help="0 = the window this machine holds (auto_context)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--ssd", action="store_true", help="experts stream from the SSD (--ssd-experts) instead of staying in RAM")
    ap.add_argument("--draft", choices=["auto", "mtp", "dflash2"], default="auto",
                    help="qwen4 drafter: auto = DFlash2 when its Qwen4 pack is in D:/Strata/dflash2, else MTP")
    ap.add_argument("--images-profile", choices=sorted(sakura.PROFILES), default="quality",
                    help="image profile: quality (Sakura Q8+TE8, 8 steps), viggle4/viggle4_q8 (Viggle Q8+TE8, 4 steps) or chatr_bf16 (BF16+TE8); viggle4_q5 is an optional low-quant probe")
    ap.add_argument("--images", choices=["auto", "on", "off"], default="auto",
                    help="image generation through strata-image (auto: on when the program and the model files are there)")
    ap.add_argument("--video", choices=["auto", "on", "off"], default="auto",
                    help="video generation through the separate sd-cli build (auto: on when the program and the "
                         "MiniMax-H3 files are there)")
    ap.add_argument("--tts", choices=["auto", "on", "off"], default="auto",
                    help="text to speech through Kokoro-82M on the CPU (auto: on when the kokoro packages are installed)")
    a = ap.parse_args()
    if a.context <= 0:
        a.context = auto_context()
        print(f"  context: {a.context} (auto for this machine)")
    if a.list:
        return show_list(a.images_profile)
    ok, missing = check(a.model)
    if not ok:
        print(f"  fork model {a.model}: missing {', '.join(missing)}")
        print("  falling back to the normal setup")
        return 3
    iok, imiss = images_ready(a.images_profile)
    vok, vmiss = videos_ready()
    tok_, tmiss = tts_ready()
    if a.check:
        print(f"  {a.model}: ready ({MODELS[a.model]['exe']})")
        print(f"  images: {'ready' if iok else 'off (' + ', '.join(imiss) + ')'}")
        print(f"  video: {'ready' if vok else 'off (' + ', '.join(vmiss) + ')'}")
        print(f"  tts: {'ready' if tok_ else 'off (' + ', '.join(tmiss) + ')'}")
        return 0
    images_on = iok if a.images == "auto" else a.images == "on"
    if a.images == "on" and not iok:
        print(f"  image generation: missing {', '.join(imiss)}")
        return 1
    video_on = vok if a.video == "auto" else a.video == "on"
    if a.video == "on" and not vok:
        print(f"  video generation: missing {', '.join(vmiss)}")
        return 1
    tts_on = tok_ or a.tts == "on"
    if a.tts == "auto" and not tok_ and ensure_deps():
        tts_on = ensure_tts()
        tok_, tmiss = tts_ready()
    if a.tts == "on" and not tok_:
        tts_on = ensure_tts()
        tok_, tmiss = tts_ready()
    if (a.tts == "on" and not tok_) or (a.tts == "off"):
        if not tok_:
            print(f"  speech: missing {', '.join(tmiss)}")
        if a.tts == "on":
            return 1
        tts_on = False
    if not ensure_deps():
        return 1
    cfg = serve_cfg(a.model, a.context, a.port, ssd=a.ssd, images=images_on,
                    images_profile=a.images_profile, draft_mode=a.draft, video=video_on, tts=tts_on)
    cfgp = pathlib.Path(tempfile.gettempdir()) / f"strata-fork-{a.model}-{a.port}.json"
    cfgp.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    env = {**os.environ, "PATH": CUDA + os.pathsep + os.environ.get("PATH", "")}
    if pathlib.Path("C:/ffmpeg/bin/ffmpeg.exe").is_file():
        env.setdefault("SD_FFMPEG_PATH", "C:/ffmpeg/bin/ffmpeg.exe")
    if images_on:
        warm_images(a.images_profile)                  # the first picture then reads no weights from the SSD
    if a.model == "abiray":
        q4_pack = pathlib.Path(r"D:/Strata/dflash2/qwen4-35b-a3b-dflash2.q4_0.pack")
        draft_on = a.draft == "dflash2"
        pack_note = " (DFlash2 pack present; --draft dflash2 to try)" if q4_pack.is_file() and a.draft == "auto" else ""
        print(f"  qwen4 drafter: {'DFlash2 (--draft dflash2)' if draft_on else 'MTP (--spec 2)'}{pack_note}")
    print(f"  starting {MODELS[a.model]['title']}")
    print(f"  OpenAI base URL: http://127.0.0.1:{a.port}/v1")
    return subprocess.call([sys.executable, "-m", "serve.server", "--engine", "strata",
                            "--config", str(cfgp), "--port", str(a.port)], cwd=str(HERE), env=env)


if __name__ == "__main__":
    raise SystemExit(main())
