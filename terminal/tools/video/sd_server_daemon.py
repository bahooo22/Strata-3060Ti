"""Run a long-lived sd-server for the video track: the model loads once, every /v1/videos request reuses it.

    python terminal/tools/video/sd_server_daemon.py --status         # is it listening and what model is loaded
    python terminal/tools/video/sd_server_daemon.py --start          # foreground: sd-server with the MiniMax-H3 set
    python terminal/tools/video/sd_server_daemon.py --start --port 8770 --log daemon.log

The serve section (fork_setup) switches to it with videos "runner": "server", "server_url": "http://127.0.0.1:8767".
The daemon needs the sd-server target of the video tree: python terminal/tools/video/sdcpp_video.py --build
(the current build is at C:/Projects/Strata-3060Ti/sd.cpp/build/bin/sd-server.exe).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import urllib.request

DEFAULT_EXE = r"C:/Projects/Strata-3060Ti/sd.cpp/build/bin/sd-server.exe"
FILES = {
    "diffusion_model": r"D:/Strata/video/minimax/minimax_h3_fl2va_pruned-Q4_K_M.gguf",
    "vae": r"D:/Strata/video/minimax/vae/minimax_h3_video_vae_fp16.safetensors",
    "audio_vae": r"D:/Strata/video/minimax/vae/minimax_h3_audio_vae_fp32.safetensors",
    "llm": r"C:/Strata/video/minimax/Sakura-MiniMax-H3-TextEncoder-Uncensored-Q4_K_M-14.05GiB.gguf",
}
FFMPEG = r"C:/ffmpeg/bin/ffmpeg.exe"
CUDA = r"F:/CUDA/cuda-13.3"


def status(url: str) -> int:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/sdcpp/v1/models/status", timeout=5) as r:
            body = json.loads(r.read())
    except Exception as e:  # noqa: BLE001 - the reason is the answer
        print(f"sd-server at {url}: not reachable ({e})")
        return 3
    print(f"sd-server at {url}: {json.dumps(body, ensure_ascii=False)[:600]}")
    return 0


def start(a) -> int:
    exe = pathlib.Path(a.exe)
    if not exe.is_file():
        print(f"no sd-server at {exe}: build it with python terminal/tools/video/sdcpp_video.py --build"
              " (add the sd-server target) ")
        return 3
    cmd = [str(exe), "--listen-ip", a.listen_ip, "--listen-port", str(a.port),
           "--diffusion-model", FILES["diffusion_model"], "--vae", FILES["vae"],
           "--audio-vae", FILES["audio_vae"], "--llm", FILES["llm"],
           "--backend", "te=cpu"]
    env = dict(os.environ)
    # cublas64_13.dll lives only in the CUDA bin: without it sd-server dies before printing anything
    env["PATH"] = os.pathsep.join([f"{CUDA}/bin", r"C:/Windows/System32", env.get("PATH", "")])
    if pathlib.Path(FFMPEG).is_file():
        env.setdefault("SD_FFMPEG_PATH", FFMPEG)
    print("+", " ".join(cmd), flush=True)
    if a.log:
        with open(a.log, "w", encoding="utf-8", errors="replace") as lf:
            return subprocess.call(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    return subprocess.call(cmd, env=env)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exe", default=DEFAULT_EXE)
    ap.add_argument("--listen-ip", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--log")
    ap.add_argument("--start", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status:
        return status(f"http://127.0.0.1:{a.port}")
    if a.start:
        return start(a)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
