"""Bootstrap the video track's stable-diffusion.cpp: clone the upstream tree with its submodules and build sd-cli.

The image pipeline pins its own sd.cpp inside terminal/tools/image/qimage.py; this tool keeps the video track's
separate, newer clone (MiniMax-H3, LTX-2.5) — the two never share a build.

    python terminal/tools/video/sdcpp_video.py --check            # the tree and the exe are where the config looks
    python terminal/tools/video/sdcpp_video.py --clone            # git clone --depth 1 --recurse-submodules
    python terminal/tools/video/sdcpp_video.py --build            # cmake + ninja, target sd-cli (Windows: VS18 vcvars)
    python terminal/tools/video/sdcpp_video.py --build --jobs 6

The directory: --dir, else STRATA_VIDEO_CPP, else C:/Projects/Strata-3060Ti/sd.cpp (the fork_setup default).
"""
from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys

DEFAULT_DIR = r"C:/Projects/Strata-3060Ti/sd.cpp"
REPO = "https://github.com/leejet/stable-diffusion.cpp.git"
VCVARS = [r"F:/Program Files/Microsoft Visual Studio/18/Professional/VC/Auxiliary/Build/vcvars64.bat",
          r"C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Auxiliary/Build/vcvars64.bat",
          r"C:/Program Files/Microsoft Visual Studio/2022/BuildTools/VC/Auxiliary/Build/vcvars64.bat"]
CUDA = r"F:/CUDA/cuda-13.3"


def tree_dir(a) -> pathlib.Path:
    return pathlib.Path(a.dir or os.environ.get("STRATA_VIDEO_CPP") or DEFAULT_DIR)


def exe_path(root: pathlib.Path) -> pathlib.Path:
    return root / "build" / "bin" / "sd-cli.exe" if os.name == "nt" else root / "build" / "bin" / "sd-cli"


def check(root: pathlib.Path) -> list[str]:
    """What is missing for a video build: the source tree with its submodules and the built exe."""
    missing = []
    if not (root / "src" / "CMakeLists.txt").is_file():
        missing.append(f"{root / 'src'} (run --clone)")
    for sub in ("ggml", "thirdparty/libwebm", "thirdparty/libwebp"):
        if not (root / "src" / sub / "CMakeLists.txt").is_file():
            missing.append(f"{root / 'src' / sub} (submodule; run --clone)")
    if not exe_path(root).is_file():
        missing.append(f"{exe_path(root)} (run --build)")
    return missing


def run(cmd, env=None, cwd=None) -> int:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.call([str(c) for c in cmd], env=env, cwd=cwd)


def clone(root: pathlib.Path) -> int:
    if (root / "src" / "CMakeLists.txt").is_file():
        print(f"{root / 'src'} already exists; not cloning over it")
        return 0
    root.mkdir(parents=True, exist_ok=True)
    return run(["git", "clone", "--depth", "1", "--recurse-submodules", "--shallow-submodules",
                REPO, str(root / "src")])


def cmake_env() -> tuple[dict, str]:
    """PATH with pip's cmake/ninja and CUDA first; on Windows the MSVC environment of vcvars64."""
    env = dict(os.environ)
    scripts = pathlib.Path(sys.executable).parent / "Scripts"
    parts = [str(scripts), f"{CUDA}/bin"]
    env["PATH"] = os.pathsep.join([p for p in parts if pathlib.Path(p).is_dir()] + [env.get("PATH", "")])
    cmake = shutil.which("cmake", path=env["PATH"])
    if not cmake:
        cmake = "cmake"
    if os.name == "nt" and shutil.which("cl", path=env["PATH"]) is None:
        for bat in VCVARS:
            if pathlib.Path(bat).is_file():
                out = subprocess.run(f'cmd /d /s /c ""{bat}" >nul && set"', capture_output=True, text=True,
                                     errors="replace")
                for line in out.stdout.splitlines():
                    k, sep, v = line.partition("=")
                    if sep and k:
                        env[k.upper()] = v
                break
    return env, cmake


def build(root: pathlib.Path, jobs: str) -> int:
    env, cmake = cmake_env()
    src, bdir = root / "src", root / "build"
    defs = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DSD_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=86",
            "-DSD_BUILD_EXAMPLES=ON", "-DSD_BUILD_SHARED_LIBS=OFF", "-DGGML_NATIVE=ON",
            "-DSD_WEBM=ON", "-DSD_WEBP=ON"]
    if os.name == "nt" and pathlib.Path(CUDA).is_dir():
        defs += [f"-DCUDAToolkit_ROOT={CUDA}", f"-DCMAKE_CUDA_COMPILER={CUDA}/bin/nvcc.exe"]
    rc = run([cmake, *defs, "-S", str(src), "-B", str(bdir)], env=env)
    if rc:
        return rc
    return run([cmake, "--build", str(bdir), "--target", "sd-cli", "-j", jobs], env=env)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", help=f"the video tree (default {DEFAULT_DIR}, env STRATA_VIDEO_CPP)")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--clone", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--jobs", default="6")
    a = ap.parse_args()
    root = tree_dir(a)
    if not a.check and not a.clone and not a.build:
        a.check = True
    rc = 0
    if a.clone:
        rc = clone(root)
    if rc == 0 and a.build:
        rc = build(root, a.jobs)
    if rc == 0 and a.check:
        missing = check(root)
        print(f"video sd.cpp: {root}")
        print("ready" if not missing else "missing:\n  " + "\n  ".join(missing))
        rc = 0 if not missing else 3
    return rc


if __name__ == "__main__":
    sys.exit(main())
