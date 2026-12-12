"""serve/videos.py - video generation (MiniMax-H3, LTX) through stable-diffusion.cpp's sd-cli.

POST /v1/videos runs one `sd-cli --mode vid_gen` process in the GPU's turn (serve/images.py's gpu_turn): the model
card's components (diffusion model, text encoder, video VAE, audio VAE) and the request's prompt, size, frames, fps,
steps and seed.  The 4-step MiniMax-H3 profile keeps the text encoder on the CPU (`--backend te=cpu` in the config's
args), because the 14 GiB encoder does not fit a consumer card next to the diffusion model.

The video is returned through the same URL scheme as images: GET /v1/videos/files/<32 random hex digits>.<ext>,
where the name is the access.  Kept files: the newest `keep_files` of the out directory."""
from __future__ import annotations

import base64
import contextlib
import re
import secrets
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from serve.images import ImageRequestError as VideoRequestError
from serve.images import image_env, write_prompt

VIDEO_EXTS = (".webm", ".mp4", ".avi")
VIDEO_FILE_NAME = re.compile(r"^[0-9a-f]{32}\.(webm|mp4|avi)$")
VIDEO_MIME = {".webm": "video/webm", ".mp4": "video/mp4", ".avi": "video/x-msvideo"}
MODEL_NAME = "MiniMax-H3"


def daemon_files(cfg: dict) -> dict:
    """The sd-server component files of a profile (native keys; DGL profiles map onto the same slots)."""
    if cfg.get("engine") == "dgl":
        return {"diffusion_model": cfg["model_path"], "llm": cfg["text_path"],
                "vae": cfg["vae_path"], "audio_vae": cfg["audio_vae_path"]}
    return {k: cfg[k] for k in ("diffusion_model", "vae", "audio_vae", "llm")}


class VideoDaemon:
    """The long-lived sd-server behind runner "server": started/stopped from the UI, one process per serve.

    One profile at a time: a start with other component files restarts the daemon (the 32 GiB rig cannot keep
    the MiniMax and LTX sets loaded together)."""

    def __init__(self, exe: str, files: dict, port: int = 8767, cuda: str = r"F:/CUDA/cuda-13.3",
                 ffmpeg: str = r"C:/ffmpeg/bin/ffmpeg.exe", log=None):
        self.exe, self.files, self.port, self.cuda, self.ffmpeg, self.log = exe, files, port, cuda, ffmpeg, log
        self.proc = None
        self.active = None                              # the profile the daemon was started with (shown in settings)

    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def status(self) -> dict:
        import json as _json
        import urllib.request as _url
        up = False
        detail = ""
        try:
            with _url.urlopen(self.url() + "/sdcpp/v1/models/status", timeout=3) as r:
                detail = _json.loads(r.read()).get("state") or ""
                up = True
        except Exception as e:  # noqa: BLE001 - "why not" is the status
            detail = str(e)
        return {"running": self.proc is not None and self.proc.poll() is None, "reachable": up,
                "url": self.url(), "detail": detail, "profile": self.active}

    def start(self, profile: str | None = None, files: dict | None = None) -> dict:
        import os
        import subprocess
        files = files or self.files
        st = self.status()
        if st["reachable"] and profile == self.active:
            return {**st, "started": False}
        if st["reachable"] or (self.proc is not None and self.proc.poll() is None):
            self.stop()                                # another profile (or a foreign process): one at a time
        self.files, self.active = files, profile
        env = dict(os.environ)
        env["PATH"] = os.pathsep.join([f"{self.cuda}/bin", r"C:/Windows/System32", env.get("PATH", "")])
        if __import__("pathlib").Path(self.ffmpeg).is_file():
            env.setdefault("SD_FFMPEG_PATH", self.ffmpeg)
        cmd = [self.exe, "--listen-ip", "127.0.0.1", "--listen-port", str(self.port),
               "--diffusion-model", self.files["diffusion_model"], "--vae", self.files["vae"],
               "--audio-vae", self.files["audio_vae"], "--llm", self.files["llm"], "--backend", "te=cpu"]
        out = subprocess.DEVNULL if self.log is None else open(self.log, "a", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(cmd, env=env, stdout=out, stderr=subprocess.STDOUT,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return {**self.status(), "started": True, "pid": self.proc.pid}

    def stop(self) -> dict:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            with contextlib.suppress(Exception):
                self.proc.wait(timeout=15)
            if self.proc.poll() is None:
                self.proc.kill()
        self.proc = None
        self.active = None
        return self.status()


class VideoJobFailed(RuntimeError):
    """sd-cli ended without the video (500); the message carries the end of its log."""


def _int_field(req: dict, key: str, lo: int, hi: int, default):
    v = req.get(key, default)
    if isinstance(v, bool) or (isinstance(v, float) and v != int(v)):
        raise VideoRequestError(f'"{key}" must be a whole number')
    try:
        v = int(v)
    except (TypeError, ValueError):
        raise VideoRequestError(f'"{key}" must be a whole number') from None
    if not lo <= v <= hi:
        raise VideoRequestError(f'"{key}" must be from {lo} to {hi}, not {v}')
    return v


def parse_size(value, max_side: int) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d+)\s*[xX*]\s*(\d+)\s*", str(value or ""))
    if not m:
        raise VideoRequestError(f'size must be "<width>x<height>", not {value!r}')
    w, h = int(m.group(1)), int(m.group(2))
    if not (1 <= w <= max_side and 1 <= h <= max_side):
        raise VideoRequestError(f"size must be from 1 to {max_side} pixels on a side, not {w}x{h}")
    if w % 32 or h % 32:
        raise VideoRequestError(f"width and height must be multiples of 32, not {w}x{h}")
    return w, h


def parse_video_request(req: dict, cfg: dict) -> dict:
    """One video job from the request body.  ValueError (VideoRequestError): a 400."""
    prompt = req.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise VideoRequestError('"prompt" is required')
    if len(prompt) > 8000:
        raise VideoRequestError('"prompt" is too long (8000 characters at most)')
    max_side = int(cfg.get("max_side") or 1280)
    width, height = parse_size(req.get("size") or cfg.get("size") or "640x384", max_side)
    frames = _int_field(req, "frames", 2, int(cfg.get("max_frames") or 121), cfg.get("frames") or 25)
    fps = _int_field(req, "fps", 1, 60, cfg.get("fps") or 24)
    steps = _int_field(req, "steps", 1, 100, cfg.get("steps") or 4)
    seed = _int_field(req, "seed", -1, 2**31 - 1, -1)
    if seed < 0:
        seed = secrets.randbelow(2**31)
    try:
        cfg_scale = float(req.get("cfg_scale", cfg.get("cfg_scale") or 1.0))
    except (TypeError, ValueError):
        raise VideoRequestError('"cfg_scale" must be a number') from None
    if not 0.0 < cfg_scale <= 30.0:
        raise VideoRequestError(f'"cfg_scale" must be above 0 and at most 30, not {cfg_scale:g}')
    negative = req.get("negative") or req.get("negative_prompt") or ""
    if not isinstance(negative, str):
        raise VideoRequestError('"negative" must be text')
    def _image(key):
        v = req.get(key)
        if v in (None, ""):
            return None
        try:
            data = base64.b64decode(str(v), validate=True)
        except (ValueError, TypeError):
            raise VideoRequestError(f'"{key}" must be base64-encoded image bytes') from None
        if not data or len(data) > 32 * 1024 * 1024:
            raise VideoRequestError(f'"{key}" must carry 1 byte to 32 MiB of an image')
        return data
    image, end_image = _image("image_b64"), _image("end_image_b64")
    profile = req.get("profile")
    if profile is not None:
        profiles = cfg.get("profiles") or {}
        if profiles and profile not in profiles:
            raise VideoRequestError(f'"profile" must be one of {", ".join(sorted(profiles))}, not {profile!r}')
        if not isinstance(profile, str):
            raise VideoRequestError('"profile" must be a string')
    try:
        strength = float(req.get("strength", 0.75 if image else 0.0))
    except (TypeError, ValueError):
        raise VideoRequestError('"strength" must be a number') from None
    if not 0.0 <= strength <= 1.0:
        raise VideoRequestError(f'"strength" must be from 0 to 1, not {strength:g}')
    return {"prompt": prompt, "negative": negative, "width": width, "height": height, "frames": frames,
            "fps": fps, "steps": steps, "seed": seed, "cfg_scale": cfg_scale, "profile": profile,
            "image": image, "end_image": end_image, "strength": strength}


def sd_video_args(cfg: dict, job: dict, out_path: str, prompt_file: str) -> list[str]:
    """The sd-cli command for one video job: `--mode vid_gen` with the card's components, the prompt from
    `prompt_file` (write_prompt), the size, frames, fps, steps, CFG scale and seed, and the config's other args
    (`--backend te=cpu --diffusion-fa` for the MiniMax-H3 4-step profile)."""
    cmd = [str(cfg["exe"]), "--mode", "vid_gen",
           "--diffusion-model", str(cfg["diffusion_model"]), "--llm", str(cfg["llm"]),
           "--vae", str(cfg["vae"]), "--audio-vae", str(cfg["audio_vae"]),
           "--prompt-file", prompt_file,
           "--width", str(job["width"]), "--height", str(job["height"]),
           "--video-frames", str(job["frames"]), "--fps", str(job["fps"]),
           "--steps", str(job["steps"]), "--cfg-scale", f"{job['cfg_scale']:g}", "--seed", str(job["seed"]),
           "-o", out_path]
    if job.get("image_path"):
        cmd += ["--init-img", job["image_path"], "--strength", f"{job.get('strength', 0.75):g}"]
    if job.get("end_image_path"):
        cmd += ["--end-img", job["end_image_path"]]
    if job["negative"]:
        cmd += ["--negative-prompt", job["negative"]]
    cmd += [str(a) for a in (cfg.get("args") or [])]
    return cmd


class VideoGen:
    """One sd-cli vid_gen process per request, one request at a time (the service's turn, gpu_turn)."""

    def __init__(self, cfg: dict, log=None):
        self.cfg = dict(cfg)
        policy = self.cfg.get("gpu_policy") or "auto"
        if policy not in ("auto", "keep", "shrink", "unload"):
            raise ValueError(f'videos "gpu_policy" must be auto, keep, shrink or unload, not {policy!r}')
        self.policy = policy
        self.reload = self.cfg.get("reload") or "lazy"
        self.runner = self.cfg.get("runner") or "cli"
        if self.runner not in ("cli", "server"):
            raise ValueError(f'videos "runner" must be cli or server, not {self.runner!r}')
        if self.runner == "server" and not (self.cfg.get("server_url") or "").startswith("http"):
            raise ValueError('videos "runner": "server" needs "server_url" (http://127.0.0.1:<port>)')
        self.profiles = self.cfg.get("profiles") or {}
        for k in ("exe", "diffusion_model", "llm", "vae", "audio_vae"):
            if not isinstance(self.cfg.get(k), str) or not self.cfg[k]:
                raise ValueError(f'the config\'s "videos" section needs "{k}" (run setup with --video again)')
        self.model = self.cfg.get("model_name") or MODEL_NAME
        self.log = log
        out = self.cfg.get("out_dir")
        self.dir = Path(out) if out else Path(tempfile.mkdtemp(prefix="strata-videos-"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep_files = int(self.cfg.get("keep_files") or 16)
        self.lock = threading.Lock()
        self.totals = {"videos": 0, "jobs": 0, "seconds": 0.0, "failed": 0}
        self.last = None
        self.progress = None

    def missing(self) -> list[str]:
        return [self.cfg[k] for k in ("exe", "diffusion_model", "llm", "vae", "audio_vae")
                if not Path(self.cfg[k]).exists()]

    def _say(self, text: str) -> None:
        print(f"[strata] {text}", flush=True)
        if self.log is not None:
            try:
                self.log.write(f"[videos] {text}\n")
                self.log.flush()
            except (OSError, ValueError):
                pass

    def _prune(self) -> None:
        files = sorted((p for p in self.dir.iterdir() if VIDEO_FILE_NAME.match(p.name)),
                       key=lambda p: p.stat().st_mtime)
        for p in files[:max(0, len(files) - self.keep_files)]:
            with contextlib.suppress(OSError):
                p.unlink()

    def file(self, name: str) -> Path | None:
        """A stored video (the response's url) by its name, or None."""
        if not VIDEO_FILE_NAME.match(name or ""):
            return None
        p = self.dir / name
        return p if p.is_file() else None

    def store(self, data: bytes, ext: str) -> str:
        """Keep one video file for the response's url -> its name (32 random hex digits: the access)."""
        name = secrets.token_hex(16) + ext
        (self.dir / name).write_bytes(data)
        self._prune()
        return name

    def cfg_for(self, job: dict) -> dict:
        """The config of the request's profile (MiniMax native / LTX via DGL / LTX hires), merged over the base."""
        name = job.get("profile") or self.cfg.get("profile")
        prof = self.profiles.get(name or "")
        if not prof or name == self.cfg.get("profile"):
            return self.cfg
        merged = dict(self.cfg)
        merged.update(prof)
        merged["profile"] = name
        return merged

    def _missing(self, cfg: dict) -> list[str]:
        keys = ("exe", "diffusion_model", "llm", "vae", "audio_vae")
        if cfg.get("engine") == "dgl":
            keys = ("exe", "model_path", "text_path", "vae_path", "audio_vae_path")
        return [cfg[k] for k in keys if cfg.get(k) and not Path(cfg[k]).exists()]

    def missing(self) -> list[str]:
        return self._missing(self.cfg)

    def run(self, job: dict, cancel: threading.Event | None = None) -> tuple[bytes, str, dict]:
        """Run sd-cli (or a long-lived sd-server) for `job` (parse_video_request's dict) -> (the video's bytes,
        its extension, figures).  The caller holds the GPU turn.  VideoJobFailed when the job fails, times out
        or is cancelled."""
        run_cfg = self.cfg_for(job)
        if run_cfg.get("engine") == "dgl":              # LTX-2.5 and its hires pass: a DGL script with our weights
            return self._run_dgl(run_cfg, job, cancel)
        if self.runner == "server":
            return self._run_server(run_cfg, job, cancel)
        gone = self._missing(run_cfg)
        if gone:
            self.totals["failed"] += 1
            raise VideoJobFailed("the video model files are missing: " + ", ".join(gone))
        work = Path(tempfile.mkdtemp(prefix="job-", dir=self.dir))
        prompt_file = str(write_prompt(work, job["prompt"]))
        if job.get("image"):
            (work / "first.png").write_bytes(job["image"])
            job["image_path"] = str(work / "first.png")
        if job.get("end_image"):
            (work / "last.png").write_bytes(job["end_image"])
            job["end_image_path"] = str(work / "last.png")
        out = work / "out.webm"
        cmd = sd_video_args(self.cfg, job, str(out), prompt_file)
        timeout = float(self.cfg.get("timeout_s") or 7200)
        logf = work / "sd-cli.log"
        t0 = time.monotonic()
        self.progress = (0, job["steps"])
        with self.lock:
            with open(logf, "w", encoding="utf-8", errors="replace") as lf:
                try:
                    from serve import lifeline
                    proc = lifeline.popen(cmd, "video", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL, env=image_env(self.cfg),
                                          cwd=str(work), text=True, errors="replace", bufsize=1)
                except OSError as e:
                    raise VideoJobFailed(f"sd-cli did not start ({cmd[0]}): {e}") from e
                why = None
                reader = threading.Thread(target=lambda: [lf.write(line) for line in proc.stdout], daemon=True)
                reader.start()
                while proc.poll() is None:
                    if cancel is not None and cancel.is_set():
                        why = "cancelled (the client left)"
                    elif time.monotonic() - t0 > timeout:
                        why = f"it ran past timeout_s ({timeout:g} s)"
                    if why:
                        proc.kill()
                        break
                    time.sleep(0.2)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=30)
                reader.join(timeout=10)
                with contextlib.suppress(Exception):
                    proc.stdout.close()
        secs = time.monotonic() - t0
        self.progress = None
        log = logf.read_text(encoding="utf-8", errors="replace")
        made = out if out.is_file() else next(iter(sorted(work.glob("out.*"))), None)
        try:
            if why or proc.returncode != 0 or made is None:
                self.totals["failed"] += 1
                tail = "\n".join(log.strip().splitlines()[-12:])
                what = why or (f"sd-cli exited with code {proc.returncode}" if proc.returncode
                               else "sd-cli wrote no video")
                self._say(f"video job failed: {what}\n{tail}")
                raise VideoJobFailed(f"{what}; the end of its log:\n{tail}")
            data = made.read_bytes()
            ext = made.suffix.lower() if made.suffix.lower() in VIDEO_EXTS else ".webm"
        finally:
            for p in work.iterdir():
                with contextlib.suppress(OSError):
                    p.unlink()
            with contextlib.suppress(OSError):
                work.rmdir()
        figures = {"seconds": round(secs, 2), "frames": job["frames"], "fps": job["fps"],
                   "size": f"{job['width']}x{job['height']}", "steps": job["steps"], "seed": job["seed"],
                   "backend": self.cfg.get("backend"), "profile": self.cfg.get("profile")}
        self.totals["jobs"] += 1
        self.totals["videos"] += 1
        self.totals["seconds"] += secs
        self.last = figures
        return data, ext, figures

    def _run_dgl(self, cfg: dict, job: dict, cancel: threading.Event | None = None) -> tuple[bytes, str, dict]:
        """LTX-2.5 (plain or hires) through a DGL script: the profile names the script, weights and hires upscaler."""
        gone = self._missing(cfg)
        if gone:
            self.totals["failed"] += 1
            raise VideoJobFailed("the video model files are missing: " + ", ".join(gone))
        work = Path(tempfile.mkdtemp(prefix="job-", dir=self.dir))
        if job.get("image"):
            (work / "first.png").write_bytes(job["image"])
            job["image_path"] = str(work / "first.png")
        script = str(cfg.get("dgl_script_i2v") or cfg["dgl_script"]) if job.get("image_path") else str(cfg["dgl_script"])
        if job.get("image_path") and not cfg.get("dgl_script_i2v"):
            raise VideoJobFailed("this video profile does not accept a first frame (no image-to-video script)")
        out_pattern = str(work / "out_%05d.avi")
        cmd = [str(cfg["exe"]), "-M", "dgl", "--script", script,
               "--dgl-arg", f"model_path={cfg['model_path']}", "--dgl-arg", f"text_path={cfg['text_path']}",
               "--dgl-arg", f"vae_path={cfg['vae_path']}", "--dgl-arg", f"audio_vae_path={cfg['audio_vae_path']}",
               "--dgl-arg", f"output_path={out_pattern}",
               "--dgl-arg", f"prompt={job['prompt']}", "--dgl-arg", f"negative_prompt={job['negative']}",
               "--dgl-arg", f"width={job['width']}", "--dgl-arg", f"height={job['height']}",
               "--dgl-arg", f"frames={job['frames']}", "--dgl-arg", f"fps={job['fps']}",
               "--dgl-arg", f"steps={job['steps']}", "--dgl-arg", f"cfg_scale={job['cfg_scale']:g}",
               "--dgl-arg", f"seed={job['seed']}"]
        if cfg.get("hires_model_path"):
            cmd += ["--dgl-arg", f"hires_model_path={cfg['hires_model_path']}",
                    "--dgl-arg", f"hires_steps={cfg.get('hires_steps') or 4}",
                    "--dgl-arg", f"hires_scheduler_steps={cfg.get('hires_scheduler_steps') or 4}"]
        if job.get("image_path"):
            cmd += ["--dgl-arg", f"first_frame_path={job['image_path']}",
                    "--dgl-arg", f"strength={job.get('strength', 0.75):g}"]
        timeout = float(cfg.get("timeout_s") or 7200)
        logf = work / "sd-cli.log"
        t0 = time.monotonic()
        with self.lock:
            with open(logf, "w", encoding="utf-8", errors="replace") as lf:
                try:
                    from serve import lifeline
                    proc = lifeline.popen(cmd, "video", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL, env=image_env(cfg),
                                          cwd=str(work), text=True, errors="replace", bufsize=1)
                except OSError as e:
                    raise VideoJobFailed(f"sd-cli did not start ({cmd[0]}): {e}") from e
                why = None
                reader = threading.Thread(target=lambda: [lf.write(line) for line in proc.stdout], daemon=True)
                reader.start()
                while proc.poll() is None:
                    if cancel is not None and cancel.is_set():
                        why = "cancelled (the client left)"
                    elif time.monotonic() - t0 > timeout:
                        why = f"it ran past timeout_s ({timeout:g} s)"
                    if why:
                        proc.kill()
                        break
                    time.sleep(0.2)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=30)
                reader.join(timeout=10)
                with contextlib.suppress(Exception):
                    proc.stdout.close()
        secs = time.monotonic() - t0
        log = logf.read_text(encoding="utf-8", errors="replace")
        produced = sorted(p for p in work.glob("out_*") if p.suffix.lower() in (".avi", ".webm", ".mp4"))
        try:
            if why or proc.returncode != 0 or not produced:
                self.totals["failed"] += 1
                tail = "\n".join(log.strip().splitlines()[-12:])
                what = why or (f"sd-cli exited with code {proc.returncode}" if proc.returncode
                               else "sd-cli wrote no video")
                self._say(f"video job failed: {what}\n{tail}")
                raise VideoJobFailed(f"{what}; the end of its log:\n{tail}")
            made = produced[0]
            data = made.read_bytes()
            ext = made.suffix.lower()
        finally:
            for p in work.iterdir():
                with contextlib.suppress(OSError):
                    p.unlink()
            with contextlib.suppress(OSError):
                work.rmdir()
        figures = {"seconds": round(secs, 2), "frames": job["frames"], "fps": job["fps"],
                   "size": f"{job['width']}x{job['height']}", "steps": job["steps"], "seed": job["seed"],
                   "engine": "dgl", "profile": cfg.get("profile"), "hires": bool(cfg.get("hires_model_path"))}
        self.totals["jobs"] += 1
        self.totals["videos"] += 1
        self.totals["seconds"] += secs
        self.last = figures
        return data, ext, figures

    def _run_server(self, cfg: dict, job: dict, cancel: threading.Event | None = None) -> tuple[bytes, str, dict]:
        """POST /sdcpp/v1/vid_gen on a long-lived sd-server (the model loads once), poll the job, decode the
        result.  The server keeps the weights warm between requests — the point of the daemon."""
        import json as _json
        import urllib.request as _url
        base = (cfg.get("server_url") or f"http://127.0.0.1:{cfg.get('daemon_port') or 8767}").rstrip("/")
        body = {"prompt": job["prompt"], "width": job["width"], "height": job["height"],
                "video_frames": job["frames"], "fps": job["fps"], "seed": job["seed"],
                "output_format": "webm",
                "sample_params": {"sample_method": "euler", "sample_steps": job["steps"],
                                  "guidance": {"txt_cfg": job["cfg_scale"]}}}
        if job["negative"]:
            body["negative_prompt"] = job["negative"]
        if job.get("image"):
            body["init_image"] = base64.b64encode(job["image"]).decode()
            body["strength"] = job.get("strength", 0.75)
        if job.get("end_image"):
            body["end_image"] = base64.b64encode(job["end_image"]).decode()

        def call(path, data=None, timeout=60):
            req = _url.Request(base + path, data=(_json.dumps(data).encode() if data is not None else None),
                               headers={"Content-Type": "application/json"})
            with _url.urlopen(req, timeout=timeout) as r:
                return _json.loads(r.read())

        t0 = time.monotonic()
        timeout = float(self.cfg.get("timeout_s") or 7200)
        try:
            created = call("/sdcpp/v1/vid_gen", body)
        except Exception as e:  # noqa: BLE001 - the server's refusal is the user's message
            self.totals["failed"] += 1
            raise VideoJobFailed(f"sd-server did not accept the job ({base}): {e}") from e
        jid = created.get("id") or created.get("job_id")
        if not jid:
            self.totals["failed"] += 1
            raise VideoJobFailed(f"sd-server returned no job id: {created}")
        state = created
        while True:
            if cancel is not None and cancel.is_set():
                with contextlib.suppress(Exception):
                    call(f"/sdcpp/v1/jobs/{jid}/cancel", {}, timeout=15)
                raise VideoJobFailed("cancelled (the client left)")
            if time.monotonic() - t0 > timeout:
                with contextlib.suppress(Exception):
                    call(f"/sdcpp/v1/jobs/{jid}/cancel", {}, timeout=15)
                raise VideoJobFailed(f"it ran past timeout_s ({timeout:g} s)")
            if state.get("status") in ("completed", "failed", "cancelled"):
                break
            time.sleep(1.5)
            try:
                state = call(f"/sdcpp/v1/jobs/{jid}")
            except Exception as e:  # noqa: BLE001
                self.totals["failed"] += 1
                raise VideoJobFailed(f"sd-server job {jid}: polling failed ({e})") from e
        if state.get("status") != "completed":
            self.totals["failed"] += 1
            err = state.get("error") or {}
            raise VideoJobFailed(f"sd-server job {jid} {state.get('status')}: {err.get('message') or err}")
        res = state.get("result") or {}
        data = base64.b64decode(res.get("b64_json") or "")
        if not data:
            self.totals["failed"] += 1
            raise VideoJobFailed(f"sd-server job {jid} completed without a file")
        fmt = str(res.get("output_format") or "webm").lower()
        ext = "." + (fmt if fmt in ("webm", "mp4", "avi", "webp") else "webm")
        secs = time.monotonic() - t0
        figures = {"seconds": round(secs, 2), "frames": job["frames"], "fps": job["fps"],
                   "size": f"{job['width']}x{job['height']}", "steps": job["steps"], "seed": job["seed"],
                   "backend": "cuda", "runner": "server", "profile": cfg.get("profile"),
                   "frame_count": res.get("frame_count")}
        self.totals["jobs"] += 1
        self.totals["videos"] += 1
        self.totals["seconds"] += secs
        self.last = figures
        return data, ext, figures
