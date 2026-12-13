"""serve/tts.py - text to speech (Kokoro-82M, CPU) with an OpenAI-shaped POST /v1/audio/speech.

The model is loaded on the first request (a few hundred MiB, torch on the CPU): the server stays light for people
who never ask for speech.  Voices are Kokoro's per-language packs; the language comes from the voice's prefix
(a = American English, b = British English, e = Spanish, f = French, h = Hindi, i = Italian, j = Japanese,
p = Brazilian Portuguese, z = Chinese).  Russian is not among Kokoro's languages.

Response: audio/wav (24 kHz, mono, 16-bit).  response_format "mp3" goes through FFmpeg (SD_FFMPEG_PATH, then PATH)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import threading

VOICES = ("af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "am_adam", "am_michael",
          "bf_emma", "bf_isabella", "bm_george", "bm_lewis",
          "ef_dora", "em_alex", "ff_siwis", "hf_alpha", "hf_beta", "hm_omega", "hm_psi",
          "if_sara", "im_nicola", "jf_alpha", "jf_gongitsune", "jm_kumo",
          "pf_dora", "pm_alex", "zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi", "zm_yunjian", "zm_yunxi")
VOICE_LANG = {"a": "a", "b": "b", "e": "e", "f": "f", "h": "h", "i": "i", "j": "j", "p": "p", "z": "z"}
XTTS_VOICE = "ru_xtts"          # Russian through XTTS-v2 in its own environment (Kokoro v1.0 has no Russian)
MAX_CHARS = 4000


class SpeechRequestError(ValueError):
    """The request is not a speech request (400)."""


def parse_speech_request(req: dict) -> dict:
    text = req.get("input")
    if not isinstance(text, str) or not text.strip():
        raise SpeechRequestError('"input" is required')
    if len(text) > MAX_CHARS:
        raise SpeechRequestError(f'"input" is too long ({MAX_CHARS} characters at most)')
    voice = req.get("voice") or "af_heart"
    if voice not in VOICES and voice != XTTS_VOICE:
        raise SpeechRequestError(f'"voice" must be one of {", ".join(VOICES)} or {XTTS_VOICE}, not {voice!r}')
    try:
        speed = float(req.get("speed", 1.0))
    except (TypeError, ValueError):
        raise SpeechRequestError('"speed" must be a number') from None
    if not 0.5 <= speed <= 2.0:
        raise SpeechRequestError(f'"speed" must be from 0.5 to 2.0, not {speed:g}')
    fmt = (req.get("response_format") or "wav").lower()
    if fmt not in ("wav", "mp3"):
        raise SpeechRequestError('"response_format" must be wav or mp3')
    return {"input": text, "voice": voice, "speed": speed, "format": fmt}


def ffmpeg_path() -> str | None:
    """SD_FFMPEG_PATH first (the video profile already names it), then PATH."""
    p = os.environ.get("SD_FFMPEG_PATH")
    if p and os.path.isfile(p):
        return p
    return shutil.which("ffmpeg")


class TTS:
    """Kokoro-82M on the CPU, loaded on the first request; one synthesis at a time (the model is not thread-safe)."""

    def __init__(self, cfg: dict | None = None, log=None):
        self.cfg = dict(cfg or {})
        self.xtts = dict(self.cfg.get("xtts") or {})     # python/env + script of the XTTS runner
        self.log = log
        self.lock = threading.Lock()
        self._pipe = None
        self.totals = {"requests": 0, "characters": 0, "seconds": 0.0, "failed": 0}

    def _say(self, text: str) -> None:
        print(f"[strata] {text}", flush=True)

    def available(self) -> tuple[bool, str]:
        try:
            import kokoro  # noqa: F401
            import soundfile  # noqa: F401
            import torch  # noqa: F401
        except Exception as e:  # noqa: BLE001 - the reason is what the user needs
            return False, f"the speech packages are not installed ({e})"
        return True, ""

    def _load(self):
        if self._pipe is not None:
            return self._pipe
        import torch
        from kokoro import KPipeline
        torch.set_num_threads(max(1, min(8, (os.cpu_count() or 4))))
        self._pipe = KPipeline(lang_code="a")           # one pipeline; the voice's prefix picks the language pack
        self._say("speech: Kokoro-82M loaded on the CPU")
        return self._pipe

    def synth(self, job: dict) -> bytes:
        """-> WAV bytes (24 kHz mono 16-bit).  RuntimeError when the model or the wav writer fails."""
        if job.get("voice") == XTTS_VOICE:
            return self._synth_xtts(job)
        import soundfile
        import torch
        with self.lock:
            try:
                pipe = self._load()
                chunks = []
                for _, _, audio in pipe(job["input"], voice=job["voice"], speed=job["speed"], split_pattern=r"\n+"):
                    chunks.append(audio)
                if not chunks:
                    raise RuntimeError("the model produced no audio")
                pcm = torch.cat([torch.as_tensor(c).reshape(-1) for c in chunks]).numpy()
                buf = io.BytesIO()
                soundfile.write(buf, pcm, 24000, format="WAV", subtype="PCM_16")
                data = buf.getvalue()
            except Exception as e:
                self.totals["failed"] += 1
                self._say(f"speech failed: {e}")
                raise RuntimeError(f"speech synthesis failed: {e}") from e
        self.totals["requests"] += 1
        self.totals["characters"] += len(job["input"])
        self.totals["seconds"] += len(pcm) / 24000.0
        return data

    def _synth_xtts(self, job: dict) -> bytes:
        """Russian through XTTS-v2: a subprocess of the separate environment (the model loads each call)."""
        import subprocess
        import tempfile
        py = self.xtts.get("python")
        script = self.xtts.get("script")
        if not py or not script or not os.path.isfile(py) or not os.path.isfile(script):
            raise RuntimeError("XTTS is not installed (the separate coqui-tts environment is missing); "
                               "see docs/FORK-GUIDE for the XTTS setup")
        work = tempfile.mkdtemp(prefix="xtts-")
        try:
            tf = os.path.join(work, "text.txt")
            with open(tf, "w", encoding="utf-8", newline="") as f:
                f.write(job["input"])
            out = os.path.join(work, "out.wav")
            cmd = [py, script, "--text-file", tf, "--out", out,
                   "--language", str(self.xtts.get("language") or "ru")]
            if self.xtts.get("speaker"):
                cmd += ["--speaker", str(self.xtts["speaker"])]
            if self.xtts.get("speaker_wav"):
                cmd += ["--speaker-wav", str(self.xtts["speaker_wav"])]
            env = dict(os.environ)
            env.setdefault("COQUI_TOS_AGREED", "1")
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            r = subprocess.run(cmd, capture_output=True, timeout=float(self.xtts.get("timeout_s") or 900), env=env)
            if r.returncode or not os.path.isfile(out):
                tail = (r.stderr or r.stdout or b"").decode("utf-8", "replace")[-400:]
                self.totals["failed"] += 1
                self._say(f"speech (xtts) failed: {tail}")
                raise RuntimeError("XTTS synthesis failed: " + tail)
            data = open(out, "rb").read()
        finally:
            for name in ("text.txt", "out.wav"):
                with contextlib.suppress(OSError):
                    os.unlink(os.path.join(work, name))
            with contextlib.suppress(OSError):
                os.rmdir(work)
        self.totals["requests"] += 1
        self.totals["characters"] += len(job["input"])
        self.totals["seconds"] += len(data) / 48000.0          # 24 kHz 16-bit mono
        return data

    def to_format(self, wav: bytes, fmt: str) -> bytes:
        if fmt == "wav":
            return wav
        exe = (self.cfg.get("env") or {}).get("SD_FFMPEG_PATH") or ffmpeg_path()
        if not exe:
            raise RuntimeError("mp3 needs FFmpeg: set SD_FFMPEG_PATH or put ffmpeg on PATH")
        r = subprocess.run([exe, "-y", "-v", "error", "-f", "wav", "-i", "pipe:0", "-f", "mp3", "-b:a", "128k",
                            "pipe:1"], input=wav, capture_output=True)
        if r.returncode:
            raise RuntimeError("FFmpeg could not make the mp3: " + r.stderr.decode("utf-8", "replace")[-300:])
        return r.stdout
