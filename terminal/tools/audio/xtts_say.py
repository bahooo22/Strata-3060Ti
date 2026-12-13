"""XTTS-v2 speech for the serve's TTS bridge: text file -> wav (24 kHz), CPU by default.

Runs in its own virtual environment (coqui-tts + torch CPU), because the main serve environment keeps
Kokoro. Called by serve/tts.py as a subprocess:

    <xtts python> xtts_say.py --text-file p.txt --out out.wav [--language ru] [--speaker "Daisy Studious"]
                              [--speaker-wav reference.wav]

XTTS-v2 is licensed under the Coqui Public Model License (CPML, non-commercial); the weights download from
Hugging Face (coqui/XTTS-v2) on the first run. The Coqui licence prompt is skipped with COQUI_TOS_AGREED=1.
"""
import argparse
import os
import sys

os.environ.setdefault("COQUI_TOS_AGREED", "1")
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001 - an older interpreter without reconfigure
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--language", default="ru")
    ap.add_argument("--speaker", default=None)
    ap.add_argument("--speaker-wav", default=None)
    ap.add_argument("--list-speakers", action="store_true")
    a = ap.parse_args()
    from TTS.api import TTS
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to("cpu")
    if a.list_speakers:
        print("\n".join(tts.speakers or []))
        return 0
    text = open(a.text_file, encoding="utf-8").read()
    kwargs = {"text": text, "language": a.language, "file_path": a.out}
    if a.speaker_wav:
        kwargs["speaker_wav"] = a.speaker_wav
    elif a.speaker:
        kwargs["speaker"] = a.speaker
    tts.tts_to_file(**kwargs)
    print(f"xtts: {a.out} {os.path.getsize(a.out)} B")
    return 0


if __name__ == "__main__":
    sys.exit(main())
