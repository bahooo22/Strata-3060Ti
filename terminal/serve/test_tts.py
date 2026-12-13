"""POST /v1/audio/speech and /v1/videos/mux (serve/tts.py): the request shape, the audio response and the mux.

    python -m serve.test_tts
"""
import json
import subprocess
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve import tts as tts_api
from serve import videos as videos_api
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]
FFMPEG = tts_api.ffmpeg_path()


class ParseTests(unittest.TestCase):
    def test_defaults(self):
        job = tts_api.parse_speech_request({"input": "hello"})
        self.assertEqual((job["voice"], job["speed"], job["format"]), ("af_heart", 1.0, "wav"))

    def test_bad(self):
        for req in ({}, {"input": ""}, {"input": 5}, {"input": "x", "voice": "xx_xx"},
                    {"input": "x", "speed": 3}, {"input": "x", "response_format": "flac"},
                    {"input": "x" * 5000}):
            with self.subTest(req=req), self.assertRaises(tts_api.SpeechRequestError):
                tts_api.parse_speech_request(req)

    def test_mp3_flag(self):
        job = tts_api.parse_speech_request({"input": "hi", "response_format": "MP3"})
        self.assertEqual(job["format"], "mp3")

    def test_xtts_voice(self):
        job = tts_api.parse_speech_request({"input": "привет", "voice": "ru_xtts"})
        self.assertEqual(job["voice"], "ru_xtts")
        with self.assertRaises(RuntimeError):
            tts_api.TTS({}).synth(job)                  # no XTTS environment configured: a clear failure


class FormatTests(unittest.TestCase):
    def test_wav_passthrough(self):
        self.assertEqual(tts_api.TTS().to_format(b"RIFFdata", "wav"), b"RIFFdata")

    @unittest.skipUnless(FFMPEG, "FFmpeg is not installed")
    def test_mp3_through_ffmpeg(self):
        wav = Path(tempfile.mkdtemp()) / "a.wav"
        subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.3",
                        str(wav)], check=True)
        mp3 = tts_api.TTS().to_format(wav.read_bytes(), "mp3")
        self.assertGreater(len(mp3), 1000)
        self.assertEqual(mp3[:3], b"ID3")


@mock.patch.object(tts_api.TTS, "synth", return_value=b"RIFFxxxxWAVEdata")
class OverHttp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        engine = MockEngine(tok, "ok")
        self.svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.tts = tts_api.TTS()
        d = Path(self.tmp.name)
        self.svc.videos = videos_api.VideoGen({"exe": str(d / "x.bat"), "diffusion_model": "d", "llm": "l",
                                               "vae": "v", "audio_vae": "a", "out_dir": str(d / "out")})
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def post_raw(self, body, path):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.read(), r.headers.get("Content-Type")
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read(), None

    def test_speech_wav(self, _synth):
        code, body, ctype = self.post_raw({"input": "hello world"}, "/v1/audio/speech")
        self.assertEqual(code, 200)
        self.assertEqual(ctype, "audio/wav")
        self.assertEqual(body, b"RIFFxxxxWAVEdata")

    def test_speech_400(self, _synth):
        code, body, _ = self.post_raw({"input": ""}, "/v1/audio/speech")
        self.assertEqual(code, 400)
        self.assertIn("input", json.loads(body)["error"]["message"])

    def test_health_tts(self, _synth):
        with urllib.request.urlopen(self.base + "/health", timeout=30) as r:
            self.assertTrue(json.loads(r.read())["tts"])

    @unittest.skipUnless(FFMPEG, "FFmpeg is not installed")
    def test_mux(self, _synth):
        d = Path(self.tmp.name) / "out"
        d.mkdir(exist_ok=True)
        mp4 = d / ("a" * 32 + ".mp4")
        subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=64x48:d=0.5",
                        "-pix_fmt", "yuv420p", str(mp4)], check=True)
        wav = Path(self.tmp.name) / "s.wav"
        subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5",
                        str(wav)], check=True)
        import base64
        code, body, _ = self.post_raw({"video": mp4.name, "audio_b64": base64.b64encode(wav.read_bytes()).decode()},
                                      "/v1/videos/mux")
        self.assertEqual(code, 200, body)
        j = json.loads(body)
        self.assertEqual(j["data"][0]["type"], "mp4")
        name = j["data"][0]["url"].rsplit("/", 1)[-1]
        with urllib.request.urlopen(self.base + "/v1/videos/files/" + name, timeout=30) as r:
            self.assertEqual(r.headers.get("Content-Type"), "video/mp4")
            self.assertGreater(len(r.read()), 1000)

    def test_mux_needs_a_known_video(self, _synth):
        code, body, _ = self.post_raw({"video": "nope.mp4", "audio_b64": "AAAA"}, "/v1/videos/mux")
        self.assertEqual(code, 400, body)


if __name__ == "__main__":
    unittest.main()
