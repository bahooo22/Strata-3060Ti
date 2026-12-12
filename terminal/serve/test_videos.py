"""POST /v1/videos (serve/videos.py): the request shape, the sd-cli vid_gen command and the stored file.

    python -m serve.test_videos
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

from serve import videos as videos_api
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve

ROOT = Path(__file__).resolve().parents[1]
FAKE = ROOT / "serve" / "fixtures" / "fake_video_cli.py"


def fake_video_args(cfg, job, out, prompt_file):
    """sd-cli's vid_gen command, run through Python (the stand-in is a script)."""
    return [sys.executable, str(FAKE), "-o", out]


def video_cfg(d, **kw):
    files = {}
    for k in ("diffusion_model", "vae", "audio_vae", "llm"):
        p = Path(d) / f"{k}.bin"
        p.write_bytes(b"x" * 1024)
        files[k] = str(p)
    (Path(d) / "sd-cli.bat").write_text("@echo off\r\n", encoding="utf-8")
    return {"exe": str(Path(d) / "sd-cli.bat"), "backend": "cuda", "quant": "Q4_K_M",
            "args": ["--backend", "te=cpu", "--diffusion-fa"],
            "out_dir": str(Path(d) / "out"), "keep_files": 2,
            "fps": 24, "steps": 4, "frames": 25, "cfg_scale": 1.0, **files, **kw}


class ParseTests(unittest.TestCase):
    def test_defaults(self):
        job = videos_api.parse_video_request({"prompt": "прибытие поезда"}, {})
        self.assertEqual((job["width"], job["height"]), (640, 384))
        self.assertEqual((job["frames"], job["fps"], job["steps"]), (25, 24, 4))
        self.assertEqual(job["cfg_scale"], 1.0)
        self.assertGreaterEqual(job["seed"], 0)
        self.assertLess(job["seed"], 2 ** 31)

    def test_config_defaults_win_over_library(self):
        job = videos_api.parse_video_request({"prompt": "x"}, {"frames": 49, "fps": 16, "steps": 8, "size": "512x288"})
        self.assertEqual((job["width"], job["height"], job["frames"], job["fps"], job["steps"]), (512, 288, 49, 16, 8))

    def test_size_must_be_multiple_of_32(self):
        with self.assertRaises(videos_api.VideoRequestError):
            videos_api.parse_video_request({"prompt": "x", "size": "650x384"}, {})
        with self.assertRaises(videos_api.VideoRequestError):
            videos_api.parse_video_request({"prompt": "x", "size": "big"}, {})

    def test_prompt_required(self):
        with self.assertRaises(videos_api.VideoRequestError):
            videos_api.parse_video_request({}, {})
        with self.assertRaises(videos_api.VideoRequestError):
            videos_api.parse_video_request({"prompt": "   "}, {})

    def test_limits(self):
        with self.assertRaises(videos_api.VideoRequestError):
            videos_api.parse_video_request({"prompt": "x", "frames": 500}, {})
        with self.assertRaises(videos_api.VideoRequestError):
            videos_api.parse_video_request({"prompt": "x", "steps": 0}, {})
        with self.assertRaises(videos_api.VideoRequestError):
            videos_api.parse_video_request({"prompt": "x", "cfg_scale": 0}, {})

    def test_image_to_video_fields(self):
        import base64
        png = base64.b64encode(b"PNGDATA").decode()
        job = videos_api.parse_video_request({"prompt": "x", "image_b64": png}, {})
        self.assertEqual(job["image"], b"PNGDATA")
        self.assertEqual(job["strength"], 0.75)
        self.assertIsNone(job["end_image"])
        with self.assertRaises(videos_api.VideoRequestError):
            videos_api.parse_video_request({"prompt": "x", "image_b64": "not base64!!"}, {})
        with self.assertRaises(videos_api.VideoRequestError):
            videos_api.parse_video_request({"prompt": "x", "image_b64": png, "strength": 1.5}, {})

    def test_profiles_merge_and_dgl(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = video_cfg(d, profiles={
                "ltx": {"engine": "dgl", "model_path": "m.gguf", "text_path": "t.gguf", "vae_path": "v.bin",
                        "audio_vae_path": "a.bin", "dgl_script": "x.dgl", "steps": 8}})
            gen = videos_api.VideoGen(cfg)
            job = videos_api.parse_video_request({"prompt": "x", "profile": "ltx"}, cfg)
            run_cfg = gen.cfg_for(job)
            self.assertEqual(run_cfg["engine"], "dgl")
            self.assertEqual(run_cfg["profile"], "ltx")
            self.assertEqual(run_cfg["steps"], 8)
            with self.assertRaises(videos_api.VideoRequestError):
                videos_api.parse_video_request({"prompt": "x", "profile": "bogus"}, cfg)

    def test_daemon_files_mapping(self):
        native = {"diffusion_model": "d", "vae": "v", "audio_vae": "a", "llm": "l"}
        self.assertEqual(videos_api.daemon_files(native), native)
        dgl = {"engine": "dgl", "model_path": "m", "text_path": "t", "vae_path": "v", "audio_vae_path": "a"}
        self.assertEqual(videos_api.daemon_files(dgl),
                         {"diffusion_model": "m", "llm": "t", "vae": "v", "audio_vae": "a"})

    def test_seed_minus_one_is_random(self):
        a = videos_api.parse_video_request({"prompt": "x", "seed": -1}, {})
        self.assertTrue(0 <= a["seed"] < 2 ** 31)


class ArgsTests(unittest.TestCase):
    def test_command(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = video_cfg(d)
            job = videos_api.parse_video_request({"prompt": "x", "frames": 25, "seed": 42}, cfg)
            cmd = videos_api.sd_video_args(cfg, job, "out.webm", "p.txt")
            self.assertEqual(cmd[1:3], ["--mode", "vid_gen"])
            for flag, value in (("--diffusion-model", cfg["diffusion_model"]), ("--llm", cfg["llm"]),
                                ("--vae", cfg["vae"]), ("--audio-vae", cfg["audio_vae"]),
                                ("--prompt-file", "p.txt"), ("--width", "640"), ("--height", "384"),
                                ("--video-frames", "25"), ("--fps", "24"), ("--steps", "4"),
                                ("--cfg-scale", "1"), ("--seed", "42"), ("-o", "out.webm")):
                self.assertIn(flag, cmd)
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            self.assertEqual(cmd[-3:], ["--backend", "te=cpu", "--diffusion-fa"])

    def test_init_and_end_images(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = video_cfg(d)
            job = videos_api.parse_video_request({"prompt": "x"}, cfg)
            job["image_path"] = "first.png"
            job["end_image_path"] = "last.png"
            job["strength"] = 0.6
            cmd = videos_api.sd_video_args(cfg, job, "out.webm", "p.txt")
            self.assertEqual(cmd[cmd.index("--init-img") + 1], "first.png")
            self.assertEqual(cmd[cmd.index("--strength") + 1], "0.6")
            self.assertEqual(cmd[cmd.index("--end-img") + 1], "last.png")

    def test_negative(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = video_cfg(d)
            job = videos_api.parse_video_request({"prompt": "x", "negative": "blur"}, cfg)
            cmd = videos_api.sd_video_args(cfg, job, "out.webm", "p.txt")
            self.assertEqual(cmd[cmd.index("--negative-prompt") + 1], "blur")


class GenTests(unittest.TestCase):
    def test_missing_files(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = video_cfg(d)
            (Path(d) / "vae.bin").unlink()
            gen = videos_api.VideoGen(cfg)
            self.assertEqual(gen.missing(), [cfg["vae"]])

    def test_store_file_and_prune(self):
        with tempfile.TemporaryDirectory() as d:
            gen = videos_api.VideoGen(video_cfg(d))
            import time as _time
            names = []
            for i in range(1, 5):
                names.append(gen.store(b"v" * i, ".webm"))
                _time.sleep(0.02)          # distinct mtimes: the prune keeps the newest by mtime
            left = [p.name for p in gen.dir.iterdir() if videos_api.VIDEO_FILE_NAME.match(p.name)]
            self.assertEqual(len(left), 2)
            self.assertTrue(gen.file(names[-1]))
            self.assertIsNone(gen.file("../../etc/passwd"))
            self.assertIsNone(gen.file("nope.webm"))

    def test_run_with_stand_in(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = video_cfg(d)
            fake = Path(d) / "fake.py"
            fake.write_text("import sys, pathlib\n"
                            "a = sys.argv[1:]\n"
                            "pathlib.Path(a[a.index('-o') + 1]).write_bytes(b'WEBMDATA')\n"
                            "print('steps 4/4')\n", encoding="utf-8")
            (Path(d) / "sd-cli.bat").write_text(f'@echo off\r\n"{sys.executable}" "%~dp0fake.py" %*\r\n',
                                                encoding="utf-8")
            gen = videos_api.VideoGen(cfg)
            job = videos_api.parse_video_request({"prompt": "x", "seed": 7}, cfg)
            data, ext, figures = gen.run(job)
            self.assertEqual(data, b"WEBMDATA")
            self.assertEqual(ext, ".webm")
            self.assertEqual(figures["seed"], 7)
            self.assertGreaterEqual(figures["seconds"], 0)
            self.assertEqual(gen.totals["videos"], 1)


@mock.patch.object(videos_api, "sd_video_args", fake_video_args)
class OverHttp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        engine = MockEngine(tok, "ok")
        self.svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.videos = videos_api.VideoGen(video_cfg(self.tmp.name))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def post(self, body, path="/v1/videos"):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_video_and_file(self):
        code, body = self.post({"prompt": "поезд", "seed": 11})
        self.assertEqual(code, 200, body)
        self.assertEqual(body["size"], "640x384")
        item = body["data"][0]
        self.assertEqual((item["type"], item["frames"], item["fps"], item["seed"]), ("webm", 25, 24, 11))
        url = f"{self.base}/v1/videos/files/{item['url'].rsplit('/', 1)[-1]}"
        with urllib.request.urlopen(url, timeout=30) as r:
            self.assertEqual(r.status, 200)
            self.assertEqual(r.headers.get("Content-Type"), "video/webm")
            self.assertEqual(r.read(), b"WEBMDATA")

    def test_image_to_video_http(self):
        import base64
        png = base64.b64encode(b"PNGDATA").decode()
        code, body = self.post({"prompt": "x", "image_b64": png})
        self.assertEqual(code, 200, body)
        code, body = self.post({"prompt": "x", "image_b64": "%%%"})
        self.assertEqual(code, 400, body)

    def test_settings_roundtrip(self):
        with urllib.request.urlopen(self.base + "/v1/settings", timeout=30) as r:
            j = json.loads(r.read())
        self.assertEqual(j["videos"]["runner"], "cli")
        code, body = self.post({"videos": {"runner": "server", "server_url": "http://127.0.0.1:9876"}},
                               "/v1/settings")
        self.assertEqual(code, 200, body)
        self.assertEqual(self.svc.videos.runner, "server")
        self.assertEqual(self.svc.videos.cfg["server_url"], "http://127.0.0.1:9876")
        code, body = self.post({"videos": {"runner": "bogus"}}, "/v1/settings")
        self.assertEqual(code, 400)
        code, body = self.post({"videos": {"profile": "bogus"}}, "/v1/settings")
        self.assertEqual(code, 400)

    def test_bad_request(self):
        code, body = self.post({"prompt": "x", "frames": 500})
        self.assertEqual(code, 400, body)
        self.assertIn("frames", body["error"]["message"])

    def test_health_says_video(self):
        with urllib.request.urlopen(self.base + "/health", timeout=30) as r:
            self.assertTrue(json.loads(r.read())["video_generation"])

    def test_not_found_file(self):
        try:
            urllib.request.urlopen(self.base + "/v1/videos/files/" + "0" * 32 + ".webm", timeout=30)
            self.fail("no 404")
        except urllib.error.HTTPError as e:
            self.assertEqual(e.code, 404)


class ServerRunnerTests(unittest.TestCase):
    def test_server_job_roundtrip(self):
        import base64
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        seen = {}
        polls = {"n": 0}

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, obj):
                b = json.dumps(obj).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/sdcpp/v1/vid_gen":
                    seen.update(body)
                    self._send({"id": "job_1", "status": "queued"})
                else:
                    self._send({"ok": True})

            def do_GET(self):
                polls["n"] += 1
                if polls["n"] < 2:
                    self._send({"id": "job_1", "status": "generating"})
                else:
                    self._send({"id": "job_1", "status": "completed", "result": {
                        "b64_json": base64.b64encode(b"WEBMDATA").decode(),
                        "output_format": "webm", "frame_count": 39}})

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as d:
                cfg = video_cfg(d, runner="server", server_url="http://127.0.0.1:%d" % srv.server_address[1])
                gen = videos_api.VideoGen(cfg)
                job = videos_api.parse_video_request({"prompt": "x", "seed": 5}, cfg)
                data, ext, fig = gen.run(job)
                self.assertEqual(data, b"WEBMDATA")
                self.assertEqual(ext, ".webm")
                self.assertEqual(fig["runner"], "server")
                self.assertEqual(seen["video_frames"], 25)
                self.assertEqual(seen["seed"], 5)
                self.assertEqual(seen["output_format"], "webm")
                self.assertEqual(seen["sample_params"]["sample_steps"], 4)
                self.assertEqual(seen["sample_params"]["guidance"]["txt_cfg"], 1.0)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
