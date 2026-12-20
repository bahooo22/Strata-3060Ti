"""Tests for the fork config door (terminal/fork_config.py, owner item 1.2): the engines enumerated from
terminal/engine, the default config created on the first start, every field confirmed one by one, and a
confirmed config reused without questions.  Every outside effect is mocked or pointed at a temp folder:
no engine is run, nothing is downloaded.

    python -m unittest tools.test_fork_config
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fork_config  # noqa: E402


def build_files(t: Path) -> dict:
    """A fake terminal/engine and the model files the kinds need, all inside the temp folder."""
    eng = t / "engine"
    eng.mkdir()
    for name in ("strata.exe", "strata-q36.exe", "strata-nemochonk.exe", "strata-vision.exe", "bogus.exe"):
        (eng / name).write_bytes(b"")
    (eng / "BUILD.json").write_text(json.dumps({"version": "0.1.83", "cuda_dirs": []}), encoding="utf-8")
    pack = t / "pack"
    pack.mkdir()
    (t / "trunk.gguf").write_bytes(b"")
    (t / "ple.gguf").write_bytes(b"")
    (t / "model.gguf").write_bytes(b"")
    tok = t / "tokenizer"
    tok.mkdir()
    (tok / "vocab.json").write_text(json.dumps({"<|im_end|>": 0}), encoding="utf-8")
    tmp = t / "tmp"
    tmp.mkdir()
    return {"eng": eng, "pack": pack, "trunk": t / "trunk.gguf", "ple": t / "ple.gguf",
            "model": t / "model.gguf", "tok": tok, "tmp": tmp}


class Door(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.t = Path(self._tmp.name)
        self.f = build_files(self.t)
        self.cfg_path = self.t / "strata-fork-config.json"
        self.env = {"STRATA_FORK_ENGINE_DIR": str(self.f["eng"]),
                    "STRATA_FORK_CONFIG": str(self.cfg_path),
                    "STRATA_FORK_INTERACTIVE": "1"}

    def run_main(self, argv, answers=None):
        """main(argv) with input mocked (answers: None = EOF everywhere, a list in order, or
        {words of a prompt: its answer}, Enter for the rest) -> (rc, printed text, the prompts asked)."""
        asked = []

        def fake_input(prompt=""):
            asked.append(prompt)
            if answers is None:
                raise EOFError
            if isinstance(answers, list):
                return answers.pop(0) if answers else ""
            if isinstance(answers, dict):
                return next((v for k, v in answers.items() if k in prompt), "")
            return answers

        out = io.StringIO()
        with contextlib.redirect_stdout(out), \
                unittest.mock.patch.dict(os.environ, self.env, clear=False), \
                unittest.mock.patch.object(fork_config, "auto_context", lambda: 32768), \
                unittest.mock.patch("builtins.input", fake_input):
            rc = fork_config.main(argv)
        return rc, out.getvalue(), asked

    def serve_mocks(self):
        """The serve path without a server: deps already there, the server call faked, temp files in the test folder."""
        return (unittest.mock.patch.object(fork_config, "ensure_deps", lambda: True),
                unittest.mock.patch.object(fork_config.subprocess, "call", lambda *a, **k: 0),
                unittest.mock.patch.object(fork_config.tempfile, "gettempdir", lambda: str(self.f["tmp"])))

    def write_cfg(self, **over):
        cfg = {"schema": fork_config.SCHEMA, "confirmed": True, "confirmed_at": "2026-01-01T00:00:00",
               "engine": "strata", "exe": str(self.f["eng"] / "strata.exe"), "kind": "qwen4",
               "arch": "qwen4exp_q4_lite",
               "model_paths": {"pack": str(self.f["pack"]), "trunk": str(self.f["trunk"]),
                               "ple": str(self.f["ple"]), "tokenizer": str(self.f["tok"])},
               "params": {"context": 32768, "port": 8080, "kv": "auto", "ssd": False, "draft": "auto",
                          "vision": "auto", "images": "auto", "images_profile": "quality"}}
        for k, v in over.items():
            if k in ("model_paths", "params"):
                cfg[k].update(v)
            else:
                cfg[k] = v
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        return cfg

    def path_answers(self):
        return {"pack (каталог": str(self.f["pack"]), "trunk": str(self.f["trunk"]),
                "PLE": str(self.f["ple"]), "tokenizer": str(self.f["tok"])}

    def test_enumeration_finds_the_compiled_engines_only(self):
        with unittest.mock.patch.dict(os.environ, self.env, clear=False):
            self.assertEqual([e["id"] for e in fork_config.enumerate_engines()],
                             ["strata", "strata-q36", "strata-nemochonk"])   # ENGINE_ORDER; vision is not an engine
            self.assertEqual(fork_config.unknown_exes(), ["bogus"])
        self.assertEqual(fork_config.REQUIRED_FIELDS["qwen4"], ["pack", "trunk", "ple", "tokenizer"])
        self.assertEqual(fork_config.REQUIRED_FIELDS["nemochonk"], ["model"])

    def test_first_start_creates_the_default_config(self):
        self.assertFalse(self.cfg_path.exists())
        rc, out, asked = self.run_main(["--dry-run"], answers=None)
        self.assertEqual(rc, 3, out)                       # the default's paths are empty: nothing local is ready
        self.assertEqual(asked, [])                        # a dry-run never asks
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["engine"], "strata")          # the first engine in ENGINE_ORDER
        self.assertFalse(cfg["confirmed"])                 # confirmed once its fields are confirmed
        self.assertEqual(cfg["model_paths"], {"pack": "", "trunk": "", "ple": "", "tokenizer": ""})
        self.assertIn("создан конфиг по умолчанию", out)
        self.assertIn("missing", out)

    def test_first_start_confirms_every_field_interactively(self):
        with contextlib.ExitStack() as st:
            for m in self.serve_mocks():
                st.enter_context(m)
            rc, out, asked = self.run_main([], answers=self.path_answers())
        self.assertEqual(rc, 0, out)
        self.assertIn("подтверди поля", out)
        self.assertEqual(len(asked), 17)                   # change? + engine, exe, arch + 4 paths + 3 optional + 6 params
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertTrue(cfg["confirmed"])
        self.assertTrue(cfg["confirmed_at"])
        self.assertEqual(cfg["model_paths"]["pack"], str(self.f["pack"]))
        self.assertEqual(cfg["model_paths"]["tokenizer"], str(self.f["tok"]))
        self.assertEqual(cfg["model_paths"]["mmproj"], "")
        self.assertEqual(cfg["params"]["context"], 0)      # Enter kept the default: 0 = auto for this machine

    def test_an_existing_default_config_is_confirmed_on_the_next_start(self):
        self.run_main(["--dry-run", "--yes"], answers=None)          # the first start left it unconfirmed
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertFalse(cfg["confirmed"])
        with contextlib.ExitStack() as st:
            for m in self.serve_mocks():
                st.enter_context(m)
            rc, out, asked = self.run_main([], answers=self.path_answers())
        self.assertEqual(rc, 0, out)
        self.assertIn("подтверди поля", out)
        self.assertNotIn("Изменить", asked[0])                        # not a created config: no "change it?" question
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertTrue(cfg["confirmed"])
        self.assertEqual(cfg["model_paths"]["trunk"], str(self.f["trunk"]))

    def test_a_confirmed_config_starts_without_questions(self):
        self.write_cfg()
        rc, out, asked = self.run_main(["--dry-run", "--yes"], answers=None)
        self.assertEqual(rc, 0, out)
        self.assertEqual(asked, [])
        run = json.loads(out)                                      # a dry-run prints only the JSON
        self.assertEqual(run["exe"], str(self.f["eng"] / "strata.exe"))
        a = run["args"]
        self.assertEqual(a[a.index("--max-context") + 1], "32768")
        self.assertEqual(a[a.index("--kv") + 1], "fp16")           # auto: fp16 up to 32k
        self.assertEqual(a[a.index("--spec") + 1], "2")            # the MTP sidecar, as fork_setup measured

    def test_a_confirmed_config_asks_only_whether_to_change_it(self):
        self.write_cfg()
        with contextlib.ExitStack() as st:
            for m in self.serve_mocks():
                st.enter_context(m)
            rc, out, asked = self.run_main([], answers={"Менять": ""})    # Enter = no
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(asked), 1)
        self.assertIn("Менять конфиг?", asked[0])
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["confirmed_at"], "2026-01-01T00:00:00")      # untouched

    def test_changing_a_confirmed_config_re_confirms_the_fields(self):
        self.write_cfg()
        with contextlib.ExitStack() as st:
            for m in self.serve_mocks():
                st.enter_context(m)
            rc, out, asked = self.run_main([], answers={"Менять": "y"})
        self.assertEqual(rc, 0, out)
        self.assertEqual(len(asked), 17)                              # "change?" + the 16 field questions
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertNotEqual(cfg["confirmed_at"], "2026-01-01T00:00:00")
        self.assertEqual(cfg["model_paths"]["trunk"], str(self.f["trunk"]))   # Enter kept the path

    def test_check_reports_what_is_missing(self):
        self.write_cfg(model_paths={"trunk": ""})
        rc, out, asked = self.run_main(["--check", "--yes"], answers=None)
        self.assertEqual(rc, 3, out)
        self.assertEqual(asked, [])
        self.assertIn("trunk: (пусто)", out)
        self.assertIn("falling back to the normal setup", out)

    def test_nemochonk_engine_and_the_context_override(self):
        self.write_cfg(engine="strata-nemochonk", kind="nemochonk", arch="nemochonk",
                       exe=str(self.f["eng"] / "strata-nemochonk.exe"),
                       model_paths={"model": str(self.f["model"])})
        rc, out, asked = self.run_main(["--dry-run", "--yes", "--context", "8192"], answers=None)
        self.assertEqual(rc, 0, out)
        run = json.loads(out)
        self.assertEqual(run["args"], ["--model", str(self.f["model"]), "--serve", "--ctx", "8192"])
        self.assertEqual(run["arch"], "nemochonk")

    def test_q36_and_kv_templates(self):
        self.write_cfg(engine="strata-q36", kind="q36", arch="qwen35moe",
                       exe=str(self.f["eng"] / "strata-q36.exe"),
                       model_paths={"gguf": str(self.f["trunk"])})
        rc, out, _ = self.run_main(["--dry-run", "--yes"], answers=None)
        self.assertEqual(rc, 0, out)
        a = json.loads(out)["args"]
        self.assertEqual(a[a.index("--kv-type") + 1], "q4_0")
        self.assertNotIn("--no-graph", a)                           # ctx 32768 is not above 32k
        self.write_cfg(engine="strata-q36", kind="q36", arch="qwen35moe",
                       exe=str(self.f["eng"] / "strata-q36.exe"),
                       model_paths={"gguf": str(self.f["trunk"])},
                       params={"context": 40960})
        rc, out, _ = self.run_main(["--dry-run", "--yes"], answers=None)
        self.assertEqual(rc, 0, out)
        a = json.loads(out)["args"]
        self.assertIn("--no-graph", a)                               # above 32k: no CUDA graph
        self.assertIn("--vram-reserve-mib", a)
        self.write_cfg(engine="strata", kind="qwen4", arch="qwen4exp_q4_lite",
                       exe=str(self.f["eng"] / "strata.exe"),
                       model_paths={"pack": str(self.f["pack"]), "trunk": str(self.f["trunk"]),
                                    "ple": str(self.f["ple"]), "tokenizer": str(self.f["tok"])},
                       params={"context": 40960, "kv": "fp16"})
        rc, out, _ = self.run_main(["--dry-run", "--yes"], answers=None)
        self.assertEqual(rc, 0, out)
        a = json.loads(out)["args"]
        self.assertEqual(a[a.index("--kv") + 1], "fp16")             # the config's kv wins over the auto rule
        self.assertIn("--vram-reserve-mib", a)

    def test_engine_flag_switches_the_config(self):
        self.write_cfg()
        rc, out, _ = self.run_main(["--engine", "strata-q36", "--check", "--yes"], answers=None)
        self.assertEqual(rc, 3, out)                                 # the q36 kind still has no gguf path
        self.assertIn("gguf: (пусто)", out)
        cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["engine"], "strata-q36")
        self.assertEqual(cfg["kind"], "q36")


if __name__ == "__main__":
    unittest.main()