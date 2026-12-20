"""S1 (owner plan 2026-12-20): the server's KV dtype policy (strata_control/kv_policy.py) - the config's "kv_policy" picks the KV
cache dtype per model and per context at every start; the person's own --kv / --kv-type wins, "refuse": true stops a start whose KV
alone is bigger than the card, and a start on an engine path with no KV dtype flag (Nemotron, nemochonk, anything unknown) keeps
its args with one line saying why.

    python -m pytest serve/test_kv_policy.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import serve.server as server  # noqa: E402
from strata_control import kv_policy as K  # noqa: E402

Q4 = "engine/strata-q4-lite.exe"          # Qwen4's engine path: the one on strata.exe that takes --kv


class Policy(unittest.TestCase):
    def test_names_and_sizes(self):
        self.assertEqual(K.normalize("bf16"), "fp16")
        self.assertEqual(K.normalize(" Q8_0 "), "int8")
        self.assertEqual(K.normalize("E4M3"), "fp8")
        self.assertIsNone(K.normalize("nope"))
        self.assertEqual(K.bytes_per_token("strata", "fp8"), 1089)
        self.assertEqual(K.bytes_per_token("q36", "fp16"), 47104)     # own_path_fit.BYTES_PER_TOKEN
        self.assertEqual(K.bytes_per_token("q36", "int8"), 14016)
        self.assertEqual(K.bytes_per_token("q36", "q4"), 8384)
        self.assertIsNone(K.bytes_per_token("nemotron", "fp8"))

    def test_family(self):
        self.assertEqual(K.family_of({"arch": "qwen35moe"}), "q36")
        self.assertEqual(K.family_of({}, "engine/strata-q36.exe"), "q36")
        self.assertEqual(K.family_of({"arch": "nemotron_h_moe"}, "engine/strata.exe"), "nemotron")
        self.assertEqual(K.family_of({}, "engine/strata-nemochonk.exe"), "nemochonk")
        self.assertEqual(K.family_of({"arch": "qwen4exp_q4_lite"}, "engine/strata.exe"), "strata")
        self.assertEqual(K.family_of({}, "engine/strata.exe"), "unknown")

    def test_no_policy_changes_nothing(self):
        self.assertEqual(K.apply({"args": []}, ["--kv", "int8"]), (["--kv", "int8"], ""))
        args, note = K.apply({"args": [], "kv_policy": {"dtype": "nope"}}, ["--model", "x"], exe=Q4)
        self.assertEqual(args, ["--model", "x"])
        self.assertIn("unknown dtype", note)

    def test_the_persons_value_wins(self):
        args, note = K.apply({"args": [], "kv_policy": {"dtype": "fp8"}}, ["--kv", "int8", "--model", "x"], exe=Q4)
        self.assertEqual(args, ["--kv", "int8", "--model", "x"])
        self.assertIn("keeping the args", note)

    def test_the_policy_sets_a_flag_that_is_not_there(self):
        args, note = K.apply({"args": [], "kv_policy": {"dtype": "q4"}}, ["--model", "x"], exe=Q4)
        self.assertEqual(args, ["--model", "x", "--kv", "q4_0"])
        self.assertIn("kv policy: --kv q4_0", note)
        args, note = K.apply({"args": [], "kv_policy": {"dtype": "fp8"}}, ["--kv", "fp8"], exe=Q4)
        self.assertEqual(args, ["--kv", "fp8"])
        self.assertEqual(note, "")

    def test_above_gates_by_context(self):
        cfg = {"args": [], "kv_policy": {"dtype": "fp8", "above": 65536}}
        args, note = K.apply(cfg, ["--max-context", "32768"], exe=Q4)
        self.assertEqual(args, ["--max-context", "32768"])
        self.assertEqual(note, "")
        args, _ = K.apply(cfg, ["--max-context", "131072"], exe=Q4)
        self.assertEqual(args[args.index("--kv") + 1], "fp8")

    def test_a_start_the_card_cannot_hold(self):
        cfg = {"args": [], "kv_policy": {"dtype": "fp8", "refuse": True}}
        with self.assertRaises(SystemExit) as caught:
            K.apply(cfg, ["--max-context", "204800"], exe=Q4, vram_mib=100)
        self.assertIn("refused", str(caught.exception))
        args, note = K.apply({"args": [], "kv_policy": {"dtype": "fp8"}}, ["--max-context", "204800"], exe=Q4, vram_mib=100)
        self.assertEqual(args[args.index("--kv") + 1], "fp8")
        self.assertIn("does not fit", note)

    def test_q36_takes_what_the_source_has(self):
        args, note = K.apply({"args": [], "kv_policy": {"dtype": "int8"}}, ["--max-context", "32768"], exe="engine/strata-q36.exe")
        self.assertEqual(args[args.index("--kv-type") + 1], "q8_0")
        self.assertIn("--kv-type q8_0", note)
        args, note = K.apply({"args": [], "kv_policy": {"dtype": "fp8"}}, ["--max-context", "32768"], exe="engine/strata-q36.exe")
        self.assertEqual(args, ["--max-context", "32768"])
        self.assertIn("does not take a KV dtype of fp8", note)

    def test_the_paths_with_no_kv_flag_say_one_line(self):
        for cfg, exe, want in (({"arch": "nemotron_h_moe"}, "engine/strata.exe", "fp16 KV cache"),
                               ({}, "engine/strata-nemochonk.exe", "takes no KV dtype flag"),
                               ({}, "engine/strata.exe", "not one the policy knows")):
            args, note = K.apply({**cfg, "args": [], "kv_policy": {"dtype": "fp8"}}, ["--model", "x"], exe=exe)
            self.assertEqual(args, ["--model", "x"])
            self.assertIn(want, note)

    def test_auto_picks_the_best_that_fits(self):
        args, _ = K.apply({"args": [], "kv_policy": {"dtype": "auto"}}, ["--max-context", "32768"], exe=Q4, vram_mib=8192)
        self.assertEqual(args[args.index("--kv") + 1], "fp16")
        args, note = K.apply({"args": [], "kv_policy": {"dtype": "auto"}}, ["--max-context", "32768"], exe=Q4)
        self.assertNotIn("--kv", args)
        self.assertIn("needs the card's memory", note)

    def test_backends_that_take_no_kv_flag(self):
        # Metal stores the KV cache as int8 and is given no flag (kv_flag_wanted); the SYCL Strata port takes no --kv
        for be, word in (("metal", "int8"), ("sycl", "SYCL")):
            args, note = K.apply({"args": [], "kv_policy": {"dtype": "fp8"}}, ["--model", "x"], exe=Q4, vram_mib=8192, backend=be)
            self.assertEqual(args, ["--model", "x"])
            self.assertIn(word, note)

    def test_fp8_is_cuda_only(self):
        args, note = K.apply({"args": [], "kv_policy": {"dtype": "fp8"}}, ["--model", "x"], exe=Q4, vram_mib=8192, backend="hip")
        self.assertEqual(args, ["--model", "x"])
        self.assertIn("CUDA-only", note)
        args, _ = K.apply({"args": [], "kv_policy": {"dtype": "fp8"}}, ["--model", "x"], exe=Q4, vram_mib=8192, backend="cuda")
        self.assertEqual(args, ["--model", "x", "--kv", "fp8"])


class EngineArgsIntegration(unittest.TestCase):
    """The policy inside server.engine_args: the flag reaches the engine's args, the person's value survives, and a
    start the policy does not take comes out exactly as it came out without the policy (parity)."""

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.model = Path(d.name) / "m.gguf"
        self.model.write_bytes(b"x" * 1024)
        self.base = ["--native", str(self.model), "--max-context", "32768"]

    def out(self, cfg=None, exe="strata", vram=None):
        with mock.patch.object(server, "engine_has_text", return_value=True), \
                mock.patch.object(server, "drafting_vram_mib", return_value=vram):
            return server.engine_args({**{"args": list(self.base)}, **(cfg or {})}, exe, announce=False)

    def test_the_policy_reaches_the_engine_args(self):        # Qwen4's path: --kv
        out = self.out({"kv_policy": {"dtype": "fp8"}}, exe="strata-q4-lite.exe")
        self.assertEqual(out[out.index("--kv") + 1], "fp8")

    def test_the_persons_value_survives_the_policy(self):
        cfg = {"args": [*self.base, "--kv", "int8"], "kv_policy": {"dtype": "fp8"}}
        out = self.out(cfg, exe="strata-q4-lite.exe")
        self.assertEqual(out[out.index("--kv") + 1], "int8")

    def test_q36_arch_gets_kv_type(self):
        out = self.out({"arch": "qwen35moe", "kv_policy": {"dtype": "int8"}})
        self.assertEqual(out[out.index("--kv-type") + 1], "q8_0")

    def test_a_metal_start_keeps_its_args(self):                       # the Metal path stores the KV cache as int8 and takes no flag
        with mock.patch("strata_control.drafting.hardware_of_config", return_value=("metal", [])):
            out = self.out({"kv_policy": {"dtype": "fp8"}}, exe="strata-q4-lite.exe")
        self.assertNotIn("--kv", out)

    def test_without_the_policy_the_args_are_what_they_were(self):
        self.assertNotIn("--kv", self.out())

    def test_a_path_the_policy_does_not_take_is_untouched(self):
        plain = self.out()
        self.assertEqual(self.out({"arch": "nemotron_h_moe", "kv_policy": {"dtype": "fp8"}}), plain)
        self.assertEqual(self.out({"kv_policy": {"dtype": "fp8"}}), plain)


if __name__ == "__main__":
    unittest.main()