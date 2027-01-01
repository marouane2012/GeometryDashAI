#!/usr/bin/env python3
"""Offline test-suite for the harness (no phone, no network, no cost).

Run:  python3 harness/tests/test_all.py
"""

from __future__ import annotations

import csv
import os
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.dirname(HERE)
sys.path.insert(0, HARNESS)
sys.path.insert(0, HERE)

import mock_provider  # noqa: E402

SRV, BASE = mock_provider.start(0)

import brain as brain_mod  # noqa: E402
import engine as engine_mod  # noqa: E402
import providers  # noqa: E402
import settings  # noqa: E402
from perceive import Frame  # noqa: E402

JPEG = b"\xff\xd8\xff\xe0fakejpeg\xff\xd9"


def _last_request():
    return mock_provider.STATE["requests"][-1]


class ProviderTests(unittest.TestCase):
    def setUp(self):
        mock_provider.STATE["requests"].clear()

    def _chat(self, model="mock-vlm", **kw):
        args = dict(provider="openai", base_url=BASE + "/v1", model=model,
                    api_key="testkey", system="sys", text="context",
                    jpeg_bytes=JPEG, max_tokens=48, temperature=0.15,
                    timeout=10, disable_thinking=True)
        args.update(kw)
        return providers.chat(**args)

    # --- URL / key helpers ---
    def test_normalize_base_url(self):
        n = providers.normalize_base_url
        self.assertEqual(n("openai", "http://127.0.0.1:9932"), "http://127.0.0.1:9932/v1")
        self.assertEqual(n("openai", "https://openrouter.ai/api/v1/"), "https://openrouter.ai/api/v1")
        self.assertEqual(n("openai", "https://api.openai.com/v1/chat/completions"),
                         "https://api.openai.com/v1")
        self.assertEqual(n("openai", "api.groq.com/openai/v1"), "https://api.groq.com/openai/v1")
        self.assertEqual(n("anthropic", "https://api.anthropic.com/v1"), "https://api.anthropic.com")
        self.assertEqual(n("gemini", "https://generativelanguage.googleapis.com/v1beta"),
                         "https://generativelanguage.googleapis.com")
        self.assertEqual(n("openai", ""), providers.PROVIDERS["openai"]["base_url"])

    def test_resolve_api_key(self):
        old = os.environ.pop("GD_HARNESS_API_KEY", None)
        try:
            os.environ.pop("OPENROUTER_API_KEY", None)
            self.assertEqual(providers.resolve_api_key("openai", "https://openrouter.ai/api/v1", "explicit"), "explicit")
            os.environ["OPENROUTER_API_KEY"] = "or-env"
            self.assertEqual(providers.resolve_api_key("openai", "https://openrouter.ai/api/v1"), "or-env")
            os.environ["GD_HARNESS_API_KEY"] = "generic"
            self.assertEqual(providers.resolve_api_key("openai", "https://openrouter.ai/api/v1"), "generic")
        finally:
            os.environ.pop("GD_HARNESS_API_KEY", None)
            os.environ.pop("OPENROUTER_API_KEY", None)
            if old is not None:
                os.environ["GD_HARNESS_API_KEY"] = old

    def test_missing_key_rejected_for_cloud(self):
        with self.assertRaises(providers.ProviderError):
            providers.chat(provider="openai", base_url="https://api.openai.com/v1",
                           model="x", api_key="", system="s", text="t",
                           jpeg_bytes=JPEG)

    # --- OpenAI-compatible ---
    def test_openai_streaming(self):
        out = self._chat()
        self.assertIn("hold", out["content"])
        self.assertEqual((out["in_tokens"], out["out_tokens"]), (41, 7))
        body = _last_request()["body"]
        self.assertEqual(body["stream"], True)
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertTrue(body["messages"][1]["content"][1]["image_url"]["url"].startswith(
            "data:image/jpeg;base64,"))
        self.assertEqual(_last_request()["headers"].get("Authorization"), "Bearer testkey")

    def test_openai_picky_badparam_adapts(self):
        out = self._chat(model="mock-badparam")
        self.assertIn("hold", out["content"])
        body = _last_request()["body"]
        for gone in ("stream_options", "chat_template_kwargs", "temperature"):
            self.assertNotIn(gone, body)
        self.assertTrue(body["stream"])

    def test_openai_picky_max_tokens_adapts(self):
        out = self._chat(model="mock-maxtokens")
        self.assertIn("hold", out["content"])
        body = _last_request()["body"]
        self.assertNotIn("max_tokens", body)
        self.assertEqual(body["max_completion_tokens"], 48)

    def test_openai_no_stream_adapts(self):
        out = self._chat(model="mock-nostream")
        self.assertIn("hold", out["content"])
        self.assertEqual((out["in_tokens"], out["out_tokens"]), (41, 7))
        self.assertFalse(_last_request()["body"]["stream"])

    def test_openai_401(self):
        with self.assertRaises(providers.ProviderError) as ctx:
            self._chat(model="mock-401")
        self.assertEqual(ctx.exception.status, 401)
        self.assertIn("401", str(ctx.exception))

    def test_list_models_openai(self):
        models = providers.list_models("openai", BASE + "/v1", "testkey")
        self.assertIn("mock-vlm", models)

    # --- Anthropic ---
    def test_anthropic(self):
        out = providers.chat(provider="anthropic", base_url=BASE,
                             model="claude-mock", api_key=mock_provider.ANTHROPIC_KEY,
                             system="sys", text="context", jpeg_bytes=JPEG,
                             max_tokens=48, temperature=0.15, timeout=10)
        self.assertIn("hold", out["content"])
        self.assertEqual((out["in_tokens"], out["out_tokens"]), (55, 9))
        req = _last_request()
        self.assertEqual(req["path"], "/v1/messages")
        self.assertEqual(req["body"]["system"], "sys")
        self.assertEqual(req["headers"].get("x-api-key"), mock_provider.ANTHROPIC_KEY)

    def test_anthropic_401(self):
        with self.assertRaises(providers.ProviderError):
            providers.chat(provider="anthropic", base_url=BASE, model="claude-mock",
                           api_key="wrong", system="s", text="t", jpeg_bytes=JPEG)

    def test_list_models_anthropic(self):
        models = providers.list_models("anthropic", BASE, mock_provider.ANTHROPIC_KEY)
        self.assertIn("claude-mock", models)

    # --- Gemini ---
    def test_gemini(self):
        out = providers.chat(provider="gemini", base_url=BASE, model="gemini-mock",
                             api_key=mock_provider.GEMINI_KEY, system="sys",
                             text="context", jpeg_bytes=JPEG, max_tokens=48,
                             temperature=0.15, timeout=10, disable_thinking=True)
        self.assertIn("release", out["content"])
        self.assertEqual((out["in_tokens"], out["out_tokens"]), (66, 8))
        req = _last_request()
        self.assertIn("gemini-mock:generateContent", req["path"])
        self.assertEqual(req["body"]["generationConfig"]["thinkingConfig"], {"thinkingBudget": 0})

    def test_list_models_gemini(self):
        models = providers.list_models("gemini", BASE, mock_provider.GEMINI_KEY)
        self.assertEqual(models, ["gemini-mock", "gemini-mock-pro"])


class BrainTests(unittest.TestCase):
    def _brain(self, model="mock-vlm", **kw):
        args = dict(provider="openai", base_url=BASE + "/v1", model=model,
                    api_key="testkey", timeout=10, disable_thinking=True)
        args.update(kw)
        return brain_mod.Brain(**args)

    def test_decide_ok(self):
        b = self._brain()
        d = b.decide("sys", JPEG, "tick=0", last_action="release")
        self.assertEqual((d["action"], d["state"], d["parsed"]), ("hold", "playing", True))
        self.assertEqual(b.calls, 1)
        self.assertEqual(b.total_in_tokens, 41)
        self.assertNotIn("error", d)

    def test_decide_json_retry(self):
        mock_provider.STATE["jsonfail_calls"] = 0
        b = self._brain(model="mock-jsonfail")
        d = b.decide("sys", JPEG, "tick=0", last_action="release")
        self.assertTrue(d["parsed"])
        self.assertEqual(d["action"], "hold")
        self.assertEqual(b.calls, 2)
        self.assertEqual(b.retries, 1)
        self.assertEqual(mock_provider.STATE["jsonfail_calls"], 2)
        # second attempt asked for ONLY the JSON object
        text = str(_last_request()["body"]["messages"])
        self.assertIn("ONLY the JSON object", text)

    def test_decide_parse_fail_repeats_last_action(self):
        b = self._brain(model="mock-reasoning")
        d = b.decide("sys", JPEG, "tick=0", last_action="hold")
        self.assertFalse(d["parsed"])
        self.assertEqual(d["action"], "hold")  # fail-safe: repeat last
        self.assertEqual(d["error"], "parse-fail")
        self.assertEqual(b.retries, 2)  # both JSON attempts failed to parse

    def test_decide_api_error_no_raise(self):
        b = self._brain(model="mock-401")
        d = b.decide("sys", JPEG, "tick=0", last_action="hold")
        self.assertFalse(d["parsed"])
        self.assertEqual(d["action"], "release")
        self.assertIn("401", d["error"])
        self.assertEqual(b.errors, 1)
        self.assertEqual(b.calls, 0)

    def test_test_connection(self):
        b = self._brain()
        r = b.test()
        self.assertTrue(r["ok"], r)
        r2 = self._brain(model="mock-401").test()
        self.assertFalse(r2["ok"])
        self.assertIn("401", r2["message"])

    def test_cancel_during_stream(self):
        b = self._brain(model="mock-slow", timeout=30)
        result = {}

        def worker():
            t0 = time.time()
            try:
                b.decide("sys", JPEG, "tick=0")
                result["outcome"] = "returned"
            except providers.Cancelled:
                result["outcome"] = "cancelled"
            result["elapsed"] = time.time() - t0

        th = threading.Thread(target=worker)
        th.start()
        time.sleep(0.5)
        b.cancel()
        th.join(timeout=5)
        self.assertFalse(th.is_alive(), "cancel did not interrupt stream")
        self.assertEqual(result["outcome"], "cancelled")
        self.assertLess(result["elapsed"], 3.0)


class FakeSource:
    def __init__(self, *a, **k):
        self.flash = False
        from PIL import Image
        self.img = Image.new("RGB", (640, 288), (30, 20, 60))

    def grab(self):
        return Frame(JPEG, self.img, self.img, 0.01)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self._orig_src = engine_mod.FrameSource
        self._orig_prog = engine_mod.read_progress
        engine_mod.FrameSource = FakeSource
        engine_mod.read_progress = lambda img: None
        self.tmp = tempfile.mkdtemp(prefix="gdtest_")

    def tearDown(self):
        engine_mod.FrameSource = self._orig_src
        engine_mod.read_progress = self._orig_prog

    def _cfg(self, model="mock-vlm", **kw):
        cfg = dict(provider="openai", base_url=BASE + "/v1", model=model,
                   api_key="testkey", timeout=10, dry_run=True,
                   outdir=self.tmp, frame_width=640)
        cfg.update(kw)
        return engine_mod.make_run_config(cfg)

    def _run(self, cfg, pre_stop=False):
        events = []
        eng = engine_mod.HarnessEngine(cfg, on_event=lambda k, d: events.append((k, d)))
        if pre_stop:
            eng.request_stop()
        summary = eng.run()
        return summary, events

    def test_three_ticks_and_csv(self):
        summary, events = self._run(self._cfg(max_ticks=3))
        self.assertEqual(summary["reason"], "max-ticks")
        self.assertEqual(summary["ticks"], 3)
        self.assertEqual(summary["calls"], 3)
        ticks = [d for k, d in events if k == "tick"]
        self.assertEqual(len(ticks), 3)
        self.assertEqual(ticks[0]["row"]["action"], "hold")
        with open(summary["csv"], newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 3)
        self.assertEqual(list(rows[0].keys()), engine_mod.CSV_FIELDS)
        self.assertEqual(rows[0]["planned"], "False")
        self.assertEqual(rows[0]["state"], "playing")

    def test_plan_skips_llm(self):
        summary, events = self._run(self._cfg(model="mock-plan", max_ticks=3))
        self.assertEqual(summary["ticks"], 3)
        self.assertEqual(summary["calls"], 1)  # "for":3 -> 2 planned ticks
        rows = [d["row"] for k, d in events if k == "tick"]
        self.assertFalse(rows[0]["planned"])
        self.assertTrue(rows[1]["planned"] and rows[2]["planned"])
        self.assertEqual({r["action"] for r in rows}, {"hold"})
        self.assertTrue(all(r["mode"] == "planned" for r in rows[1:]))

    def test_complete_stops(self):
        summary, _ = self._run(self._cfg(model="mock-complete", max_ticks=10))
        self.assertEqual(summary["reason"], "complete")
        self.assertEqual(summary["ticks"], 1)

    def test_api_error_stops_after_three(self):
        summary, events = self._run(self._cfg(model="mock-401", max_ticks=10))
        self.assertEqual(summary["reason"], "api-error")
        self.assertEqual(summary["ticks"], 3)
        self.assertEqual(summary["errors"], 3)
        rows = [d["row"] for k, d in events if k == "tick"]
        self.assertTrue(all(r["action"] == "release" and r["error"] for r in rows))

    def test_parse_error_stops(self):
        summary, _ = self._run(self._cfg(model="mock-reasoning", max_ticks=10))
        self.assertEqual(summary["reason"], "parse-error")
        self.assertEqual(summary["ticks"], 3)

    def test_pre_stopped(self):
        summary, events = self._run(self._cfg(max_ticks=3), pre_stop=True)
        self.assertEqual(summary["reason"], "stopped")
        self.assertEqual(summary["ticks"], 0)
        self.assertEqual([k for k, _ in events if k == "tick"], [])
        self.assertEqual(events[-1][0], "finish")

    def test_no_model_error(self):
        summary, _ = self._run(self._cfg(model=""))
        self.assertEqual(summary["reason"], "error")
        self.assertIn("No model", summary["error"])

    def test_save_frames(self):
        summary, _ = self._run(self._cfg(max_ticks=2, save_frames=True))
        self.assertTrue(os.path.isdir(summary["frames_dir"]))
        self.assertEqual(len(os.listdir(summary["frames_dir"])), 2)


class SettingsTests(unittest.TestCase):
    def test_remember_key(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "config.json")
            cfg = dict(settings.DEFAULTS)
            cfg.update({"api_key": "secret", "remember_key": False, "model": "m1"})
            settings.save_config(cfg, p)
            on_disk = settings.load_config(p)
            self.assertEqual(on_disk["api_key"], "")
            self.assertEqual(on_disk["model"], "m1")
            cfg["remember_key"] = True
            settings.save_config(cfg, p)
            self.assertEqual(settings.load_config(p)["api_key"], "secret")

    def test_make_run_config(self):
        rc = engine_mod.make_run_config({
            "provider": "openai", "base_url": "http://127.0.0.1:9932",
            "model": " qwen35-9b ", "api_key": "k", "max_ticks": "4"})
        self.assertEqual(rc.base_url, "http://127.0.0.1:9932/v1")
        self.assertEqual(rc.model, "qwen35-9b")
        self.assertEqual(rc.api_key, "k")
        self.assertEqual(rc.max_ticks, 4)
        rc2 = engine_mod.make_run_config({})
        self.assertEqual(rc2.provider, "openai")


if __name__ == "__main__":
    unittest.main(verbosity=2)
