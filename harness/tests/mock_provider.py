"""Tiny mock LLM provider used by the test-suite (no network, no cost).

Implements enough of:
  POST /v1/chat/completions           (OpenAI-compatible, streaming + JSON)
  POST /v1/messages                   (Anthropic)
  POST /v1beta/models/<m>:generateContent  (Gemini)
  GET  /v1/models, /v1beta/models

Model names select behaviours:
  mock-vlm        default valid JSON decision (hold/playing, for=1)
  mock-plan       same but "for": 3
  mock-complete   state "complete"
  mock-jsonfail   first reply is prose, then valid JSON once asked for ONLY JSON
  mock-reasoning  always replies "I'm not sure" (invalid JSON)
  mock-401        always HTTP 401
  mock-badparam   400 on stream_options / chat_template_kwargs / temperature
  mock-maxtokens  400 on max_tokens (asks for max_completion_tokens)
  mock-nostream   400 on stream
  mock-needskey   401 unless Bearer testkey
  mock-slow       streams many chunks slowly (for cancel test)
  mock-text       plain "OK" (connectivity / providers test)
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MOCK_KEY = "testkey"
ANTHROPIC_KEY = "test-anthropic"
GEMINI_KEY = "test-gemini"

STATE = {"jsonfail_calls": 0, "requests": []}


def _decision(model: str, text: str) -> str:
    if "Reply with exactly: OK" in text:
        return "OK"
    if model == "mock-complete":
        return '{"action":"release","state":"complete","why":"done","for":1}'
    if model == "mock-plan":
        return '{"action":"hold","state":"playing","why":"corridor","for":3}'
    return '{"action":"hold","state":"playing","why":"spike ahead","for":1}'


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # silence
        pass

    # -- helpers -----------------------------------------------------------
    def _send_json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            return json.loads(raw)
        except ValueError:
            return {}

    def _err(self, code: int, msg: str) -> None:
        self._send_json(code, {"error": {"message": msg}})

    # -- GET ---------------------------------------------------------------
    def do_GET(self):
        if self.path == "/v1/models":
            # same path for OpenAI-compatible and Anthropic listings
            self._send_json(200, {"data": [{"id": "mock-vlm"}, {"id": "mock-plan"},
                                           {"id": "claude-mock"}]})
        elif self.path == "/v1beta/models":
            self._send_json(200, {"models": [{"name": "models/gemini-mock"},
                                             {"name": "models/gemini-mock-pro"}]})
        else:
            self._err(404, "not found")

    # -- POST --------------------------------------------------------------
    def do_POST(self):
        body = self._read_json()
        model = body.get("model", "")
        STATE["requests"].append({"path": self.path, "body": body,
                                  "headers": dict(self.headers)})

        if self.path == "/v1/chat/completions":
            return self._openai(body, model)
        if self.path == "/v1/messages":
            return self._anthropic(body)
        if self.path.startswith("/v1beta/models/") and self.path.endswith(":generateContent"):
            return self._gemini(body)
        return self._err(404, "not found")

    # -- OpenAI-compatible -------------------------------------------------
    def _openai(self, body: dict, model: str):
        auth = self.headers.get("Authorization", "")
        if model == "mock-401" or (model == "mock-needskey" and auth != f"Bearer {MOCK_KEY}"):
            return self._err(401, "Incorrect API key provided")
        if model == "mock-jsonfail":
            STATE["jsonfail_calls"] += 1
            asked = "ONLY the JSON object" in json.dumps(body.get("messages", []))
            text = (_decision("mock-vlm", "") if asked
                    else "I think we should hold, good luck!")
        elif model == "mock-reasoning":
            text = "I'm not sure what to do."
        else:
            text = _decision(model, json.dumps(body.get("messages", [])))

        stream = bool(body.get("stream"))
        # picky-API simulations
        if model == "mock-badparam":
            for p in ("stream_options", "chat_template_kwargs", "temperature"):
                if p in body:
                    return self._err(400, f"Unrecognized request argument supplied: {p}")
        if model == "mock-maxtokens" and "max_completion_tokens" not in body:
            return self._err(400, "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead.")
        if model == "mock-nostream" and stream:
            return self._err(400, "Invalid parameter: 'stream' is not supported by this model")

        usage = {"prompt_tokens": 41, "completion_tokens": 7}
        if not stream:
            msg = {"role": "assistant", "content": text}
            if model == "mock-reasoning":
                msg = {"role": "assistant", "content": "", "reasoning_content": "hmm"}
            return self._send_json(200, {"choices": [{"message": msg}], "usage": usage})

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def chunk(obj: dict):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        try:
            pieces = [text[i:i + 4] for i in range(0, len(text), 4)] or [""]
            if model == "mock-slow":
                pieces = ["x"] * 200
            for p in pieces:
                chunk({"choices": [{"delta": {"content": p}}]})
                if model == "mock-slow":
                    time.sleep(0.05)
            if body.get("stream_options", {}).get("include_usage"):
                chunk({"choices": [], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True

    # -- Anthropic ---------------------------------------------------------
    def _anthropic(self, body: dict):
        if self.headers.get("x-api-key") != ANTHROPIC_KEY:
            return self._err(401, "invalid x-api-key")
        if self.headers.get("anthropic-version") != "2023-06-01":
            return self._err(400, "missing anthropic-version")
        blocks = body.get("messages", [{}])[0].get("content", [])
        has_image = any(b.get("type") == "image" and
                        b.get("source", {}).get("type") == "base64" and
                        b.get("source", {}).get("data") for b in blocks if isinstance(b, dict))
        if not has_image:
            return self._err(400, "no image")
        text = " ".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        reply = "OK" if "Reply with exactly: OK" in text else \
            '{"action":"hold","state":"playing","why":"anthropic mock","for":1}'
        return self._send_json(200, {
            "content": [{"type": "text", "text": reply}],
            "usage": {"input_tokens": 55, "output_tokens": 9},
        })

    # -- Gemini ------------------------------------------------------------
    def _gemini(self, body: dict):
        if self.headers.get("x-goog-api-key") != GEMINI_KEY:
            return self._err(401, "API key not valid")
        parts = body.get("contents", [{}])[0].get("parts", [])
        has_image = any("inline_data" in p and p["inline_data"].get("data") for p in parts)
        if not has_image:
            return self._err(400, "no inline_data")
        text = " ".join(p.get("text", "") for p in parts if "text" in p)
        reply = "OK" if "Reply with exactly: OK" in text else \
            '{"action":"release","state":"playing","why":"gemini mock","for":1}'
        return self._send_json(200, {
            "candidates": [{"content": {"parts": [{"text": reply}]}}],
            "usageMetadata": {"promptTokenCount": 66, "candidatesTokenCount": 8},
        })


def start(port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


if __name__ == "__main__":
    srv, url = start(18099)
    print("mock provider on", url)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        srv.shutdown()
