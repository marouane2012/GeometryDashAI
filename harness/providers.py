"""Model provider adapters: one tiny chat call with one image + text.

Supported back ends
  * openai    - any OpenAI-compatible /chat/completions endpoint: OpenAI,
                OpenRouter, Groq, Together, DeepSeek, Mistral, xAI, Ollama,
                LM Studio, llama.cpp, vLLM, ...
  * anthropic - Anthropic Messages API (Claude)
  * gemini    - Google Gemini generateContent API

The harness only needs three things from a provider: give it a system
prompt + a text line + a JPEG and get a short text answer back, with token
usage if available. Everything provider-specific lives here.
"""

from __future__ import annotations

import base64
import json
import os
import time
from urllib.parse import urlparse

import requests

PROVIDERS: dict[str, dict] = {
    "openai": {
        "label": "OpenAI-compatible (cloud or local)",
        "base_url": "https://api.openai.com/v1",
        "key_env": "OPENAI_API_KEY",
    },
    "anthropic": {
        "label": "Anthropic (Claude)",
        "base_url": "https://api.anthropic.com",
        "key_env": "ANTHROPIC_API_KEY",
    },
    "gemini": {
        "label": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com",
        "key_env": "GEMINI_API_KEY",
    },
}


class ProviderError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class Cancelled(Exception):
    """Raised when the user stopped the run while a request was in flight."""


def is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1", "0.0.0.0") or \
        host.startswith("192.168.") or host.startswith("10.")


def env_key_names(provider: str, base_url: str) -> list[str]:
    names = ["GD_HARNESS_API_KEY"]
    if provider == "anthropic":
        names.append("ANTHROPIC_API_KEY")
    elif provider == "gemini":
        names += ["GEMINI_API_KEY", "GOOGLE_API_KEY"]
    else:
        host = (urlparse(base_url).hostname or "").lower()
        mapping = [
            ("openrouter", "OPENROUTER_API_KEY"),
            ("groq", "GROQ_API_KEY"),
            ("together", "TOGETHER_API_KEY"),
            ("deepseek", "DEEPSEEK_API_KEY"),
            ("mistral", "MISTRAL_API_KEY"),
            ("fireworks", "FIREWORKS_API_KEY"),
            ("x.ai", "XAI_API_KEY"),
            ("perplexity", "PERPLEXITY_API_KEY"),
            ("openai", "OPENAI_API_KEY"),
        ]
        for frag, env in mapping:
            if frag in host:
                names.append(env)
        names.append("OPENAI_API_KEY")
    return list(dict.fromkeys(names))


def resolve_api_key(provider: str, base_url: str, explicit: str = "") -> str:
    """Explicit key > GD_HARNESS_API_KEY > provider-specific env var."""
    if explicit:
        return explicit.strip()
    for name in env_key_names(provider, base_url):
        val = os.environ.get(name)
        if val:
            return val.strip()
    return ""


def normalize_base_url(provider: str, base_url: str) -> str:
    url = (base_url or "").strip().rstrip("/")
    if not url:
        url = PROVIDERS[provider]["base_url"]
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    if provider == "openai":
        if url.endswith("/chat/completions"):
            url = url[: -len("/chat/completions")]
        if urlparse(url).path in ("", "/"):
            url += "/v1"
    elif provider == "anthropic":
        for suf in ("/v1/messages", "/messages", "/v1"):
            if url.endswith(suf):
                url = url[: -len(suf)]
                break
    elif provider == "gemini":
        for suf in (":generateContent", "/v1beta", "/v1"):
            if url.endswith(suf):
                url = url[: -len(suf)]
                break
    return url.rstrip("/")


# --------------------------------------------------------------------------
# HTTP helpers

def _error_text(r: requests.Response) -> str:
    try:
        j = r.json()
    except ValueError:
        return f"HTTP {r.status_code}: {r.text[:300]}"
    err = j.get("error") if isinstance(j, dict) else None
    if isinstance(err, dict):
        msg = err.get("message") or json.dumps(err)[:300]
    elif err:
        msg = str(err)
    else:
        msg = json.dumps(j)[:300]
    return f"HTTP {r.status_code}: {msg}"[:500]


def _b64(jpeg_bytes: bytes) -> str:
    return base64.b64encode(jpeg_bytes).decode("ascii")


def _timeout(timeout: float) -> tuple[float, float]:
    return (min(10.0, timeout), float(timeout))


class _HttpError(ProviderError):
    pass


# --------------------------------------------------------------------------
# OpenAI-compatible

def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content
                       if isinstance(p, dict) and isinstance(p.get("text"), str))
    return ""


def _adapt_openai(body: dict, msg: str, tried: set) -> bool:
    """Make the request body acceptable to a picky OpenAI-compatible API."""
    low = msg.lower()

    def drop(key: str) -> bool:
        if key not in tried and key in body:
            body.pop(key)
            tried.add(key)
            return True
        return False

    if "stream_options" in low and drop("stream_options"):
        return True
    if ("chat_template_kwargs" in low or "enable_thinking" in low
            or "unknown field" in low and "chat_template_kwargs" in tried) \
            and drop("chat_template_kwargs"):
        return True
    if "max_tokens" in low and "max_tokens" in body and "max_tokens" not in tried:
        body["max_completion_tokens"] = body.pop("max_tokens")
        tried.add("max_tokens")
        return True
    if "temperature" in low and drop("temperature"):
        return True
    if "stream" in low and body.get("stream") and "stream" not in tried:
        body["stream"] = False
        tried.add("stream")
        return True
    return False


def _cancelled(cancel_event) -> bool:
    return bool(cancel_event is not None and cancel_event.is_set())


def _openai_once(session: requests.Session, url: str, headers: dict, body: dict,
                 timeout: float, cancel_event, tried: set) -> dict:
    try:
        r = session.post(url, json=body, headers=headers, timeout=_timeout(timeout),
                         stream=bool(body.get("stream")))
    except requests.RequestException as e:
        raise ProviderError(f"connection failed: {e}")

    if r.status_code >= 400:
        detail = _error_text(r)
        r.close()
        if r.status_code in (400, 422) and _adapt_openai(body, detail, tried):
            return _openai_once(session, url, headers, body, timeout, cancel_event, tried)
        raise _HttpError(detail, r.status_code)

    ctype = (r.headers.get("content-type") or "").lower()
    if "text/event-stream" in ctype:
        content, in_tok, out_tok = "", 0, 0
        try:
            for raw in r.iter_lines(decode_unicode=True):
                if _cancelled(cancel_event):
                    raise Cancelled()
                if not raw:
                    continue
                line = raw.strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                if isinstance(chunk.get("error"), (dict, str)):
                    raise ProviderError(f"provider stream error: {chunk['error']}")
                usage = chunk.get("usage")
                if isinstance(usage, dict) and usage:
                    in_tok = int(usage.get("prompt_tokens") or 0)
                    out_tok = int(usage.get("completion_tokens") or 0)
                for ch in chunk.get("choices") or []:
                    delta = ch.get("delta") or ch.get("message") or {}
                    content += _content_to_text(delta.get("content"))
        finally:
            r.close()
        return {"content": content, "in_tokens": in_tok, "out_tokens": out_tok}

    # non-streaming JSON (or a server that ignored stream=True)
    try:
        j = r.json()
    except ValueError:
        raise ProviderError(f"provider returned non-JSON: {r.text[:200]}")
    finally:
        r.close()
    if isinstance(j.get("error"), (dict, str)):
        raise ProviderError(f"provider error: {j['error']}")
    choices = j.get("choices") or []
    if not choices:
        raise ProviderError("provider returned no choices")
    msg = choices[0].get("message") or {}
    usage = j.get("usage") or {}
    return {
        "content": _content_to_text(msg.get("content")),
        "in_tokens": int(usage.get("prompt_tokens") or 0),
        "out_tokens": int(usage.get("completion_tokens") or 0),
    }


def _openai_chat(base_url, model, api_key, system, text, b64, max_tokens,
                 temperature, timeout, disable_thinking, extra_body,
                 cancel_event, session) -> dict:
    url = base_url + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    content = [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
    ]
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if disable_thinking:
        # Qwen3.x on llama.cpp / vLLM / OpenRouter: skip the essay.
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if extra_body:
        body.update(extra_body)

    return _openai_once(session, url, headers, body, timeout, cancel_event, set())


# --------------------------------------------------------------------------
# Anthropic

def _anthropic_chat(base_url, model, api_key, system, text, b64, max_tokens,
                    temperature, timeout, disable_thinking, extra_body,
                    cancel_event, session) -> dict:
    url = base_url + "/v1/messages"
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    body = {
        "model": model,
        "max_tokens": int(max_tokens),
        "temperature": max(0.0, min(1.0, float(temperature))),
        "system": system,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64",
                                             "media_type": "image/jpeg", "data": b64}},
                {"type": "text", "text": text},
            ],
        }],
    }
    if extra_body:
        body.update(extra_body)

    for attempt in range(2):
        if cancel_event is not None and cancel_event.is_set():
            raise Cancelled()
        try:
            r = session.post(url, json=body, headers=headers, timeout=_timeout(timeout))
        except requests.RequestException as e:
            raise ProviderError(f"connection failed: {e}")
        if r.status_code >= 400:
            detail = _error_text(r)
            if r.status_code in (400, 422) and attempt == 0 and "temperature" in detail.lower() and "temperature" in body:
                body.pop("temperature")
                continue
            raise ProviderError(detail, r.status_code)
        j = r.json()
        blocks = j.get("content") or []
        content = "".join(b.get("text", "") for b in blocks
                          if isinstance(b, dict) and b.get("type") == "text")
        usage = j.get("usage") or {}
        return {"content": content,
                "in_tokens": int(usage.get("input_tokens") or 0),
                "out_tokens": int(usage.get("output_tokens") or 0)}
    raise ProviderError("Anthropic request failed after adaptation")


# --------------------------------------------------------------------------
# Google Gemini

def _gemini_chat(base_url, model, api_key, system, text, b64, max_tokens,
                 temperature, timeout, disable_thinking, extra_body,
                 cancel_event, session) -> dict:
    model_id = (model or "").split("/")[-1]
    url = f"{base_url}/v1beta/models/{model_id}:generateContent"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    gen: dict = {"maxOutputTokens": int(max_tokens), "temperature": float(temperature)}
    if disable_thinking:
        gen["thinkingConfig"] = {"thinkingBudget": 0}
    body = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [
            {"text": text},
            {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
        ]}],
        "generationConfig": gen,
    }
    if extra_body:
        body.update(extra_body)

    for attempt in range(3):
        if cancel_event is not None and cancel_event.is_set():
            raise Cancelled()
        try:
            r = session.post(url, json=body, headers=headers, timeout=_timeout(timeout))
        except requests.RequestException as e:
            raise ProviderError(f"connection failed: {e}")
        if r.status_code >= 400:
            detail = _error_text(r)
            low = detail.lower()
            if r.status_code in (400, 422) and attempt < 2:
                if "thinking" in low and "thinkingConfig" in body["generationConfig"]:
                    body["generationConfig"].pop("thinkingConfig")
                    continue
                if "temperature" in low and "temperature" in body["generationConfig"]:
                    body["generationConfig"].pop("temperature")
                    continue
            raise ProviderError(detail, r.status_code)
        j = r.json()
        cands = j.get("candidates") or []
        if not cands:
            fb = j.get("promptFeedback") or {}
            raise ProviderError(f"Gemini returned no candidates ({fb.get('blockReason', 'unknown reason')})")
        parts = (cands[0].get("content") or {}).get("parts") or []
        content = "".join(p.get("text", "") for p in parts
                          if isinstance(p, dict) and "text" in p and not p.get("thought"))
        um = j.get("usageMetadata") or {}
        return {"content": content,
                "in_tokens": int(um.get("promptTokenCount") or 0),
                "out_tokens": int(um.get("candidatesTokenCount") or 0)}
    raise ProviderError("Gemini request failed after adaptation")


# --------------------------------------------------------------------------
# Public API

def chat(provider: str, base_url: str, model: str, api_key: str,
         system: str, text: str, jpeg_bytes: bytes,
         max_tokens: int = 48, temperature: float = 0.0, timeout: float = 60.0,
         disable_thinking: bool = False, extra_body: dict | None = None,
         cancel_event=None, session: requests.Session | None = None) -> dict:
    """One round trip. Returns {"content", "in_tokens", "out_tokens"}."""
    provider = provider if provider in PROVIDERS else "openai"
    base = normalize_base_url(provider, base_url)
    if not model:
        raise ProviderError("no model name configured")
    if not api_key and not is_local_url(base):
        names = ", ".join(env_key_names(provider, base)[:3])
        raise ProviderError(f"missing API key for {base} (enter one or set {names})")
    own_session = session is None
    if own_session:
        session = requests.Session()
    b64 = _b64(jpeg_bytes)
    try:
        if provider == "openai":
            return _openai_chat(base, model, api_key, system, text, b64, max_tokens,
                                temperature, timeout, disable_thinking,
                                extra_body, cancel_event, session)
        if provider == "anthropic":
            return _anthropic_chat(base, model, api_key, system, text, b64, max_tokens,
                                   temperature, timeout, disable_thinking,
                                   extra_body, cancel_event, session)
        return _gemini_chat(base, model, api_key, system, text, b64, max_tokens,
                            temperature, timeout, disable_thinking,
                            extra_body, cancel_event, session)
    finally:
        if own_session:
            session.close()


def list_models(provider: str, base_url: str, api_key: str,
                timeout: float = 15.0) -> list[str]:
    """Best-effort model listing for the GUI's 'Fetch' button."""
    provider = provider if provider in PROVIDERS else "openai"
    base = normalize_base_url(provider, base_url)
    if not api_key and not is_local_url(base):
        names = ", ".join(env_key_names(provider, base)[:3])
        raise ProviderError(f"missing API key (enter one or set {names})")
    try:
        if provider == "openai":
            r = requests.get(base + "/models", timeout=timeout,
                             headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
            if r.status_code >= 400:
                raise ProviderError(_error_text(r), r.status_code)
            j = r.json()
            items = j.get("data") if isinstance(j, dict) else j
            return sorted({str(m.get("id")) for m in items or []
                           if isinstance(m, dict) and m.get("id")})
        if provider == "anthropic":
            r = requests.get(base + "/v1/models", timeout=timeout,
                             headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"})
            if r.status_code >= 400:
                raise ProviderError(_error_text(r), r.status_code)
            j = r.json()
            return sorted({str(m.get("id")) for m in j.get("data", [])
                           if isinstance(m, dict) and m.get("id")})
        r = requests.get(base + "/v1beta/models", timeout=timeout,
                         headers={"x-goog-api-key": api_key})
        if r.status_code >= 400:
            raise ProviderError(_error_text(r), r.status_code)
        j = r.json()
        out = []
        for m in j.get("models", []):
            name = str(m.get("name", ""))
            if name.startswith("models/"):
                name = name[len("models/"):]
            if name:
                out.append(name)
        return sorted(set(out))
    except requests.RequestException as e:
        raise ProviderError(f"connection failed: {e}")
