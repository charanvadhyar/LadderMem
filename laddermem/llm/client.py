"""Minimal client for an OpenAI-compatible chat endpoint (a local vLLM server) or the Claude API.

provider="openai" (default): POST {base_url}/chat/completions, key from OPENAI_API_KEY.
provider="anthropic": the native Claude Messages API, key from ANTHROPIC_API_KEY. Temperature is
left out for Claude models from 4.7 on, which reject values below 1; only text blocks are read.

The client is thread-safe and caps how many requests are in flight at once (max_concurrent), so
callers can fan work out over threads and let vLLM batch them without overloading the server.
"""

from __future__ import annotations

import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests


class ChatClient:
    def __init__(self, base_url: str = "http://localhost:8000/v1", model: str = "Qwen/Qwen3-8B",
                 temperature: float = 0.0, max_tokens: int = 128, timeout: float = 600.0,
                 extra_body: dict | None = None, max_concurrent: int = 16, provider: str = "openai"):
        self.provider = provider
        if provider == "anthropic" and (not base_url or "localhost" in base_url):
            base_url = "https://api.anthropic.com/v1"
        self.base_url = base_url.rstrip("/")
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.timeout = timeout
        # Qwen3 thinks by default; turn it off for short factual answers.
        if provider == "anthropic":
            self.extra_body = extra_body or {}
            self.api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        else:
            self.extra_body = extra_body if extra_body is not None else {"chat_template_kwargs": {"enable_thinking": False}}
            self.api_key = os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.max_concurrent = max_concurrent
        self._slots = threading.BoundedSemaphore(max_concurrent)
        self._lock = threading.Lock()
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _claude_takes_temperature(self) -> bool:
        m = re.search(r"claude-[a-z]+-(\d+)(?:-(\d+))?", self.model)
        if not m:
            return True
        major, minor = int(m.group(1)), int(m.group(2) or 0)
        return (major, minor) < (4, 7)

    def _request(self, messages: list[dict], max_tokens: int):
        if self.provider == "anthropic":
            system = "\n".join(m["content"] for m in messages if m["role"] == "system")
            body = {"model": self.model, "max_tokens": max_tokens,
                    "messages": [m for m in messages if m["role"] != "system"], **self.extra_body}
            if system:
                body["system"] = system
            if self._claude_takes_temperature():
                body["temperature"] = self.temperature
            headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01",
                       "content-type": "application/json"}
            return f"{self.base_url}/messages", body, headers
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": max_tokens, **self.extra_body}
        return f"{self.base_url}/chat/completions", body, {"Authorization": f"Bearer {self.api_key}"}

    def _parse(self, out: dict) -> tuple[str, int, int]:
        if self.provider == "anthropic":
            text = "".join(b.get("text", "") for b in out.get("content", []) if b.get("type") == "text")
            u = out.get("usage") or {}
            return text.strip(), u.get("input_tokens", 0), u.get("output_tokens", 0)
        u = out.get("usage") or {}
        return (out["choices"][0]["message"]["content"] or "").strip(), u.get("prompt_tokens", 0), \
            u.get("completion_tokens", 0)

    def chat(self, messages: list[dict], max_tokens: int | None = None, retries: int = 6) -> str:
        url, body, headers = self._request(messages, max_tokens or self.max_tokens)
        for attempt in range(retries):
            try:
                with self._slots:
                    r = requests.post(url, json=body, timeout=self.timeout, headers=headers)
                if r.status_code in (429, 500, 502, 503, 529) and attempt < retries - 1:
                    time.sleep(min(60, 2 ** attempt + float(r.headers.get("retry-after", 0) or 0)))
                    continue
                r.raise_for_status()
                text, pin, pout = self._parse(r.json())
                with self._lock:
                    self.calls += 1
                    self.prompt_tokens += pin
                    self.completion_tokens += pout
                return text
            except (requests.RequestException, KeyError, IndexError):
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)
        return ""

    def chat_many(self, batch: list[list[dict]], max_tokens: int | None = None, on_result=None) -> list[str]:
        """Send several conversations at once; results come back in input order.
        on_result(i, reply), if given, is called as each reply arrives (e.g. to save it at once)."""
        if not batch:
            return []

        def one(i):
            r = self.chat(batch[i], max_tokens=max_tokens)
            if on_result is not None:
                on_result(i, r)
            return r

        with ThreadPoolExecutor(max_workers=min(self.max_concurrent, len(batch))) as pool:
            return list(pool.map(one, range(len(batch))))

    # Locks cannot be pickled; a client is rebuilt from its settings when a cached memory loads.
    def __getstate__(self):
        d = self.__dict__.copy()
        d.pop("_slots"); d.pop("_lock")
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        self._slots = threading.BoundedSemaphore(self.max_concurrent)
        self._lock = threading.Lock()

    def usage(self) -> dict:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens}
