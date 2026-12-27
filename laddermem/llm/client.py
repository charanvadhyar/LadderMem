"""Minimal client for any OpenAI-compatible chat endpoint, such as a local vLLM server.

The client is thread-safe and caps how many requests are in flight at once (max_concurrent), so
callers can fan work out over threads and let vLLM batch them without overloading the server.
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests


class ChatClient:
    def __init__(self, base_url: str = "http://localhost:8000/v1", model: str = "Qwen/Qwen3-8B",
                 temperature: float = 0.0, max_tokens: int = 128, timeout: float = 600.0,
                 extra_body: dict | None = None, max_concurrent: int = 16):
        self.base_url = base_url.rstrip("/")
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.timeout = timeout
        # Qwen3 thinks by default; turn it off for short factual answers.
        self.extra_body = extra_body if extra_body is not None else {"chat_template_kwargs": {"enable_thinking": False}}
        self.api_key = os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.max_concurrent = max_concurrent
        self._slots = threading.BoundedSemaphore(max_concurrent)
        self._lock = threading.Lock()
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def chat(self, messages: list[dict], max_tokens: int | None = None, retries: int = 3) -> str:
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": max_tokens or self.max_tokens, **self.extra_body}
        for attempt in range(retries):
            try:
                with self._slots:
                    r = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout,
                                      headers={"Authorization": f"Bearer {self.api_key}"})
                r.raise_for_status()
                out = r.json()
                usage = out.get("usage") or {}
                with self._lock:
                    self.calls += 1
                    self.prompt_tokens += usage.get("prompt_tokens", 0)
                    self.completion_tokens += usage.get("completion_tokens", 0)
                return out["choices"][0]["message"]["content"].strip()
            except (requests.RequestException, KeyError) as e:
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
