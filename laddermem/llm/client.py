"""Minimal client for any OpenAI-compatible chat endpoint, such as a local vLLM server."""

from __future__ import annotations

import os
import time

import requests


class ChatClient:
    def __init__(self, base_url: str = "http://localhost:8000/v1", model: str = "Qwen/Qwen3-8B",
                 temperature: float = 0.0, max_tokens: int = 128, timeout: float = 600.0,
                 extra_body: dict | None = None):
        self.base_url = base_url.rstrip("/")
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.timeout = timeout
        # Qwen3 thinks by default; turn it off for short factual answers.
        self.extra_body = extra_body if extra_body is not None else {"chat_template_kwargs": {"enable_thinking": False}}
        self.api_key = os.environ.get("OPENAI_API_KEY", "EMPTY")
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def chat(self, messages: list[dict], max_tokens: int | None = None, retries: int = 3) -> str:
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "max_tokens": max_tokens or self.max_tokens, **self.extra_body}
        for attempt in range(retries):
            try:
                r = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout,
                                  headers={"Authorization": f"Bearer {self.api_key}"})
                r.raise_for_status()
                out = r.json()
                usage = out.get("usage") or {}
                self.calls += 1
                self.prompt_tokens += usage.get("prompt_tokens", 0)
                self.completion_tokens += usage.get("completion_tokens", 0)
                return out["choices"][0]["message"]["content"].strip()
            except (requests.RequestException, KeyError) as e:
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)
        return ""

    def usage(self) -> dict:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens}
