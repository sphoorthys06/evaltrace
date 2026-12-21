"""Minimal local-model call for judges, through Ollama's HTTP API (no extra dependency)."""
from __future__ import annotations

import json
import os
import urllib.request


def ollama_complete(model: str, prompt: str, json_mode: bool = False, host: str | None = None,
                    timeout_s: float = 300) -> str:
    host = (host or os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
    if not host.startswith("http"):
        host = "http://" + host
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
            "options": {"temperature": 0, "seed": 0}}
    if json_mode:
        body["format"] = "json"
    req = urllib.request.Request(f"{host}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        return json.loads(r.read())["message"]["content"]
