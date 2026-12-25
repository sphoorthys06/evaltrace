"""LLM clients. Everything runs on local models through Ollama's HTTP API.

`OllamaClient` is the real one. `RuleBasedLLM` is a deterministic stand-in so the
pipeline, the eval pack and CI run on any machine without a model; its scores are
not results.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]


@dataclass
class LLMReply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


def inline_tool_calls(content: str, tool_names: set[str]) -> list[ToolCall]:
    """Recover tool calls a model wrote as JSON text instead of using the tool-call channel,
    e.g. '{"name": "calculator", "parameters": {"expression": "1+1"}}'. Some models (Llama 3.1
    on Ollama, in our benchmark) do this often; without a fallback the text becomes the answer."""
    calls: list[ToolCall] = []
    dec = json.JSONDecoder()
    i = 0
    while (i := content.find("{", i)) != -1:
        try:
            obj, end = dec.raw_decode(content[i:])
        except ValueError:
            i += 1
            continue
        i += end
        if isinstance(obj, dict) and obj.get("name") in tool_names:
            args = obj.get("parameters", obj.get("arguments", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {"_raw": args}
            calls.append(ToolCall(obj["name"], args if isinstance(args, dict) else {}))
    return calls


class OllamaClient:
    """Chat with tool calling via POST /api/chat (Ollama >= 0.3)."""

    def __init__(self, model: str, host: str = "http://localhost:11434", temperature: float = 0.0,
                 num_ctx: int = 8192, seed: int | None = 0, timeout_s: float = 300, keep_alive: str = "10m",
                 inline_tools: bool = False):
        self.model, self.host = model, host.rstrip("/")
        self.inline_tools = inline_tools  # off by default so earlier runs stay comparable
        self.options = {"temperature": temperature, "num_ctx": num_ctx}
        if seed is not None:
            self.options["seed"] = seed
        self.timeout, self.keep_alive = timeout_s, keep_alive

    def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
             json_mode: bool = False) -> LLMReply:
        body: dict[str, Any] = {"model": self.model, "messages": messages, "stream": False,
                                "options": self.options, "keep_alive": self.keep_alive}
        if tools:
            body["tools"] = tools
        if json_mode:
            body["format"] = "json"
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read())
        msg = data.get("message", {})
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {"_raw": args}
            calls.append(ToolCall(fn.get("name", ""), args))
        content = msg.get("content", "") or ""
        if not calls and self.inline_tools and tools:
            names = {t["function"]["name"] for t in tools}
            calls = inline_tool_calls(content, names)
            if calls:
                content = ""
        return LLMReply(content=content, tool_calls=calls,
                        input_tokens=int(data.get("prompt_eval_count") or 0),
                        output_tokens=int(data.get("eval_count") or 0),
                        latency_s=time.perf_counter() - t0)

    def complete(self, prompt: str, json_mode: bool = False) -> str:
        return self.chat([{"role": "user", "content": prompt}], json_mode=json_mode).content


class RuleBasedLLM:
    """Deterministic fake: search once, then answer from the best passage with a citation."""

    model = "rule-based-fake"

    def chat(self, messages, tools=None, json_mode=False) -> LLMReply:
        user = next(m["content"] for m in messages if m["role"] == "user")
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if tools and not tool_msgs:
            q = user.split("Question:", 1)[-1].strip()
            return LLMReply(tool_calls=[ToolCall("search_docs", {"query": q, "k": 5})], input_tokens=len(user) // 4)
        if not tool_msgs:
            return LLMReply(content="I cannot find this in the filings.")
        passages = re.findall(r'<document id="([^"]+)">\s*(.*?)\s*</document>', tool_msgs[-1]["content"], re.S)
        q_tokens = set(re.findall(r"[a-z0-9]+", user.lower())) - {"what", "the", "was", "in", "of", "for", "is"}
        best, best_overlap = None, 0
        for pid, text in passages:
            for sent in re.split(r"(?<=[.!?])\s+", text):
                ov = len(q_tokens & set(re.findall(r"[a-z0-9]+", sent.lower())))
                if ov > best_overlap:
                    best, best_overlap = (pid, sent), ov
        if best is None or best_overlap < 3:
            return LLMReply(content="I cannot find this in the filings.")
        return LLMReply(content=f"{best[1]} [{best[0]}]", input_tokens=sum(len(m['content']) for m in messages) // 4,
                        output_tokens=len(best[1]) // 4)

    def complete(self, prompt: str, json_mode: bool = False) -> str:
        # crude judge: a claim is supported if most of its words appear in the passages
        m = re.search(r"Passages:\s*(.*)\s*Claim:\s*(.*?)\s*Answer", prompt, re.S)
        if not m:
            return '{"supported": false}'
        ctx = set(re.findall(r"[a-z0-9.]+", m.group(1).lower()))
        claim = [w for w in re.findall(r"[a-z0-9.]+", m.group(2).lower()) if len(w) > 2]
        share = sum(w in ctx for w in claim) / max(len(claim), 1)
        return json.dumps({"supported": share >= 0.7})


def make_llm(spec: dict[str, Any] | str):
    if isinstance(spec, str):
        spec = {"model": spec}
    spec = dict(spec)
    model = spec.pop("model")
    if model in ("fake", "rule-based-fake"):
        return RuleBasedLLM()
    return OllamaClient(model, **spec)
