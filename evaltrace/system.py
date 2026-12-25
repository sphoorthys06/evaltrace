"""Build the system from a YAML config, plus the evalkit target function.

Every knob the experiments compare (model, quantization tag, retrieval mode, reranker,
k) is a config value or a target kwarg, so one eval suite runs the whole grid.
"""
from __future__ import annotations

import copy
import json
import threading
from pathlib import Path
from typing import Any

import yaml

from .agent.agent import PROMPTS, RagAgent
from .ingest.chunk import chunk_document
from .llm.clients import make_llm
from .retrieval.index import CrossEncoderReranker, HashingEmbedder, Index, Retriever, SentenceTransformerEmbedder
from .types import Chunk


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text())
    cfg["_dir"] = str(path.parent)
    return cfg


def _p(cfg: dict, key: str) -> Path:
    p = Path(cfg[key])
    return p if p.is_absolute() else Path(cfg["_dir"]) / p


def make_embedder(spec: dict[str, Any] | None):
    if not spec or spec.get("type") == "none":
        return None
    if spec.get("type") == "hashing":
        return HashingEmbedder(spec.get("dim", 512))
    return SentenceTransformerEmbedder(spec.get("model", "BAAI/bge-small-en-v1.5"), spec.get("query_prefix", ""))


def build_chunks(cfg: dict[str, Any]) -> list[Chunk]:
    text_dir = _p(cfg, "text_dir")
    meta = json.loads((text_dir.parent / "meta.json").read_text())
    ch = cfg.get("chunking", {})
    chunks: list[Chunk] = []
    for f in sorted(text_dir.glob("*.txt")):
        m = meta.get(f.stem, {})
        chunks += chunk_document(f.stem, m.get("company", f.stem.split("-")[0]), m.get("year"),
                                 f.read_text(), chunk_words=ch.get("words", 220),
                                 overlap_words=ch.get("overlap", 40))
    return chunks


def build_index(cfg: dict[str, Any], rebuild: bool = False) -> Index:
    emb = make_embedder(cfg.get("embedder"))
    idx_dir = _p(cfg, "index_dir")
    if not rebuild and (idx_dir / "chunks.jsonl").exists():
        return Index.load(idx_dir, emb)
    index = Index(build_chunks(cfg), emb)
    index.save(idx_dir)
    return index


def build_agent(cfg: dict[str, Any]) -> RagAgent:
    index = build_index(cfg)
    r = cfg.get("retrieval", {})
    rer = CrossEncoderReranker(r["rerank"]) if r.get("rerank") else None
    retriever = Retriever(index, mode=r.get("mode", "hybrid"), reranker=rer, candidates=r.get("candidates", 30))
    a = cfg.get("agent", {})
    llm = make_llm(cfg["llm"])
    prompt = PROMPTS[a.get("prompt", "v1")]
    if a.get("type", "plain") == "langgraph":
        from .agent.langgraph_agent import LangGraphRagAgent
        return LangGraphRagAgent(llm, retriever, max_steps=a.get("max_steps", 6), k=r.get("k", 5),
                                 max_revisions=a.get("max_revisions", 1), check_claims=a.get("check_claims", True),
                                 max_claims=a.get("max_claims", 3), system_prompt=prompt)
    return RagAgent(llm, retriever, max_steps=a.get("max_steps", 6), k=r.get("k", 5), system_prompt=prompt)


def apply_overrides(cfg: dict[str, Any], model: str | None = None, retrieval_mode: str | None = None,
                    rerank: str | bool | None = None, k: int | None = None,
                    agent: str | None = None, check_claims: bool | None = None,
                    max_revisions: int | None = None, prompt: str | None = None,
                    inline_tools: bool | None = None) -> dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    if inline_tools is not None:
        cfg["llm"] = {**cfg.get("llm", {}), "inline_tools": bool(inline_tools)}
    if prompt:
        cfg.setdefault("agent", {})["prompt"] = prompt
    if agent:
        cfg.setdefault("agent", {})["type"] = agent
    if check_claims is not None:
        cfg.setdefault("agent", {})["check_claims"] = bool(check_claims)
    if max_revisions is not None:
        cfg.setdefault("agent", {})["max_revisions"] = int(max_revisions)
    if model:
        cfg["llm"] = {**cfg.get("llm", {}), "model": model}
    if retrieval_mode:
        cfg.setdefault("retrieval", {})["mode"] = retrieval_mode
    if rerank is not None:
        cfg.setdefault("retrieval", {})["rerank"] = (cfg["retrieval"].get("rerank_model") if rerank is True
                                                     else (rerank or None))
    if k:
        cfg.setdefault("retrieval", {})["k"] = k
    return cfg


# ---------------------------------------------------------------- evalkit target

_AGENTS: dict[str, RagAgent] = {}
_LOCK = threading.Lock()


def predict(inputs: dict[str, Any], config: str = "configs/fixture.yaml", **overrides):
    """evalkit target: question in, trace out (plus token counts for throughput metrics)."""
    from evalkit import Response
    if not Path(config).is_absolute() and not Path(config).exists():
        config = str(Path(__file__).resolve().parents[1] / config)  # relative to the repo root
    key = json.dumps([config, overrides], sort_keys=True)
    with _LOCK:
        if key not in _AGENTS:
            _AGENTS[key] = build_agent(apply_overrides(load_config(config), **overrides))
    trace = _AGENTS[key].run(inputs["question"])
    return Response(output=trace.to_dict(), input_tokens=trace.input_tokens, output_tokens=trace.output_tokens)
