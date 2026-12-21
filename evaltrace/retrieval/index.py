"""Hybrid retrieval: BM25 + dense embeddings fused with reciprocal rank fusion (RRF),
then an optional cross-encoder rerank. Every stage can be switched off from config,
which is what the retrieval ablations in phase 5 compare.
"""
from __future__ import annotations

import json
import math
import re
import zlib
from collections import Counter
from pathlib import Path
from typing import Protocol

import numpy as np

from ..types import Chunk, Hit

TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
STOP = set("the a an and or of to in for on by with is are was were be been this that as at from it its "
           "our we us which these those such than other".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(len(self.tf))
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            f = np.array([tf.get(t, 0) for tf in self.tf], dtype=float)
            s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len / max(self.avg, 1e-9)))
        return s


class Embedder(Protocol):
    name: str
    def encode(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Dependency-free stand-in for tests and CPU-only smoke runs (not for real results)."""
    name = "hashing-512"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokenize(t)
            for a, b in zip(toks, toks[1:] + [""]):
                out[i, zlib.crc32(a.encode()) % self.dim] += 1.0  # stable across processes
                if b:
                    out[i, zlib.crc32(f"{a} {b}".encode()) % self.dim] += 0.5
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-9)


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", query_prefix: str = ""):
        from sentence_transformers import SentenceTransformer
        self.model, self.name, self.query_prefix = SentenceTransformer(model), model, query_prefix

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=32), dtype=np.float32)


class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder
        self.model, self.name = CrossEncoder(model), model

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.predict([(query, t) for t in texts])]


class Index:
    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None,
                 vectors: np.ndarray | None = None):
        self.chunks = chunks
        self.by_id = {c.id: c for c in chunks}
        self.bm25 = BM25([tokenize(f"{c.company} {c.section} {c.text}") for c in chunks])
        self.embedder = embedder
        if embedder is not None and vectors is None:
            vectors = embedder.encode([f"{c.company} {c.section}\n{c.text}" for c in chunks])
        self.vectors = vectors

    # ------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "chunks.jsonl").write_text("".join(json.dumps(c.to_dict()) + "\n" for c in self.chunks))
        if self.vectors is not None:
            np.save(path / "vectors.npy", self.vectors)
            (path / "embedder.txt").write_text(getattr(self.embedder, "name", ""))

    @classmethod
    def load(cls, path: str | Path, embedder: Embedder | None = None) -> "Index":
        path = Path(path)
        chunks = [Chunk(**json.loads(l)) for l in (path / "chunks.jsonl").read_text().splitlines() if l]
        vecs = None
        if embedder is not None and (path / "vectors.npy").exists():
            saved = (path / "embedder.txt").read_text().strip()
            if saved == embedder.name:
                vecs = np.load(path / "vectors.npy")
        return cls(chunks, embedder, vecs)


class Retriever:
    """mode: bm25 | dense | hybrid.  rerank: None or a CrossEncoderReranker."""

    def __init__(self, index: Index, mode: str = "hybrid", reranker=None, candidates: int = 30,
                 rrf_k: int = 60):
        if mode in ("dense", "hybrid") and index.vectors is None:
            raise ValueError(f"mode={mode} needs an embedder")
        self.index, self.mode, self.reranker, self.candidates, self.rrf_k = index, mode, reranker, candidates, rrf_k

    def _bm25(self, query: str) -> list[int]:
        s = self.index.bm25.scores(tokenize(query))
        return [int(i) for i in np.argsort(-s)[: self.candidates] if s[i] > 0]

    def _dense(self, query: str) -> list[int]:
        emb = self.index.embedder
        q = emb.encode([getattr(emb, "query_prefix", "") + query])[0]
        s = self.index.vectors @ q
        return [int(i) for i in np.argsort(-s)[: self.candidates]]

    def search(self, query: str, k: int = 5, company: str | None = None, year: int | None = None) -> list[Hit]:
        lists = []
        if self.mode in ("bm25", "hybrid"):
            lists.append(self._bm25(query))
        if self.mode in ("dense", "hybrid"):
            lists.append(self._dense(query))
        fused: dict[int, float] = {}
        for ranked in lists:
            for r, i in enumerate(ranked):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + r + 1)
        order = sorted(fused, key=fused.get, reverse=True)
        chunks = self.index.chunks
        if company:
            order = [i for i in order if chunks[i].company.upper() == company.upper()] or order
        if year:
            order = [i for i in order if chunks[i].year == int(year)] or order
        hits = [Hit(chunks[i], fused[i], self.mode) for i in order[: self.candidates]]
        if self.reranker is not None and hits:
            scores = self.reranker.score(query, [h.chunk.text for h in hits])
            hits = [Hit(h.chunk, s, "rerank") for h, s in sorted(zip(hits, scores), key=lambda x: -x[1])]
        return hits[:k]
