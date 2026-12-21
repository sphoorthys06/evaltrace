"""Shared data types. The Trace is the contract between any agent and the eval pack."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Chunk:
    id: str            # e.g. "ACME-2025-10K#item7-004"
    doc_id: str        # e.g. "ACME-2025-10K"
    company: str
    year: int | None
    section: str       # e.g. "Item 7. Management's Discussion and Analysis"
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Hit:
    chunk: Chunk
    score: float
    stage: str = "hybrid"  # bm25 | dense | hybrid | rerank


@dataclass
class Step:
    """One tool call the agent made."""
    tool: str
    args: dict[str, Any]
    result_ids: list[str] = field(default_factory=list)  # chunk ids a search returned
    result: Any = None                                    # tool output (text or number)
    error: str | None = None
    latency_s: float = 0.0


@dataclass
class Trace:
    """What every system under test returns. evalkit's rag_agent pack scores this shape."""
    answer: str
    citations: list[str] = field(default_factory=list)     # chunk ids cited in the answer
    steps: list[Step] = field(default_factory=list)
    contexts: dict[str, str] = field(default_factory=dict)  # chunk id -> text the agent saw
    model: str = ""
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    stopped: str = "answer"  # answer | max_steps | error
    framework: str = "plain"  # plain | langgraph
    revisions: int = 0        # langgraph: times the self-check sent the answer back
    unresolved_issues: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d
