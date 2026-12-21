"""Per-example records and the aggregated result of one eval run."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .stats import bootstrap_ci, mean, percentile


@dataclass
class Record:
    example_id: str
    trial: int
    inputs: dict[str, Any]
    expected: Any
    tags: list[str]
    output: Any = None
    error: str | None = None
    latency_s: float = 0.0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    scores: dict[str, dict[str, Any]] = field(default_factory=dict)
    passed: bool = False


@dataclass
class EvalResult:
    name: str
    run_id: str
    dataset: str
    dataset_version: str
    target: str
    records: list[Record]
    metrics: dict[str, Any] = field(default_factory=dict)
    slices: dict[str, dict[str, Any]] = field(default_factory=dict)
    primaries: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    started_at: float = field(default_factory=time.time)
    duration_s: float = 0.0
    extras: dict[str, Any] = field(default_factory=dict)

    # ---------------------------------------------------------- aggregation
    def compute(self, scorer_aggregates: dict[str, float]) -> None:
        recs = self.records
        m: dict[str, Any] = {"n_examples": len({r.example_id for r in recs}), "n_records": len(recs)}
        # mean of every numeric/bool metric each scorer emitted
        keys = sorted({f"{s}/{k}" for r in recs for s, d in r.scores.items() for k in d})
        for key in keys:
            s, k = key.split("/", 1)
            vals = [_num(r.scores.get(s, {}).get(k)) for r in recs if not r.scores.get(s, {}).get("na")]
            vals = [v for v in vals if v is not None]
            if vals:
                m[key] = mean(vals)
        for key in self.primaries:
            s_name, metric = key.split("/", 1)
            vals = [_num(r.scores.get(s_name, {}).get(metric)) or 0.0 for r in recs
                    if not r.scores.get(s_name, {}).get("na")]
            if vals:
                m[key] = mean(vals)
                lo, hi = bootstrap_ci(vals)
                m[f"{key}_ci"] = [lo, hi]
                m[f"{key}_n"] = len(vals)
        passed = [float(r.passed) for r in recs]
        m["pass_rate"] = mean(passed)
        m["pass_rate_ci"] = list(bootstrap_ci(passed))
        m["error_rate"] = mean([float(r.error is not None) for r in recs])
        lat = [r.latency_s for r in recs if r.error is None]
        m["latency_p50_s"] = percentile(lat, 0.5)
        m["latency_p95_s"] = percentile(lat, 0.95)
        m["cost_total_usd"] = sum(r.cost_usd for r in recs)
        m["cost_per_example_usd"] = m["cost_total_usd"] / max(len(recs), 1)
        m["tokens_total"] = sum(r.input_tokens + r.output_tokens for r in recs)
        ok = [r for r in recs if r.error is None and r.latency_s > 0]
        if ok and sum(r.output_tokens for r in ok):
            # end-to-end generated tokens per second of wall time per example (includes retrieval)
            m["output_tokens_per_s"] = sum(r.output_tokens for r in ok) / sum(r.latency_s for r in ok)
            m["output_tokens_mean"] = mean([float(r.output_tokens) for r in ok])
        # consistency across trials (only when trials > 1)
        by_ex: dict[str, list[bool]] = {}
        for r in recs:
            by_ex.setdefault(r.example_id, []).append(r.passed)
        if any(len(v) > 1 for v in by_ex.values()):
            m["pass@k"] = mean([float(any(v)) for v in by_ex.values()])
            m["pass^k"] = mean([float(all(v)) for v in by_ex.values()])  # passes every trial
        m.update(scorer_aggregates)
        self.metrics = m

        tags = sorted({t for r in recs for t in r.tags})
        self.slices = {}
        for t in tags:
            sub = [r for r in recs if t in r.tags]
            self.slices[t] = {"n": len(sub), "pass_rate": mean([float(r.passed) for r in sub]),
                              "error_rate": mean([float(r.error is not None) for r in sub])}

    # ---------------------------------------------------------- io
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "EvalResult":
        d = json.loads(Path(path).read_text())
        d["records"] = [Record(**r) for r in d["records"]]
        return cls(**d)

    def failures(self, limit: int | None = None) -> list[Record]:
        out = [r for r in self.records if not r.passed]
        return out[:limit] if limit else out


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    return None
