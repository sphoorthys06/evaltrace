"""Regression gate: compare a candidate run to a baseline and to fixed thresholds.

A metric fails the gate when
  * it is below its absolute threshold (e.g. accuracy must stay >= 0.85), or
  * it dropped by more than `max_drop` vs. the baseline AND the drop is statistically
    significant (paired bootstrap p < alpha), so noise on small sets doesn't block merges.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .results import EvalResult, _num
from .stats import paired_bootstrap

LOWER_IS_BETTER = ("latency", "steps", "loops", "tool_errors", "cost", "error_rate", "abs_error", "extra_calls", "tokens", "missing_keys")


def _per_example(result: EvalResult, key: str) -> dict[str, float]:
    """Metric value per example id, averaged over trials. key is 'scorer/metric' or 'pass_rate'."""
    acc: dict[str, list[float]] = {}
    for r in result.records:
        if key == "pass_rate":
            v = float(r.passed)
        else:
            s, k = key.split("/", 1)
            if r.scores.get(s, {}).get("na"):
                continue
            v = _num(r.scores.get(s, {}).get(k))
            if v is None:
                continue
        acc.setdefault(r.example_id, []).append(v)
    return {ex: sum(v) / len(v) for ex, v in acc.items()}


@dataclass
class GateReport:
    ok: bool
    rows: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def markdown(self) -> str:
        head = "✅ Eval gate passed" if self.ok else "❌ Eval gate FAILED"
        lines = [f"## {head}", "", "| Metric | Baseline | Candidate | Δ | 95% CI of Δ | p | Threshold | Status |",
                 "|---|---|---|---|---|---|---|---|"]
        for r in self.rows:
            f = lambda v: "–" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))  # noqa: E731
            ci = "–" if r.get("ci") is None else f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"
            lines.append(f"| {r['metric']} | {f(r.get('baseline'))} | {f(r['candidate'])} | "
                         f"{'–' if r.get('delta') is None else format(r['delta'], '+.4f')} | {ci} | "
                         f"{f(r.get('p_value'))} | {f(r.get('threshold'))} | {r['status']} |")
        lines += [""] + [f"- {n}" for n in self.notes]
        return "\n".join(lines) + "\n"


def gate(candidate: EvalResult, baseline: EvalResult | None = None,
         thresholds: dict[str, float] | None = None, max_drop: float = 0.02,
         alpha: float = 0.05, metrics: list[str] | None = None) -> GateReport:
    thresholds = thresholds or {}
    keys = list(dict.fromkeys((metrics or ["pass_rate", *candidate.primaries]) + list(thresholds)))
    report = GateReport(ok=True)
    if baseline and baseline.dataset_version != candidate.dataset_version:
        report.notes.append(f"Dataset changed ({baseline.dataset_version} → {candidate.dataset_version}); "
                            "baseline comparison uses only the shared example ids.")
    for key in keys:
        cand_val = candidate.metrics.get(key)
        row: dict[str, Any] = {"metric": key, "candidate": cand_val, "threshold": thresholds.get(key),
                               "status": "ok"}
        lower_better = any(t in key for t in LOWER_IS_BETTER)
        if key in thresholds and cand_val is not None:
            bad = cand_val > thresholds[key] if lower_better else cand_val < thresholds[key]
            if bad:
                row["status"] = "below threshold" if not lower_better else "above limit"
        per_example_metric = "/" in key or key == "pass_rate"
        if baseline is not None and per_example_metric:
            a, b = _per_example(baseline, key), _per_example(candidate, key)
            shared = sorted(set(a) & set(b))
            if shared:
                st = paired_bootstrap([a[i] for i in shared], [b[i] for i in shared])
                row.update(baseline=baseline.metrics.get(key), delta=st["delta"],
                           ci=(st["ci_low"], st["ci_high"]), p_value=st["p_value"])
                worse = st["delta"] > max_drop if lower_better else st["delta"] < -max_drop
                if worse and st["p_value"] < alpha and row["status"] == "ok":
                    row["status"] = "regressed"
                elif worse and row["status"] == "ok":
                    row["status"] = "drop (not significant)"
        elif baseline is not None:
            row["baseline"] = baseline.metrics.get(key)
            if row["baseline"] is not None and cand_val is not None:
                row["delta"] = cand_val - row["baseline"]
        if row["status"] in ("below threshold", "above limit", "regressed"):
            report.ok = False
        report.rows.append(row)
    return report
