"""Human-readable Markdown report for one run (works as a GitHub PR comment / job summary)."""
from __future__ import annotations

import json
from typing import Any

from .results import EvalResult


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) < 1000 else f"{v:,.0f}"
    if isinstance(v, list) and len(v) == 2 and all(isinstance(x, float) for x in v):
        return f"[{v[0]:.3f}, {v[1]:.3f}]"
    return str(v)


def markdown_report(result: EvalResult, max_failures: int = 10) -> str:
    m = result.metrics
    lines = [f"# Eval: {result.name}", "",
             f"Run `{result.run_id}` · target `{result.target}` · dataset `{result.dataset}` "
             f"(version `{result.dataset_version}`) · {m.get('n_examples')} examples · "
             f"{result.duration_s:.1f}s", "",
             "## Headline", "", "| Metric | Value | 95% CI |", "|---|---|---|",
             f"| pass rate | {m['pass_rate']:.1%} | {_fmt(m['pass_rate_ci'])} |"]
    for key in result.primaries:
        if key in m:
            lines.append(f"| {key} | {m[key]:.1%} | {_fmt(m.get(key + '_ci', ''))} |")
    lines += ["", "## All metrics", "", "| Metric | Value |", "|---|---|"]
    for k, v in m.items():
        if k.endswith("_ci") or k.endswith("_n") or k in result.primaries:
            continue
        lines.append(f"| {k} | {_fmt(v)} |")
    if result.slices:
        lines += ["", "## By tag", "", "| Tag | n | Pass rate | Error rate |", "|---|---|---|---|"]
        for t, s in sorted(result.slices.items(), key=lambda kv: kv[1]["pass_rate"]):
            lines.append(f"| {t} | {s['n']} | {s['pass_rate']:.1%} | {s['error_rate']:.1%} |")
    fails = result.failures(max_failures)
    if fails:
        lines += ["", f"## Failures (first {len(fails)} of {len(result.failures())})", ""]
        for r in fails:
            out = r.error or json.dumps(r.output, default=str)
            lines += [f"**{r.example_id}** (trial {r.trial}, tags: {', '.join(r.tags) or '-'})",
                      f"- input: `{json.dumps(r.inputs, default=str)[:300]}`",
                      f"- expected: `{json.dumps(r.expected, default=str)[:300]}`",
                      f"- got: `{str(out)[:300]}`",
                      f"- scores: `{json.dumps(r.scores, default=str)[:300]}`", ""]
    return "\n".join(lines) + "\n"
