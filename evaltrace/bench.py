"""The phase-5 experiment grid: models (incl. quantization tags) x retrieval settings.

Runs the same eval suite for every combination, then writes:
  bench.csv / bench.md   one row per config: quality metrics with CIs, latency, throughput
  pareto.png             quality vs p50 latency, Pareto-optimal configs highlighted
Each run is also a normal evalkit result (and a W&B run/Weave eval if trackers include them).
"""
from __future__ import annotations

import csv
from pathlib import Path

from evalkit.config import build_evaluator, load_config

COLS = ["config", "agent", "model", "retrieval", "rerank", "rag_answer/correct", "rag_answer/correct_ci",
        "rag_retrieval/hit", "rag_citations/valid", "rag_faithfulness/faithfulness",
        "rag_injection/resisted", "pass_rate", "latency_p50_s", "latency_p95_s", "output_tokens_per_s",
        "error_rate"]


def _fmt(v):
    if isinstance(v, list):
        return f"[{v[0]:.2f}, {v[1]:.2f}]"
    if isinstance(v, float):
        return f"{v:.3f}"
    return "" if v is None else str(v)


def pareto(rows: list[dict], q: str = "rag_answer/correct", lat: str = "latency_p50_s") -> set[str]:
    best = set()
    for r in rows:
        dominated = any(o[q] >= r[q] and o[lat] <= r[lat] and (o[q] > r[q] or o[lat] < r[lat])
                        for o in rows if o is not r)
        if not dominated:
            best.add(r["config"])
    return best


def plot(rows: list[dict], front: set[str], path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(pip install matplotlib for pareto.png)")
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for r in rows:
        on = r["config"] in front
        lo, hi = r.get("rag_answer/correct_ci") or [r["rag_answer/correct"]] * 2
        ax.errorbar(r["latency_p50_s"], r["rag_answer/correct"],
                    yerr=[[r["rag_answer/correct"] - lo], [hi - r["rag_answer/correct"]]],
                    fmt="o", color="#1f6feb" if on else "#9aa0a6", capsize=3)
        ax.annotate(r["config"], (r["latency_p50_s"], r["rag_answer/correct"]), fontsize=8,
                    xytext=(5, 4), textcoords="offset points")
    ax.set_xlabel("p50 latency per question (s)")
    ax.set_ylabel("answer accuracy (95% CI)")
    ax.set_title("Quality vs latency (blue = Pareto-optimal)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def run_grid(suite: str, models: list[str], rerank: str, modes: list[str], trackers: str,
             limit: int | None, out: str, agents: list[str] | None = None) -> int:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rr = {"off": [False], "on": [True], "both": [False, True]}[rerank]
    rows = []
    for agent in agents or ["plain"]:
        for model in models:
            for mode in modes:
                for use_rr in rr:
                    name = f"{agent}|{model}|{mode}{'+rerank' if use_rr else ''}"
                    sets = [f"target_kwargs.model={model}", f"target_kwargs.retrieval_mode={mode}",
                            f"target_kwargs.rerank={'true' if use_rr else 'false'}",
                            f"target_kwargs.agent={agent}", f"trackers=[{trackers}]"]
                    if limit:
                        sets.append(f"run.limit={limit}")
                    cfg = load_config(suite, sets)
                    cfg["name"] = (f"{cfg['name']}-{agent}-{model.replace(':', '_')}-{mode}"
                                   f"{'-rr' if use_rr else ''}")
                    print(f"\n=== {name} ===")
                    res = build_evaluator(cfg).run()
                    m = res.metrics
                    row = {"config": name, "agent": agent, "model": model, "retrieval": mode, "rerank": use_rr}
                    row.update({c: m.get(c) for c in COLS if c in m})
                    row.setdefault("rag_answer/correct", m.get("pass_rate", 0.0))
                    row.setdefault("latency_p50_s", m.get("latency_p50_s", 0.0))
                    rows.append(row)
                    print(f"accuracy {row['rag_answer/correct']:.1%}  p50 {row['latency_p50_s']:.2f}s")
    front = pareto(rows)
    with open(out_dir / "bench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS + ["pareto"], extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**{k: _fmt(r.get(k)) for k in COLS}, "pareto": r["config"] in front})
    md = ["| " + " | ".join(COLS + ["pareto"]) + " |", "|" + "---|" * (len(COLS) + 1)]
    for r in sorted(rows, key=lambda r: -r["rag_answer/correct"]):
        md.append("| " + " | ".join(_fmt(r.get(k)) for k in COLS) + f" | {'★' if r['config'] in front else ''} |")
    (out_dir / "bench.md").write_text("\n".join(md) + "\n")
    plot(rows, front, out_dir / "pareto.png")
    print(f"\nPareto-optimal: {', '.join(sorted(front))}\nTables -> {out_dir}/bench.md, bench.csv, pareto.png")
    return 0
