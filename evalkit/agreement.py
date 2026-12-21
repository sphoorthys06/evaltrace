"""Does the LLM judge agree with a human? Cohen's kappa with a bootstrap CI.

Workflow:
  1. evaltrace label-sheet RESULT.json --n 150      -> labels.csv (judge verdict hidden? see below)
  2. Fill the `human` column with 1 (supported) / 0 (not) without looking at `judge`.
  3. evalkit kappa labels.csv                          -> agreement report

Rule of thumb (Landis & Koch): <0.2 slight, 0.2–0.4 fair, 0.4–0.6 moderate,
0.6–0.8 substantial, >0.8 almost perfect.
"""
from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path


def cohen_kappa(a: list, b: list) -> float:
    assert len(a) == len(b) and a, "need two equal, non-empty label lists"
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def kappa_ci(a: list, b: list, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    idx = range(len(a))
    vals = []
    for _ in range(n_boot):
        s = [rng.choice(idx) for _ in idx]
        aa, bb = [a[i] for i in s], [b[i] for i in s]
        if len(set(aa) | set(bb)) > 1:
            vals.append(cohen_kappa(aa, bb))
    vals.sort()
    return (vals[int(len(vals) * 0.025)], vals[int(len(vals) * 0.975) - 1]) if vals else (float("nan"),) * 2


def label(k: float) -> str:
    for cut, name in [(0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")]:
        if k < cut:
            return name
    return "almost perfect"


def agreement_report(path: str | Path, human_col: str = "human", judge_col: str = "judge") -> dict:
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if str(r.get(human_col, "")).strip() not in ("", "?")]
    h = [int(float(r[human_col])) for r in rows]
    j = [int(float(r[judge_col])) for r in rows]
    k = cohen_kappa(h, j)
    lo, hi = kappa_ci(h, j)
    tp = sum(x == 1 and y == 1 for x, y in zip(h, j))
    fp = sum(x == 0 and y == 1 for x, y in zip(h, j))  # judge says supported, human says no
    fn = sum(x == 1 and y == 0 for x, y in zip(h, j))
    tn = sum(x == 0 and y == 0 for x, y in zip(h, j))
    return {"n": len(h), "kappa": k, "kappa_ci": [lo, hi], "strength": label(k),
            "accuracy": (tp + tn) / len(h), "judge_too_lenient": fp, "judge_too_strict": fn,
            "confusion": {"both_supported": tp, "judge_yes_human_no": fp,
                          "judge_no_human_yes": fn, "both_unsupported": tn}}
