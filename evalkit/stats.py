"""Small, dependency-free statistics for eval results.

With 50-500 test cases, a 2-point change is often noise. These helpers put error bars
on every metric and test whether a change between two runs is real.
"""
from __future__ import annotations

import math
import random
from typing import Sequence


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def percentile(xs: Sequence[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def bootstrap_ci(xs: Sequence[float], n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """95% percentile-bootstrap confidence interval of the mean."""
    if len(xs) < 2:
        m = mean(xs)
        return (m, m)
    rng = random.Random(seed)
    k = len(xs)
    means = sorted(sum(xs[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(n * alpha / 2)], means[int(n * (1 - alpha / 2)) - 1]


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 2000, seed: int = 0) -> dict[str, float]:
    """Compare run B against run A on the same examples.

    Returns the mean difference (b - a), its 95% CI, and a two-sided p-value for 'no difference'.
    """
    assert len(a) == len(b), "paired test needs the same examples in both runs"
    d = [y - x for x, y in zip(a, b)]
    delta = mean(d)
    if len(d) < 2 or all(v == 0 for v in d):
        return {"delta": delta, "ci_low": delta, "ci_high": delta, "p_value": 1.0}
    rng = random.Random(seed)
    k = len(d)
    boots = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    # p-value: how often the resampled difference lands on the other side of zero
    if delta >= 0:
        p = 2 * sum(v <= 0 for v in boots) / n
    else:
        p = 2 * sum(v >= 0 for v in boots) / n
    return {"delta": delta, "ci_low": boots[int(n * 0.025)], "ci_high": boots[int(n * 0.975) - 1],
            "p_value": min(1.0, p)}
