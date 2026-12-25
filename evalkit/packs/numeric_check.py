"""Deterministic number verification for faithfulness judging.

A claim's numbers are supported if each one
  * appears in the passages (allowing units: "$1.0 billion" = "1,000" in a table in millions), or
  * equals a calculator result the agent produced.

Computed numbers must come from the calculator. Matching them against arithmetic on passage
numbers (allow_derived=True) was tested against human labels and rejected: dense tables make
almost any value reachable by chance, and code can't tell "fell 105%" from "105% larger".

Validated against human labels, a 7B judge got numbers wrong in both directions: it accepted
wrong arithmetic and rejected correct table lookups. Code is better at this part.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations
from typing import Iterable

SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "bn": 1e9, "trillion": 1e12}
NUM = re.compile(r"(?<![\w.])(\()?(-)?\s?(\$)?\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\)?"
                 r"\s*(%|percent\b|thousand\b|million\b|billion\b|bn\b|trillion\b)?", re.I)
DATE = re.compile(r"\b(jan(uary)?|feb(ruary)?|mar(ch)?|apr(il)?|may|june?|july?|aug(ust)?|sept?(ember)?|"
                  r"oct(ober)?|nov(ember)?|dec(ember)?)\.?\s+\d{1,2}(st|nd|rd|th)?(,?\s*\d{4})?", re.I)
NOISE = re.compile(r"\[[^\]]*#[^\]]*\]|\bitem\s+\d+[a-c]?\b|\b10-[kq]\b|\bq[1-4]\b|\bnote\s+\d+\b", re.I)


@dataclass
class Num:
    raw: float          # as written: 1,436 -> 1436 ; $1.0 billion -> 1.0
    mult: float         # 1e9 for "billion", else 1
    pct: bool
    decimals: int
    pos: int

    @property
    def abs(self) -> float:
        return self.raw * self.mult

    def tol(self, rel: float = 0.005) -> float:
        """Rounding tolerance of the number as written, in raw units."""
        return max(0.5 * 10 ** -self.decimals, rel * abs(self.raw), 1e-9)


def numbers(text: str, keep_years: bool = False) -> list[Num]:
    text = NOISE.sub(" ", DATE.sub(" ", text or ""))
    out = []
    for m in NUM.finditer(text):
        paren, minus, dollar, digits, unit = m.groups()
        unit = (unit or "").lower()
        raw = float(digits.replace(",", ""))
        dec = len(digits.split(".")[1]) if "." in digits else 0
        if not keep_years and not dollar and not unit and "," not in digits and dec == 0 and 1900 <= raw <= 2100:
            continue
        out.append(Num(raw=raw, mult=SCALE.get(unit, 1.0), pct=unit in ("%", "percent"), decimals=dec, pos=m.start()))
    return out


def _close(a: float, b: float, tol: float) -> bool:
    return abs(abs(a) - abs(b)) <= tol


def _direct(c: Num, p: Num) -> bool:
    if p.pct and not c.pct:
        return False
    if c.pct and not p.pct and p.mult != 1.0:
        return False
    t = c.tol()
    if _close(c.raw, p.raw, t) and c.mult == p.mult:
        return True
    # unit conversions: claim "$1.0 billion" vs table "1,000" (millions), or vice versa
    for u in (1e6, 1e9, 1e3, 1.0):
        if _close(c.abs, p.abs * (u if p.mult == 1.0 else 1.0), c.tol() * c.mult):
            return True
    return False


def _derived_values(ps: list[Num], window: int) -> Iterable[tuple[float, bool, float]]:
    """(value, is_percent, scale_of_inputs) for arithmetic on pairs of nearby passage numbers."""
    for a, b in combinations(ps, 2):
        if a.pct or b.pct:
            if a.pct and b.pct and abs(a.pos - b.pos) <= window:
                yield (a.raw - b.raw, False, 1.0)   # percentage-point change
            continue
        if abs(a.pos - b.pos) > window:
            continue
        x, y = a.abs, b.abs
        s = a.mult if a.mult == b.mult else 1.0
        yield ((x + y) / s, False, s)
        yield ((x - y) / s, False, s)
        for n, d in ((x, y), (y, x)):
            if d:
                yield (n / d, False, 1.0)                    # "2.05 times"
                yield ((n - d) / d * 100, True, 1.0)        # percent change / "105% larger"


def check_numbers(claim: str, passages: str, calc_results: Iterable[float] = (), window: int = 120,
                  allow_derived: bool = False) -> dict:
    """Return which numbers in the claim are supported, and how."""
    cs = numbers(claim)
    if not cs:
        return {"has_numbers": False, "all_supported": None, "unsupported": [], "how": []}
    ps = numbers(passages, keep_years=False)
    derived = None
    how, bad = [], []
    for c in cs:
        if any(_direct(c, p) for p in ps):
            how.append("stated")
            continue
        if any(_close(c.raw, r, c.tol()) or _close(c.abs, r, c.tol() * c.mult) for r in calc_results):
            how.append("calculator")
            continue
        if not allow_derived:
            bad.append(f"{c.raw:g}{'%' if c.pct else ''}")
            how.append("unsupported")
            continue
        if derived is None:
            derived = list(_derived_values(ps, window))
        hit = False
        for v, is_pct, scale in derived:
            if is_pct != c.pct:
                continue
            if _close(c.raw, v, c.tol()) or (c.mult != 1.0 and _close(c.abs, v * scale, c.tol() * c.mult)) \
                    or (c.mult != 1.0 and _close(c.abs, v * 1e6, c.tol() * c.mult)):
                hit = True
                break
        if hit:
            how.append("derived")
        else:
            bad.append(f"{c.raw:g}{'%' if c.pct else ''}")
            how.append("unsupported")
    return {"has_numbers": True, "all_supported": not bad, "unsupported": bad, "how": how}
