"""Faithfulness judge variants, so judges can be compared on the same human labels.

  plain   the original prompt
  strict  spells out the failure modes found in the human labels: right number but wrong
          measure, wrong period or wrong entity; comparisons need both sides in the passages
  quote   the judge must copy the supporting text; code checks the quote is really in the
          passages and that the claim's numbers appear in it (or come from the calculator)

`evaltrace rejudge` runs any variant over a labelled CSV; `evalkit kappa` scores it.
"""
from __future__ import annotations

import json
import re
from typing import Callable, Iterable

from .packs.numeric_check import _direct, numbers

PLAIN = """You check whether a claim is supported by source passages.
Supported means the passages state it or it follows directly from them (simple arithmetic on
numbers in the passages counts). Anything not in the passages is unsupported.

Passages:
{passages}

Claim: {claim}

Answer with JSON only: {{"supported": true}} or {{"supported": false}}"""

STRICT = """You check whether a claim is supported by source passages from SEC 10-K filings.

The claim is supported only if ALL of these hold:
1. Every number in the claim appears in the passages for the SAME company, the SAME measure
   (e.g. "revenue", not "increase in revenue"; "net income", not "net income applicable to
   common stockholders") and the SAME period (year or date).
2. A computed number (difference, percent change, ratio) is arithmetically correct from such numbers.
3. A comparison ("X had higher ... than Y") is supported only if the passages contain the
   values for BOTH X and Y.
4. Tables appear as rows like "Label | 2025 | 2024 | 2023": read the row label and the column
   order from the header before matching a number.
Anything not in the passages is unsupported, even if it is true.

Passages:
{passages}

Claim: {claim}

Answer with JSON only: {{"supported": true}} or {{"supported": false}}"""

QUOTE = """You check whether a claim is supported by source passages from SEC 10-K filings.

Find the text in the passages that supports the claim: same company, same measure, same
period. For a comparison, you need text for both sides. Copy that text EXACTLY (a sentence or
a table row with its label). If nothing supports the claim, say so.

Passages:
{passages}

Claim: {claim}

Answer with JSON only: {{"supported": true, "evidence": "<exact text copied from the passages>"}}
or {{"supported": false, "evidence": ""}}"""

PROMPTS = {"plain": PLAIN, "strict": STRICT, "quote": QUOTE}


def _parse(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw or "", re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except ValueError:
        return {}


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9.%]+", " ", (s or "").lower()).strip()


def judge_claim(claim: str, passages: str, judge_fn: Callable[[str], str], mode: str = "plain",
                calc_results: Iterable[float] = ()) -> dict:
    """Verdict for one claim: {"supported": bool, ...details}."""
    out = _parse(judge_fn(PROMPTS[mode].format(passages=passages or "(none)", claim=claim)))
    ok = bool(out.get("supported"))
    if mode != "quote" or not ok:
        return {"supported": ok}
    ev = str(out.get("evidence", ""))
    # 1) the quote must really be in the passages (whitespace/punctuation-insensitive)
    if not ev or _squash(ev) not in _squash(passages):
        return {"supported": False, "reason": "evidence not found in passages"}
    # 2) every number in the claim must appear in the quote, or be a calculator result
    calc = list(calc_results)
    ev_nums = numbers(ev)
    for c in numbers(claim):
        if any(_direct(c, p) for p in ev_nums):
            continue
        if any(abs(abs(c.raw) - abs(r)) <= c.tol() or abs(abs(c.abs) - abs(r)) <= c.tol() * c.mult for r in calc):
            continue
        return {"supported": False, "reason": f"number {c.raw:g} not in the evidence"}
    return {"supported": True, "evidence": ev[:300]}
