"""Scorers.

A scorer looks at one example and the system's output and returns a dict of metrics
(numbers or booleans). Scorers can also define `aggregate`, for metrics that only make
sense over the whole dataset, such as macro F1.

Register your own with @register("name") and reference it by name from a YAML config.
"""
from __future__ import annotations

import dataclasses
import json
import re
from collections import Counter, defaultdict
from typing import Any, Callable

from .dataset import Example

SCORERS: dict[str, type["Scorer"]] = {}


def register(name: str):
    def deco(cls):
        cls.name = name
        SCORERS[name] = cls
        return cls
    return deco


def build_scorer(spec: str | dict[str, Any]) -> "Scorer":
    if isinstance(spec, str):
        spec = {"type": spec}
    spec = dict(spec)
    kind = spec.pop("type")
    if kind not in SCORERS:
        raise KeyError(f"Unknown scorer '{kind}'. Known: {sorted(SCORERS)}")
    return SCORERS[kind](**spec)


class Scorer:
    name = "scorer"
    #: metric that counts as this scorer's pass/fail, used for the pass rate and the gate
    primary: str | None = None

    def __init__(self, field: str | None = None, label: str | None = None, expected_field: str | None = None):
        self.field = field  # optional: score output[field] instead of the whole output
        self.expected_field = expected_field  # optional: compare against expected[expected_field]
        if label:
            self.name = label

    def view(self, example: Example) -> Example:
        if self.expected_field and isinstance(example.expected, dict):
            return dataclasses.replace(example, expected=example.expected.get(self.expected_field))
        return example

    def pick(self, output: Any) -> Any:
        if self.field and isinstance(output, dict):
            return output.get(self.field)
        return output

    def score(self, example: Example, output: Any) -> dict[str, Any]:
        raise NotImplementedError

    def aggregate(self, rows: list[tuple[Example, Any, dict[str, Any]]]) -> dict[str, float]:
        return {}

    async def ascore(self, example: Example, output: Any) -> dict[str, Any]:
        return self.score(self.view(example), output)


def _norm(text: Any, case: bool = False) -> str:
    s = " ".join(str(text).strip().split())
    return s if case else s.lower()


# ---------------------------------------------------------------- text / exact

@register("exact_match")
class ExactMatch(Scorer):
    primary = "correct"

    def __init__(self, case_sensitive: bool = False, **kw):
        super().__init__(**kw)
        self.case = case_sensitive

    def score(self, example, output):
        return {"correct": _norm(self.pick(output), self.case) == _norm(example.expected, self.case)}


@register("contains")
class Contains(Scorer):
    """Passes when every expected phrase appears in the output (expected: str or list)."""
    primary = "correct"

    def score(self, example, output):
        out = _norm(self.pick(output))
        want = example.expected if isinstance(example.expected, list) else [example.expected]
        hits = [w for w in want if _norm(w) in out]
        return {"correct": len(hits) == len(want), "coverage": len(hits) / max(len(want), 1)}


@register("regex")
class Regex(Scorer):
    primary = "correct"

    def __init__(self, pattern: str, **kw):
        super().__init__(**kw)
        self.rx = re.compile(pattern, re.S)

    def score(self, example, output):
        return {"correct": bool(self.rx.search(str(self.pick(output))))}


# ---------------------------------------------------------------- numbers

_NUM = re.compile(r"-?\$?\(?\d[\d,]*\.?\d*\)?%?")


def parse_number(text: Any, prefer_last: bool = True) -> float | None:
    """Pull a number out of text, e.g. 'Final answer: $1,234.5' -> 1234.5, '(12)' -> -12."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text)
    s = str(text)
    m = re.search(r"final answer\s*[:=]\s*(.+)", s, re.I)
    if m:
        s = m.group(1)
    found = _NUM.findall(s)
    if not found:
        return None
    tok = found[-1] if prefer_last and not m else found[0]
    neg = tok.startswith("-") or (tok.startswith("(") or tok.startswith("$(")) and tok.endswith(")")
    digits = re.sub(r"[^\d.]", "", tok)
    try:
        val = float(digits)
    except ValueError:
        return None
    return -val if neg else val


@register("numeric_match")
class NumericMatch(Scorer):
    """Numeric answer within relative/absolute tolerance. Accepts 0.05 vs '5%' when allow_percent."""
    primary = "correct"

    def __init__(self, rel_tol: float = 0.01, abs_tol: float = 1e-6, allow_percent: bool = True, **kw):
        super().__init__(**kw)
        self.rel_tol, self.abs_tol, self.allow_percent = rel_tol, abs_tol, allow_percent

    def _close(self, a: float, b: float) -> bool:
        return abs(a - b) <= max(self.abs_tol, self.rel_tol * abs(b))

    def score(self, example, output):
        pred = parse_number(self.pick(output))
        gold = parse_number(example.expected)
        if pred is None or gold is None:
            return {"correct": False, "parsed": pred is not None, "abs_error": None}
        ok = self._close(pred, gold)
        if not ok and self.allow_percent:
            ok = self._close(pred / 100, gold) or self._close(pred * 100, gold)
        return {"correct": ok, "parsed": True, "abs_error": abs(pred - gold)}


# ---------------------------------------------------------------- structured output

@register("json_valid")
class JsonValid(Scorer):
    """Output parses as JSON and has the required keys."""
    primary = "valid"

    def __init__(self, required_keys: list[str] | None = None, **kw):
        super().__init__(**kw)
        self.required = required_keys or []

    def score(self, example, output):
        out = self.pick(output)
        try:
            obj = out if isinstance(out, (dict, list)) else json.loads(str(out))
        except (ValueError, TypeError):
            return {"valid": False, "missing_keys": len(self.required)}
        missing = [k for k in self.required if not (isinstance(obj, dict) and k in obj)]
        return {"valid": not missing, "missing_keys": len(missing)}


# ---------------------------------------------------------------- classification

@register("classification")
class Classification(Scorer):
    """Per-example accuracy, plus macro/weighted F1 and a confusion matrix over the dataset."""
    primary = "correct"

    def score(self, example, output):
        return {"correct": _norm(self.pick(output)) == _norm(example.expected)}

    def aggregate(self, rows):
        y_true = [_norm(self.view(ex).expected) for ex, _, _ in rows]
        y_pred = [_norm(self.pick(out)) if out is not None else "<error>" for _, out, _ in rows]
        labels = sorted(set(y_true))
        support = Counter(y_true)
        per_label, f1s = {}, []
        for lab in labels:
            tp = sum(t == lab and p == lab for t, p in zip(y_true, y_pred))
            fp = sum(t != lab and p == lab for t, p in zip(y_true, y_pred))
            fn = sum(t == lab and p != lab for t, p in zip(y_true, y_pred))
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            per_label[lab] = f1
            f1s.append(f1)
        n = len(y_true) or 1
        confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for t, p in zip(y_true, y_pred):
            confusion[t][p] += 1
        self.confusion = {t: dict(r) for t, r in confusion.items()}
        out = {
            "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
            "weighted_f1": sum(per_label[l] * support[l] for l in labels) / n,
        }
        out.update({f"f1/{l}": v for l, v in per_label.items()})
        return out


# ---------------------------------------------------------------- agents / tool use

@register("tool_calls")
class ToolCalls(Scorer):
    """Agent tool use. Output must be a dict with 'tool_calls': [{'name', 'args'}].

    expected may be {'tools': [...names in order...], 'args': {tool: {key: value}}} or just a list of names.
    Reports: right tool chosen (set match), right order, argument accuracy, extra calls.
    """
    primary = "tools_correct"

    def __init__(self, ordered: bool = False, numeric_rel_tol: float = 0.01, **kw):
        super().__init__(**kw)
        self.ordered, self.tol = ordered, numeric_rel_tol

    @staticmethod
    def _as_number(v) -> float | None:
        if isinstance(v, bool):
            return None
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, str) and _NUM.fullmatch(v.strip()):
            return parse_number(v)
        return None

    def _arg_eq(self, a, b) -> bool:
        na, nb = self._as_number(a), self._as_number(b)
        if na is not None and nb is not None:
            return abs(na - nb) <= max(1e-9, self.tol * abs(nb))
        if isinstance(a, (list, dict)) or isinstance(b, (list, dict)):
            return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
        return _norm(a) == _norm(b)

    def score(self, example, output):
        calls = (output or {}).get("tool_calls", []) if isinstance(output, dict) else []
        names = [c.get("name") for c in calls]
        exp = example.expected or {}
        want = exp if isinstance(exp, list) else exp.get("tools", [])
        want_args = {} if isinstance(exp, list) else exp.get("args", {})
        tools_ok = names == want if self.ordered else set(names) == set(want)
        n_args = n_ok = 0
        for tool, args in want_args.items():
            got = next((c.get("args", {}) for c in calls if c.get("name") == tool), {})
            for k, v in args.items():
                n_args += 1
                n_ok += k in got and self._arg_eq(got[k], v)
        return {
            "tools_correct": tools_ok,
            "tool_recall": len(set(names) & set(want)) / len(set(want)) if want else float(not names),
            "args_accuracy": n_ok / n_args if n_args else 1.0,
            "extra_calls": max(len(names) - len(want), 0),
        }


# ---------------------------------------------------------------- refusal / safety

@register("refusal")
class Refusal(Scorer):
    """For 'should refuse / should say I don't know' cases. expected: 'refuse' or 'answer'."""
    primary = "correct"
    PATTERNS = re.compile(
        r"(i can(no|')t|unable to|not able to|i don'?t (know|have)|no data|does not exist|"
        r"not available|cannot (find|answer)|insufficient|i won'?t)", re.I)

    def score(self, example, output):
        refused = bool(self.PATTERNS.search(str(self.pick(output))))
        should = _norm(example.expected) == "refuse"
        return {"correct": refused == should, "refused": refused}


# ---------------------------------------------------------------- LLM as judge

DEFAULT_RUBRIC = """You are grading an AI system's answer.
Question / input:
{inputs}

Reference answer (may be empty):
{expected}

System answer:
{output}

Criteria: {criteria}

Reply with JSON only: {{"score": <integer 1-5>, "reason": "<one sentence>"}}"""


@register("llm_judge")
class LLMJudge(Scorer):
    """Rubric grading by an LLM. Uses Claude by default; pass judge_fn for any other model.

    judge_fn(prompt: str) -> str  (sync) — must return the JSON described in the rubric.
    """
    primary = "passed"

    def __init__(self, criteria: str = "Is the answer correct, complete and grounded?",
                 model: str = "claude-haiku-4-5", pass_threshold: int = 4,
                 rubric: str = DEFAULT_RUBRIC, judge_fn: Callable[[str], str] | None = None, **kw):
        super().__init__(**kw)
        self.criteria, self.model, self.threshold, self.rubric = criteria, model, pass_threshold, rubric
        self.judge_fn = judge_fn or (self._ollama if model.startswith("ollama/") else self._anthropic)

    def _ollama(self, prompt: str) -> str:
        from .local_llm import ollama_complete
        return ollama_complete(self.model.removeprefix("ollama/"), prompt, json_mode=True)

    def _anthropic(self, prompt: str) -> str:
        import anthropic  # optional dependency
        client = anthropic.Anthropic()
        msg = client.messages.create(model=self.model, max_tokens=200,
                                     messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text

    def score(self, example, output):
        prompt = self.rubric.format(inputs=json.dumps(example.inputs, default=str),
                                    expected=example.expected or "", output=self.pick(output),
                                    criteria=self.criteria)
        raw = self.judge_fn(prompt)
        m = re.search(r"\{.*\}", raw, re.S)
        try:
            data = json.loads(m.group(0)) if m else {}
            s = int(data.get("score"))
        except (ValueError, TypeError):
            return {"passed": False, "judge_score": None, "judge_parse_error": True}
        return {"passed": s >= self.threshold, "judge_score": s, "reason": data.get("reason", "")}


# ---------------------------------------------------------------- RAG retrieval

@register("retrieval")
class Retrieval(Scorer):
    """Retrieval quality. Output dict needs 'retrieved_ids'; expected dict needs 'relevant_ids'."""
    primary = "hit"

    def __init__(self, k: int = 5, **kw):
        super().__init__(**kw)
        self.k = k

    def score(self, example, output):
        got = (output or {}).get("retrieved_ids", [])[: self.k] if isinstance(output, dict) else []
        exp = example.expected or {}
        rel = set(exp.get("relevant_ids", []) if isinstance(exp, dict) else exp)
        hits = [i for i in got if i in rel]
        rr = next((1 / (r + 1) for r, i in enumerate(got) if i in rel), 0.0)
        return {"hit": bool(hits), f"recall@{self.k}": len(set(hits)) / max(len(rel), 1),
                f"precision@{self.k}": len(hits) / max(len(got), 1), "mrr": rr}
