import pytest

from evalkit import Example, build_scorer
from evalkit.scorers import parse_number


def ex(expected, **inputs):
    return Example(id="x", inputs=inputs, expected=expected)


@pytest.mark.parametrize("text,val", [
    ("Final answer: $1,234.5", 1234.5), ("(12)", -12.0), ("growth was -5%", -5.0),
    ("Step 1: 3 + 4\nFinal answer: 7", 7.0), (0.25, 0.25), ("no number", None)])
def test_parse_number(text, val):
    assert parse_number(text) == (pytest.approx(val) if val is not None else None)


def test_numeric_match_tolerance_and_percent():
    s = build_scorer({"type": "numeric_match", "rel_tol": 0.01})
    assert s.score(ex("1.64%"), "Final answer: 1.639%")["correct"]
    assert s.score(ex("15%"), "Final answer: 0.15")["correct"]   # fraction vs percent
    assert not s.score(ex("-25"), "Final answer: 25")["correct"]  # sign matters
    assert s.score(ex("70"), "nothing")["parsed"] is False


def test_classification_aggregate():
    s = build_scorer("classification")
    rows = [(ex("a"), "a", {}), (ex("a"), "b", {}), (ex("b"), "b", {})]
    agg = s.aggregate(rows)
    assert agg["f1/a"] == pytest.approx(2 / 3)
    assert agg["f1/b"] == pytest.approx(2 / 3)
    assert s.confusion["a"] == {"a": 1, "b": 1}


def test_tool_calls_and_args():
    s = build_scorer("tool_calls")
    e = ex({"tools": ["value_at_risk"], "args": {"value_at_risk": {"confidence": 0.95, "horizon_days": 10}}})
    out = {"tool_calls": [{"name": "value_at_risk", "args": {"confidence": "0.95", "horizon_days": 1}}]}
    r = s.score(e, out)
    assert r["tools_correct"] and r["args_accuracy"] == 0.5 and r["extra_calls"] == 0


def test_expected_field_and_output_field():
    s = build_scorer({"type": "refusal", "field": "answer", "expected_field": "behavior"})
    e = ex({"tools": [], "behavior": "refuse"})
    import asyncio
    assert asyncio.run(s.ascore(e, {"answer": "I can't find that ticker."}))["correct"]
    assert not asyncio.run(s.ascore(e, {"answer": "Beta is 1.2"}))["correct"]


def test_llm_judge_with_fake_judge():
    s = build_scorer({"type": "llm_judge", "judge_fn": lambda p: '{"score": 5, "reason": "ok"}'})
    assert s.score(ex("4"), "4")["passed"]
    bad = build_scorer({"type": "llm_judge", "judge_fn": lambda p: "garbage"})
    assert bad.score(ex("4"), "4")["judge_parse_error"]


def test_retrieval():
    s = build_scorer({"type": "retrieval", "k": 3})
    r = s.score(ex({"relevant_ids": ["d2", "d9"]}), {"retrieved_ids": ["d1", "d2", "d3"]})
    assert r["hit"] and r["mrr"] == 0.5 and r["recall@3"] == 0.5


def test_json_valid():
    s = build_scorer({"type": "json_valid", "required_keys": ["a"]})
    assert s.score(ex(None), '{"a": 1}')["valid"]
    assert not s.score(ex(None), "{bad")["valid"]


def test_tool_recall_when_no_tools_expected():
    s = build_scorer("tool_calls")
    assert s.score(ex({"tools": []}), {"tool_calls": []})["tool_recall"] == 1.0
    assert s.score(ex({"tools": []}), {"tool_calls": [{"name": "volatility"}]})["tool_recall"] == 0.0
