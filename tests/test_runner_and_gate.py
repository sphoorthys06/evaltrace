import asyncio
import sys
import types

from evalkit import Dataset, Evaluator, EvalResult, LocalTracker, Response, build_scorer, gate
from evalkit.cli import main
from evalkit.trackers import WeaveTracker

DATA = Dataset.from_list([{"id": f"e{i}", "inputs": {"x": i}, "expected": str(i * 2),
                           "tags": ["even" if i % 2 == 0 else "odd"]} for i in range(40)], name="dbl")


def good(inputs):
    return Response(str(inputs["x"] * 2), cost_usd=0.001, input_tokens=10, output_tokens=2)


def bad(inputs):  # wrong on every odd input
    return str(inputs["x"] * 2 if inputs["x"] % 2 == 0 else -1)


def flaky(inputs):
    if inputs["x"] == 3:
        raise RuntimeError("boom")
    return str(inputs["x"] * 2)


async def async_target(inputs):
    await asyncio.sleep(0)
    return str(inputs["x"] * 2)


def run(target, **kw):
    return Evaluator("t", DATA, target, [build_scorer("exact_match")], retries=0, **kw).run()


def test_metrics_cost_and_slices():
    r = run(good)
    assert r.metrics["pass_rate"] == 1.0
    assert abs(r.metrics["cost_total_usd"] - 0.04) < 1e-9
    assert r.metrics["tokens_total"] == 480
    assert set(r.slices) == {"even", "odd"}


def test_errors_are_recorded_not_raised():
    r = run(flaky)
    assert r.metrics["error_rate"] == 1 / 40
    failed = r.failures()
    assert failed[0].example_id == "e3" and "boom" in failed[0].error


def test_async_target_and_trials():
    r = run(async_target, trials=3)
    assert r.metrics["n_records"] == 120 and r.metrics["pass^k"] == 1.0


def test_gate_detects_significant_regression(tmp_path):
    base, cand = run(good), run(bad)
    rep = gate(cand, base, max_drop=0.02)
    assert not rep.ok
    row = next(x for x in rep.rows if x["metric"] == "pass_rate")
    assert row["status"] == "regressed" and row["delta"] == -0.5
    assert gate(run(good), base).ok


def test_threshold_gate():
    rep = gate(run(bad), thresholds={"exact_match/correct": 0.9})
    assert not rep.ok


def test_local_tracker_roundtrip(tmp_path):
    t = LocalTracker(tmp_path)
    r = Evaluator("t", DATA, good, [build_scorer("exact_match")], trackers=[t]).run()
    loaded = EvalResult.load(t.paths["json"])
    assert loaded.metrics["pass_rate"] == r.metrics["pass_rate"]
    assert "# Eval: t" in t.paths["markdown"].read_text()


def test_weave_tracker_calls_evaluation_logger(monkeypatch):
    calls = {"examples": [], "summary": None}

    class FakeLogger:
        def __init__(self, **kw): calls["init"] = kw
        def log_example(self, inputs, output, scores): calls["examples"].append(scores)
        def log_summary(self, summary=None, auto_summarize=True): calls["summary"] = summary

    fake = types.SimpleNamespace(init=lambda p: calls.setdefault("project", p), EvaluationLogger=FakeLogger)
    monkeypatch.setitem(sys.modules, "weave", fake)
    Evaluator("t", DATA, good, [build_scorer("exact_match")], trackers=[WeaveTracker("me/proj")]).run()
    assert calls["project"] == "me/proj" and len(calls["examples"]) == 40
    assert calls["examples"][0]["exact_match.correct"] is True
    assert calls["summary"]["pass_rate"] == 1.0


def test_cli_end_to_end(tmp_path):
    (tmp_path / "m.py").write_text("def predict(i):\n    return i['q'].upper()\n")
    (tmp_path / "d.jsonl").write_text('{"inputs": {"q": "a"}, "expected": "A"}\n{"inputs": {"q": "b"}, "expected": "C"}\n')
    (tmp_path / "e.yaml").write_text(
        "name: cli\ndataset: d.jsonl\ntarget: m:predict\nscorers: [exact_match]\n"
        "gate:\n  thresholds: {exact_match/correct: 0.9}\n")
    assert main(["run", str(tmp_path / "e.yaml")]) == 1          # 50% < 90% -> gate fails
    assert main(["run", str(tmp_path / "e.yaml"), "--no-gate"]) == 0
    assert list((tmp_path / "eval_results").glob("cli_*.md"))
