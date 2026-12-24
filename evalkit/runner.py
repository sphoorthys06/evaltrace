"""Runs a target over a dataset concurrently, scores every output, and feeds trackers."""
from __future__ import annotations

import asyncio
import inspect
import time
import uuid
from typing import Any, Sequence

from .dataset import Dataset, Example
from .results import EvalResult, Record
from .scorers import Scorer
from .target import Response, TargetFn


class Evaluator:
    def __init__(self, name: str, dataset: Dataset, target: TargetFn, scorers: Sequence[Scorer],
                 trackers: Sequence[Any] = (), concurrency: int = 8, timeout_s: float = 120.0,
                 retries: int = 1, trials: int = 1, target_name: str | None = None,
                 config: dict[str, Any] | None = None):
        if not scorers:
            raise ValueError("At least one scorer is required")
        names = [s.name for s in scorers]
        if len(names) != len(set(names)):
            raise ValueError(f"Scorer names must be unique, got {names}; set label: on duplicates")
        self.name, self.dataset, self.target, self.scorers = name, dataset, target, list(scorers)
        self.trackers = list(trackers)
        self.concurrency, self.timeout_s, self.retries, self.trials = concurrency, timeout_s, retries, trials
        self.target_name = target_name or getattr(target, "__qualname__", repr(target))
        self.config = config or {}

    # ------------------------------------------------------------------ run
    def run(self) -> EvalResult:
        return asyncio.run(self.arun())

    async def arun(self) -> EvalResult:
        result = EvalResult(
            name=self.name, run_id=uuid.uuid4().hex[:8], dataset=self.dataset.name,
            dataset_version=self.dataset.version, target=self.target_name, records=[],
            primaries=[f"{s.name}/{s.primary}" for s in self.scorers if s.primary], config=self.config)
        for t in self.trackers:
            t.start(result, self.dataset)
        t0 = time.time()
        sem = asyncio.Semaphore(self.concurrency)
        jobs = [(ex, k) for ex in self.dataset for k in range(self.trials)]

        async def guarded(ex: Example, trial: int) -> Record:
            async with sem:
                return await self._one(ex, trial)

        examples = {e.id: e for e in self.dataset}
        for coro in asyncio.as_completed([guarded(ex, k) for ex, k in jobs]):
            rec = await coro
            result.records.append(rec)
            for t in self.trackers:
                t.log_record(rec, examples[rec.example_id])

        result.records.sort(key=lambda r: (r.example_id, r.trial))
        aggregates: dict[str, Any] = {}
        triples = [(examples[r.example_id], r.output, r.scores) for r in result.records]
        for s in self.scorers:
            for k, v in s.aggregate(triples).items():
                aggregates[f"{s.name}/{k}"] = v
            if hasattr(s, "confusion"):
                result.extras[f"{s.name}/confusion"] = s.confusion
        result.duration_s = time.time() - t0
        result.compute(aggregates)
        for t in self.trackers:
            t.finish(result)
        return result

    # ------------------------------------------------------------------ one example
    async def _call_target(self, inputs: dict[str, Any]) -> Any:
        if inspect.iscoroutinefunction(self.target) or inspect.iscoroutinefunction(
                getattr(self.target, "__call__", None)):
            return await asyncio.wait_for(self.target(inputs), self.timeout_s)
        return await asyncio.wait_for(asyncio.to_thread(self.target, inputs), self.timeout_s)

    async def _one(self, ex: Example, trial: int) -> Record:
        rec = Record(example_id=ex.id, trial=trial, inputs=ex.inputs, expected=ex.expected, tags=ex.tags)
        last_err = None
        for attempt in range(self.retries + 1):
            start = time.perf_counter()
            try:
                raw = await self._call_target(ex.inputs)
                rec.latency_s = time.perf_counter() - start
                if isinstance(raw, Response):
                    rec.output, rec.cost_usd = raw.output, raw.cost_usd
                    rec.input_tokens, rec.output_tokens = raw.input_tokens, raw.output_tokens
                else:
                    rec.output = raw
                last_err = None
                break
            except Exception as e:  # noqa: BLE001 - any target failure is a recorded error, not a crash
                last_err = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
                if attempt < self.retries:
                    await asyncio.sleep(min(2 ** attempt, 10))
        rec.error = last_err

        for s in self.scorers:
            if rec.error is not None:
                # A crash fails every check that applies to this case, but a check that doesn't
                # apply (e.g. injection on a non-injection case) stays "n/a".
                try:
                    probe = await s.ascore(ex, None)
                except Exception:  # noqa: BLE001
                    probe = {}
                if probe.get("na"):
                    rec.scores[s.name] = {"na": True}
                else:
                    rec.scores[s.name] = {s.primary: False, "target_error": True} if s.primary else {}
                continue
            try:
                rec.scores[s.name] = await s.ascore(ex, rec.output)
            except Exception as e:  # noqa: BLE001
                rec.scores[s.name] = {s.primary: False, "scorer_error": f"{type(e).__name__}: {e}"} \
                    if s.primary else {"scorer_error": str(e)}
        rec.passed = rec.error is None and all(
            bool(rec.scores[s.name].get(s.primary)) for s in self.scorers
            if s.primary and not rec.scores[s.name].get("na"))
        return rec


async def _rescore(result: EvalResult, dataset: Dataset, scorers: Sequence[Scorer], keep: Sequence[str]) -> EvalResult:
    examples = {e.id: e for e in dataset}
    recs = []
    for old in result.records:
        ex = examples.get(old.example_id)
        if ex is None:  # case removed from the test set since that run
            continue
        rec = Record(example_id=ex.id, trial=old.trial, inputs=ex.inputs, expected=ex.expected, tags=ex.tags,
                     output=old.output, error=old.error, latency_s=old.latency_s, cost_usd=old.cost_usd,
                     input_tokens=old.input_tokens, output_tokens=old.output_tokens)
        for s in scorers:
            if s.name in keep and s.name in old.scores:
                rec.scores[s.name] = old.scores[s.name]
                continue
            if rec.error is not None:
                probe = await s.ascore(ex, None)
                rec.scores[s.name] = {"na": True} if probe.get("na") else ({s.primary: False} if s.primary else {})
                continue
            try:
                rec.scores[s.name] = await s.ascore(ex, rec.output)
            except Exception as e:  # noqa: BLE001
                rec.scores[s.name] = {s.primary: False, "scorer_error": f"{type(e).__name__}: {e}"} if s.primary else {}
        rec.passed = rec.error is None and all(
            bool(rec.scores[s.name].get(s.primary)) for s in scorers if s.primary and not rec.scores[s.name].get("na"))
        recs.append(rec)
    new = EvalResult(name=f"{result.name}-rescored", run_id=f"{result.run_id}r", dataset=dataset.name,
                     dataset_version=dataset.version, target=result.target, records=recs,
                     primaries=[f"{s.name}/{s.primary}" for s in scorers if s.primary],
                     config={**result.config, "rescored_from": result.run_id, "kept_scores": list(keep)},
                     duration_s=result.duration_s)
    triples = [(examples[r.example_id], r.output, r.scores) for r in recs]
    aggs: dict[str, Any] = {}
    for s in scorers:
        for k, v in s.aggregate(triples).items():
            aggs[f"{s.name}/{k}"] = v
    new.compute(aggs)
    return new


def rescore(result: EvalResult, dataset: Dataset, scorers: Sequence[Scorer], keep: Sequence[str] = ()) -> EvalResult:
    """Score an earlier run's saved outputs with the current test cases and scorers, without
    re-running the system. Use it after fixing gold answers or a scorer, so that old and new
    runs are compared under the same rules. `keep` reuses old scores (e.g. an expensive judge)."""
    return asyncio.run(_rescore(result, dataset, scorers, keep))
