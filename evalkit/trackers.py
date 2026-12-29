"""Where results go. All trackers share one interface: start -> log_record (per example) -> finish.

- LocalTracker: JSON results + Markdown report on disk. Always on; needs nothing.
- WeaveTracker: W&B Weave evaluation (per-example traces, side-by-side comparison in the Weave UI).
- WandbTracker: classic W&B run (summary metrics, per-example table, slices, confusion matrix),
  good for dashboards and for charting a metric across many runs/commits.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .dataset import Dataset, Example
from .report import markdown_report
from .results import EvalResult, Record


class Tracker:
    def start(self, result: EvalResult, dataset: Dataset) -> None: ...
    def log_record(self, record: Record, example: Example) -> None: ...
    def finish(self, result: EvalResult) -> None: ...


class LocalTracker(Tracker):
    def __init__(self, out_dir: str | Path = "eval_results"):
        self.out_dir = Path(out_dir)
        self.paths: dict[str, Path] = {}

    def finish(self, result: EvalResult) -> None:
        stem = f"{result.name}_{result.run_id}"
        self.paths["json"] = result.save(self.out_dir / f"{stem}.json")
        md = self.out_dir / f"{stem}.md"
        md.write_text(markdown_report(result))
        self.paths["markdown"] = md
        (self.out_dir / f"{result.name}_latest.json").write_text(self.paths["json"].read_text())


def _flat(metrics: dict[str, Any]) -> dict[str, float]:
    return {k: v for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


class WeaveTracker(Tracker):
    """Logs through weave.EvaluationLogger, so it works with any target (no weave.Model needed)."""

    def __init__(self, project: str, model_name: str | None = None, attributes: dict[str, Any] | None = None):
        self.project, self.model_name, self.attributes = project, model_name, attributes or {}
        self.logger = None
        self.url: str | None = None

    def start(self, result: EvalResult, dataset: Dataset) -> None:
        import weave
        from weave import EvaluationLogger
        weave.init(self.project)
        self.logger = EvaluationLogger(
            name=f"{result.name}-{result.run_id}",
            model=self.model_name or result.target.replace(":", "_").replace(".", "_"),
            dataset=f"{dataset.name}_{dataset.version}",
            eval_attributes={**self.attributes, "run_id": result.run_id,
                             "dataset_version": dataset.version, "target": result.target},
        )

    def log_record(self, record: Record, example: Example) -> None:
        if self.logger is None:
            return
        scores: dict[str, Any] = {"passed": record.passed, "latency_s": record.latency_s}
        for scorer, d in record.scores.items():
            for k, v in d.items():
                if isinstance(v, (int, float, bool)):
                    scores[f"{scorer}.{k}"] = v
        if record.error:
            scores["error"] = True
        self.logger.log_example(
            inputs={"id": example.id, "trial": record.trial, **example.inputs, "expected": example.expected},
            output=record.output if record.error is None else {"error": record.error},
            scores=scores,
        )

    def finish(self, result: EvalResult) -> None:
        if self.logger is None:
            return
        summary = _flat(result.metrics)
        summary.update({f"slice/{t}/pass_rate": s["pass_rate"] for t, s in result.slices.items()})
        self.logger.log_summary(summary)


class WandbTracker(Tracker):
    def __init__(self, project: str, entity: str | None = None, group: str | None = None,
                 job_type: str = "eval", tags: list[str] | None = None, max_table_rows: int = 5000):
        self.kw = dict(project=project, entity=entity, group=group, job_type=job_type, tags=tags)
        self.max_rows = max_table_rows
        self.run = None
        self.url: str | None = None

    def start(self, result: EvalResult, dataset: Dataset | None = None) -> None:
        import wandb
        self.run = wandb.init(name=f"{result.name}-{result.run_id}", reinit="finish_previous",
                              config={**result.config, "dataset": result.dataset,
                                      "dataset_version": result.dataset_version,
                                      "n_examples": len(dataset) if dataset is not None else
                                      len({r.example_id for r in result.records}),
                                      "target": result.target, "git_sha": os.getenv("GITHUB_SHA", "")},
                              **{k: v for k, v in self.kw.items() if v is not None})
        self.url = getattr(self.run, "url", None)

    @staticmethod
    def _charts(result: EvalResult, table) -> dict[str, Any]:
        """Charts W&B can draw from a single eval. An eval has one value per metric, not a
        series over training steps, so line charts stay empty; bars and histograms don't."""
        import wandb
        m = result.metrics
        rates = ["pass_rate", *result.primaries]
        ht = wandb.Table(columns=["metric", "value"])
        for k in rates:
            if isinstance(m.get(k), (int, float)):
                ht.add_data(k.split("/")[0] if "/" in k else k, float(m[k]))
        lt = wandb.Table(columns=["percentile", "seconds"])
        for k, label in (("latency_p50_s", "p50"), ("latency_p95_s", "p95")):
            if isinstance(m.get(k), (int, float)):
                lt.add_data(label, float(m[k]))
        return {
            "charts/headline_metrics": wandb.plot.bar(ht, "metric", "value", title="Headline metrics (share of cases)"),
            "charts/latency": wandb.plot.bar(lt, "percentile", "seconds", title="Latency per question (s)"),
            "charts/latency_histogram": wandb.plot.histogram(table, "latency_s", title="Latency per question (s)"),
        }

    def finish(self, result: EvalResult) -> None:
        import json

        import wandb
        if self.run is None:
            return
        self.run.summary.update(_flat(result.metrics))
        score_keys = sorted({f"{s}/{k}" for r in result.records for s, d in r.scores.items() for k in d})
        cols = ["example_id", "trial", "tags", "inputs", "expected", "output", "passed", "error",
                "latency_s", "cost_usd", *score_keys]
        table = wandb.Table(columns=cols)
        for r in result.records[: self.max_rows]:
            row = [r.example_id, r.trial, ",".join(r.tags), json.dumps(r.inputs, default=str)[:2000],
                   json.dumps(r.expected, default=str), json.dumps(r.output, default=str)[:2000],
                   r.passed, r.error, r.latency_s, r.cost_usd]
            for key in score_keys:
                s, k = key.split("/", 1)
                v = r.scores.get(s, {}).get(k)
                row.append(v if isinstance(v, (int, float, bool, str)) or v is None else str(v))
            table.add_data(*row)
        log: dict[str, Any] = {"predictions": table, **self._charts(result, table)}
        # also put each headline number in the run history, so W&B's auto panels show a value
        log.update({k: v for k, v in _flat(result.metrics).items() if not k.endswith("_n")})
        if result.slices:
            st = wandb.Table(columns=["tag", "n", "pass_rate", "error_rate"])
            for t, s in result.slices.items():
                st.add_data(t, s["n"], s["pass_rate"], s["error_rate"])
            log["slices"] = st
            log["charts/pass_rate_by_tag"] = wandb.plot.bar(st, "tag", "pass_rate", title="Pass rate by question type")
        for key, conf in result.extras.items():
            if key.endswith("/confusion"):
                labels = sorted(set(conf) | {p for row in conf.values() for p in row})
                ct = wandb.Table(columns=["actual", "predicted", "count"])
                for a in labels:
                    for p in labels:
                        ct.add_data(a, p, conf.get(a, {}).get(p, 0))
                log[key.replace("/", "_")] = ct
        self.run.log(log)
        self.run.finish()


def build_trackers(names: list[str], cfg: dict[str, Any], out_dir: str | Path) -> list[Tracker]:
    trackers: list[Tracker] = []
    wb = cfg.get("wandb", {}) or {}
    project = wb.get("project") or os.getenv("WANDB_PROJECT") or "evalkit"
    entity = wb.get("entity") or os.getenv("WANDB_ENTITY")
    for n in names:
        if n == "local":
            trackers.append(LocalTracker(out_dir))
        elif n == "weave":
            trackers.append(WeaveTracker(f"{entity}/{project}" if entity else project,
                                         model_name=wb.get("model_name"), attributes=wb.get("attributes")))
        elif n == "wandb":
            trackers.append(WandbTracker(project, entity=entity, group=wb.get("group"), tags=wb.get("tags")))
        else:
            raise ValueError(f"Unknown tracker '{n}' (use local, weave, wandb)")
    return trackers


def upload_result(path: str | Path, project: str, entity: str | None = None, name: str | None = None) -> str | None:
    """Send an eval that already ran (its saved JSON) to W&B as a new run. No re-run needed."""
    result = EvalResult.load(path)
    if name:
        result.name = name
    t = WandbTracker(project, entity=entity, tags=["uploaded"])
    t.start(result)
    t.finish(result)
    return t.url
