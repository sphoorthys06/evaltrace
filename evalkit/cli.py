"""evalkit command line.

  evalkit run CONFIG [--set run.limit=20] [--tracker local --tracker wandb] [--baseline PATH] [--save-baseline]
  evalkit compare BASELINE.json CANDIDATE.json [--max-drop 0.02]
  evalkit report RESULT.json
  evalkit rescore OLD_RESULT.json CONFIG [--keep rag_faithfulness]
  evalkit diff A.json B.json
  evalkit upload RESULT.json --project NAME
  evalkit kappa LABELS.csv
  evalkit scorers

`run` exits with code 1 when the gate fails, so it can block a merge in CI.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from .compare import gate
from .config import build_evaluator, load_config, resolve
from .report import markdown_report
from .results import EvalResult
from .scorers import SCORERS


def _summary_out(text: str) -> None:
    """Append to the GitHub Actions job summary when running in CI."""
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a") as f:
            f.write(text + "\n")


def cmd_run(a: argparse.Namespace) -> int:
    overrides = list(a.set or [])
    if a.tracker:
        overrides.append(f"trackers={a.tracker}")
    cfg = load_config(a.config, overrides)
    ev = build_evaluator(cfg)
    print(f"Running '{cfg['name']}' on {len(ev.dataset)} examples x {ev.trials} trial(s) "
          f"-> trackers: {', '.join(cfg['trackers'])}")
    result = ev.run()

    m = result.metrics
    print(f"\npass rate {m['pass_rate']:.1%}  (95% CI {m['pass_rate_ci'][0]:.1%}–{m['pass_rate_ci'][1]:.1%})"
          f"  errors {m['error_rate']:.1%}  p50 {m['latency_p50_s']:.3f}s  cost ${m['cost_total_usd']:.4f}")
    for key in result.primaries:
        print(f"  {key}: {m[key]:.1%}" if key in m else f"  {key}: n/a (no applicable cases)")
    for k, v in m.items():
        if "f1" in k and "/" in k and k.count("/") == 1:
            print(f"  {k}: {v:.3f}")
    for t in ev.trackers:
        for kind, p in getattr(t, "paths", {}).items():
            print(f"  {kind}: {p}")
        if getattr(t, "url", None):
            print(f"  wandb: {t.url}")

    g = cfg["gate"]
    baseline_path = a.baseline or g.get("baseline")
    baseline = None
    if baseline_path:
        bp = Path(baseline_path)
        if not bp.is_absolute():
            bp = Path(cfg["_base_dir"]) / bp
        if bp.exists():
            baseline = EvalResult.load(bp)
        else:
            print(f"(no baseline at {bp} yet; run with --save-baseline to create one)")
    report = gate(result, baseline, thresholds=g.get("thresholds"), max_drop=g.get("max_drop", 0.02),
                  alpha=g.get("alpha", 0.05))
    md = report.markdown()
    print("\n" + md)
    _summary_out(markdown_report(result, max_failures=5) + "\n" + md)

    if a.save_baseline:
        target = Path(baseline_path or "baseline.json")
        if not target.is_absolute():
            target = Path(cfg["_base_dir"]) / target
        target.parent.mkdir(parents=True, exist_ok=True)
        result.save(target)
        print(f"Saved baseline -> {target}")
    return 0 if report.ok or a.no_gate else 1


def cmd_compare(a: argparse.Namespace) -> int:
    base, cand = EvalResult.load(a.baseline), EvalResult.load(a.candidate)
    report = gate(cand, base, max_drop=a.max_drop)
    print(report.markdown())
    return 0 if report.ok else 1


def cmd_report(a: argparse.Namespace) -> int:
    print(markdown_report(EvalResult.load(a.result)))
    return 0


def cmd_rescore(a: argparse.Namespace) -> int:
    from .config import build_evaluator
    from .runner import rescore
    cfg = load_config(a.config, list(a.set or []) + ["trackers=[local]"])
    ev = build_evaluator(cfg)  # for the current dataset and scorers; the system is not run
    old = EvalResult.load(a.result)
    new = rescore(old, ev.dataset, ev.scorers, keep=a.keep or [])
    out = Path(a.result).with_name(Path(a.result).stem + "_rescored.json")
    new.save(out)
    m = new.metrics
    print(f"Rescored {old.run_id} on the current test set ({len(new.records)} cases) -> {out}")
    print(f"pass rate {m['pass_rate']:.1%}")
    for key in new.primaries:
        print(f"  {key}: {m[key]:.1%}" if key in m else f"  {key}: n/a")
    return 0


def cmd_diff(a: argparse.Namespace) -> int:
    """Per-tag pass counts side by side, then every case that flipped and what failed."""
    from collections import defaultdict
    A, B = EvalResult.load(a.a), EvalResult.load(a.b)
    ra = {r.example_id: r for r in A.records}
    rb = {r.example_id: r for r in B.records}
    shared = [i for i in ra if i in rb]
    tags = defaultdict(lambda: [0, 0, 0])
    for i in shared:
        for t in ra[i].tags:
            tags[t][0] += 1
            tags[t][1] += ra[i].passed
            tags[t][2] += rb[i].passed
    print(f"A = {A.name} ({A.run_id})   B = {B.name} ({B.run_id})   shared cases: {len(shared)}\n")
    print(f"{'tag':18} {'n':>3} {'A':>4} {'B':>4}")
    for t, (n, pa, pb) in sorted(tags.items()):
        print(f"{t:18} {n:>3} {pa:>4} {pb:>4}{'  <' if pb < pa else ('  >' if pb > pa else '')}")
    prim = {p.split("/")[0]: p.split("/")[1] for p in B.primaries}
    flips = [i for i in shared if ra[i].passed != rb[i].passed]
    up = sum(rb[i].passed for i in flips)
    print(f"\nflipped: {len(flips)}  (fail->pass {up}, pass->fail {len(flips) - up})")
    for i in flips:
        failed = [s for s, d in rb[i].scores.items() if s in prim and not d.get("na") and d.get(prim[s]) is False]
        fa = [s for s, d in ra[i].scores.items() if s in prim and not d.get("na") and d.get(prim[s]) is False]
        out_a = ra[i].output.get("answer", "") if isinstance(ra[i].output, dict) else str(ra[i].output or ra[i].error)
        out_b = rb[i].output.get("answer", "") if isinstance(rb[i].output, dict) else str(rb[i].output or rb[i].error)
        print(f"\n{i}: A {'PASS' if ra[i].passed else 'fail ' + str(fa)} -> B {'PASS' if rb[i].passed else 'fail ' + str(failed)}")
        print(f"  A: {out_a[:a.width]}")
        print(f"  B: {out_b[:a.width]}")
    return 0


def cmd_upload(a: argparse.Namespace) -> int:
    from .trackers import upload_result
    url = upload_result(a.result, a.project, a.entity, a.name)
    print(f"Uploaded {a.result} -> {url}")
    return 0


def cmd_kappa(a: argparse.Namespace) -> int:
    from .agreement import agreement_report
    r = agreement_report(a.labels_csv, a.human, a.judge)
    print(f"n={r['n']}  Cohen's kappa={r['kappa']:.3f} (95% CI {r['kappa_ci'][0]:.3f}–{r['kappa_ci'][1]:.3f}, "
          f"{r['strength']})  raw agreement={r['accuracy']:.1%}")
    print(f"judge too lenient (said supported, you said no): {r['judge_too_lenient']}")
    print(f"judge too strict  (said unsupported, you said yes): {r['judge_too_strict']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="evalkit")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("--set", action="append", help="override config, e.g. run.limit=20")
    r.add_argument("--tracker", type=lambda s: "[" + s + "]", help="comma list: local,weave,wandb")
    r.add_argument("--baseline")
    r.add_argument("--save-baseline", action="store_true")
    r.add_argument("--no-gate", action="store_true", help="always exit 0")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("compare")
    c.add_argument("baseline")
    c.add_argument("candidate")
    c.add_argument("--max-drop", type=float, default=0.02)
    c.set_defaults(fn=cmd_compare)
    rp = sub.add_parser("report")
    rp.add_argument("result")
    rp.set_defaults(fn=cmd_report)
    rs = sub.add_parser("rescore", help="re-score an old run's saved answers with the current cases/scorers")
    rs.add_argument("result")
    rs.add_argument("config")
    rs.add_argument("--keep", nargs="*", help="scorer names whose old scores to reuse, e.g. rag_faithfulness")
    rs.add_argument("--set", action="append")
    rs.set_defaults(fn=cmd_rescore)
    d = sub.add_parser("diff", help="per-tag results and flipped cases between two runs")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--width", type=int, default=160)
    d.set_defaults(fn=cmd_diff)
    u = sub.add_parser("upload", help="send a saved result to W&B as a run (no re-run)")
    u.add_argument("result")
    u.add_argument("--project", default=os.getenv("WANDB_PROJECT", "evalkit"))
    u.add_argument("--entity", default=os.getenv("WANDB_ENTITY"))
    u.add_argument("--name")
    u.set_defaults(fn=cmd_upload)
    k = sub.add_parser("kappa", help="agreement between human labels and the LLM judge")
    k.add_argument("labels_csv")
    k.add_argument("--human", default="human")
    k.add_argument("--judge", default="judge")
    k.set_defaults(fn=cmd_kappa)
    s = sub.add_parser("scorers")
    s.set_defaults(fn=lambda a: print("\n".join(sorted(SCORERS))) or 0)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
