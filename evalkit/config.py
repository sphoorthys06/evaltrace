"""YAML config -> Evaluator. One config file per eval suite, checked into each project."""
from __future__ import annotations

import copy
import importlib
import sys
from pathlib import Path
from typing import Any

import yaml

from .dataset import Dataset
from .runner import Evaluator
from .scorers import build_scorer
from .target import load_target
from .trackers import build_trackers

DEFAULTS: dict[str, Any] = {
    "run": {"concurrency": 8, "timeout_s": 120, "retries": 1, "trials": 1, "limit": None, "tags": None},
    "trackers": ["local"],
    "output_dir": "eval_results",
    "gate": {"thresholds": {}, "max_drop": 0.02, "alpha": 0.05, "baseline": None},
}


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _set_path(cfg: dict, dotted: str, raw: str) -> None:
    *parents, leaf = dotted.split(".")
    node = cfg
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = yaml.safe_load(raw)


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict[str, Any]:
    path = Path(path)
    cfg = _merge(DEFAULTS, yaml.safe_load(path.read_text()) or {})
    for ov in overrides or []:
        k, _, v = ov.partition("=")
        _set_path(cfg, k.strip(), v)
    cfg["_base_dir"] = str(path.parent.resolve())
    for req in ("name", "dataset", "target", "scorers"):
        if req not in cfg:
            raise ValueError(f"Config {path} is missing '{req}'")
    return cfg


def resolve(cfg: dict[str, Any], key: str) -> Path:
    p = Path(cfg[key])
    return p if p.is_absolute() else Path(cfg["_base_dir"]) / p


def build_evaluator(cfg: dict[str, Any]) -> Evaluator:
    if cfg["_base_dir"] not in sys.path:
        sys.path.insert(0, cfg["_base_dir"])
    for mod in cfg.get("plugins", []) or []:  # modules that @register extra scorers
        importlib.import_module(mod)
    run = cfg["run"]
    ds = Dataset.load(resolve(cfg, "dataset")).filter(tags=run.get("tags"), limit=run.get("limit"))
    target = load_target(cfg["target"], cfg.get("target_kwargs"), base_dir=cfg["_base_dir"])
    scorers = [build_scorer(s) for s in cfg["scorers"]]
    out_dir = Path(cfg["output_dir"])
    if not out_dir.is_absolute():
        out_dir = Path(cfg["_base_dir"]) / out_dir
    trackers = build_trackers(cfg["trackers"], cfg, out_dir)
    public_cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return Evaluator(cfg["name"], ds, target, scorers, trackers=trackers,
                     concurrency=run["concurrency"], timeout_s=run["timeout_s"], retries=run["retries"],
                     trials=run["trials"], target_name=cfg["target"], config=public_cfg)
