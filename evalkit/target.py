"""The system under test: any function or object that maps inputs -> output.

Return a plain value, or a Response when you also want cost, tokens or a trace recorded.
"""
from __future__ import annotations

import importlib
import inspect
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable


@dataclass
class Response:
    output: Any
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


TargetFn = Callable[[dict[str, Any]], Any | Awaitable[Any]]


def load_target(spec: str, kwargs: dict[str, Any] | None = None, base_dir: str | Path | None = None) -> TargetFn:
    """'package.module:attr' -> callable. Classes are instantiated with kwargs; their
    .predict / .__call__ is used. Functions get kwargs bound as extra keyword args."""
    if base_dir and str(base_dir) not in sys.path:
        sys.path.insert(0, str(base_dir))
    mod_name, _, attr = spec.partition(":")
    obj = getattr(importlib.import_module(mod_name), attr or "predict")
    kwargs = kwargs or {}
    if inspect.isclass(obj):
        inst = obj(**kwargs)
        return getattr(inst, "predict", None) or inst
    if kwargs:
        return lambda inputs: obj(inputs, **kwargs)
    return obj
