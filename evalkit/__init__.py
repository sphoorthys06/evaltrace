"""evalkit: one evaluation harness for every project — classifiers, LLM apps, RAG and agents."""
from .compare import GateReport, gate
from .dataset import Dataset, Example
from .results import EvalResult, Record
from .runner import Evaluator
from .scorers import SCORERS, Scorer, build_scorer, register
from .target import Response, load_target
from .trackers import LocalTracker, WandbTracker, WeaveTracker

__all__ = ["Dataset", "Example", "Evaluator", "EvalResult", "Record", "Scorer", "SCORERS", "register",
           "build_scorer", "Response", "load_target", "gate", "GateReport", "LocalTracker",
           "WeaveTracker", "WandbTracker"]
__version__ = "0.1.0"
