"""Datasets: a list of examples, each with inputs, an expected answer and tags for slicing."""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass
class Example:
    id: str
    inputs: dict[str, Any]
    expected: Any = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, row: dict[str, Any], index: int) -> "Example":
        row = dict(row)
        inputs = row.pop("inputs", None)
        expected = row.pop("expected", None)
        tags = row.pop("tags", []) or []
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",") if t.strip()]
        metadata = row.pop("metadata", {}) or {}
        ex_id = str(row.pop("id", f"ex-{index:05d}"))
        if inputs is None:  # flat rows: every remaining column is an input
            inputs = row
        else:
            metadata.update(row)
        return cls(id=ex_id, inputs=inputs, expected=expected, tags=list(tags), metadata=metadata)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "inputs": self.inputs, "expected": self.expected,
                "tags": self.tags, "metadata": self.metadata}


class Dataset:
    def __init__(self, examples: Iterable[Example], name: str = "dataset"):
        self.examples = list(examples)
        self.name = name
        ids = [e.id for e in self.examples]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Dataset '{name}' has duplicate example ids")

    def __len__(self) -> int:
        return len(self.examples)

    def __iter__(self):
        return iter(self.examples)

    @property
    def version(self) -> str:
        """Content hash, so results always say exactly which data they came from."""
        blob = json.dumps([e.to_dict() for e in self.examples], sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def filter(self, tags: list[str] | None = None, limit: int | None = None) -> "Dataset":
        exs = [e for e in self.examples if not tags or set(tags) & set(e.tags)]
        return Dataset(exs[:limit] if limit else exs, name=self.name)

    @classmethod
    def from_list(cls, rows: list[dict[str, Any]], name: str = "dataset") -> "Dataset":
        return cls((Example.from_dict(r, i) for i, r in enumerate(rows)), name=name)

    @classmethod
    def load(cls, path: str | Path) -> "Dataset":
        path = Path(path)
        if path.suffix == ".jsonl":
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        elif path.suffix == ".json":
            rows = json.loads(path.read_text())
        elif path.suffix == ".csv":
            with path.open(newline="") as f:
                rows = []
                for r in csv.DictReader(f):
                    expected = r.pop("expected", None)
                    rows.append({"id": r.pop("id", None) or None, "tags": r.pop("tags", ""),
                                 "inputs": r, "expected": expected})
                for r in rows:
                    if r["id"] is None:
                        r.pop("id")
        else:
            raise ValueError(f"Unsupported dataset format: {path.suffix}")
        return cls.from_list(rows, name=path.stem)
