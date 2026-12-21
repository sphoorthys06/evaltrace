"""Faithfulness scorer wired to the deterministic fake judge, for offline runs and CI."""
from evalkit.packs.rag_agent import RagFaithfulness
from evalkit.scorers import register

from .llm.clients import RuleBasedLLM


@register("fake_faithfulness")
class FakeFaithfulness(RagFaithfulness):
    def __init__(self, **kw):
        kw.setdefault("label", "rag_faithfulness")
        super().__init__(judge_fn=RuleBasedLLM().complete, **kw)
