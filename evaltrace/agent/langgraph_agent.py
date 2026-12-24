"""The same agent, built as a LangGraph state graph with a self-check loop.

    START -> agent --(tool calls)--> tools -> agent
                  \\--(answer)-----> verify --(problems, revisions left)--> agent
                                           \\--(ok, or out of revisions)--> END

`verify` checks the draft answer before it leaves:
  1. it cites at least one passage, and every cited id was actually retrieved (pure code)
  2. if check_claims: the first `max_claims` claims are supported by the cited passages,
     judged by the same local model. This can be wrong: a false "unsupported" sends a
     correct answer back for revision, so compare check_claims=true vs false.
When a check fails, the agent gets specific feedback and another turn.

It uses the same LLM client, tools, prompt and Trace format as the plain agent
(`agent.py`), so the eval pack grades both identically and the benchmark compares
like with like: does the graph's self-check buy accuracy or faithfulness, and at
what latency cost?
"""
from __future__ import annotations

import json
import re
import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from ..retrieval.index import Retriever
from ..types import Step, Trace
from .agent import CITE_RE, SYSTEM_PROMPT, TOOLS, safe_calc

REFUSAL = re.compile(r"(cannot find|can't find|not (in|available in) the filings|do not contain|don't contain)", re.I)

CHECK_PROMPT = """Passages:
{passages}

Claim: {claim}

Is the claim supported by the passages (simple arithmetic on their numbers counts)?
Answer with JSON only: {{"supported": true}} or {{"supported": false}}"""


class State(TypedDict):
    messages: list[dict[str, Any]]
    trace: Trace
    draft: str
    revisions: int
    issues: list[str]


def _claims(answer: str) -> list[str]:
    text = re.sub(r"\[[^\]]+#[^\]]+\]", "", answer)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9$])", text.strip())
            if len(re.findall(r"[A-Za-z0-9]", s)) >= 8]


class LangGraphRagAgent:
    def __init__(self, llm, retriever: Retriever, max_steps: int = 6, k: int = 5,
                 max_revisions: int = 1, check_claims: bool = True, max_claims: int = 3,
                 max_passage_chars: int = 1500, system_prompt: str = SYSTEM_PROMPT):
        self.llm, self.retriever, self.max_steps, self.k = llm, retriever, max_steps, k
        self.max_revisions, self.check_claims, self.max_chars = max_revisions, check_claims, max_passage_chars
        self.max_claims = max_claims
        self.system_prompt = system_prompt  # cap judge calls per draft so verify can't blow the latency budget
        self.graph = self._build()

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(State)
        g.add_node("agent", self._agent)
        g.add_node("tools", self._tools)
        g.add_node("verify", self._verify)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", self._after_agent, {"tools": "tools", "verify": "verify", "end": END})
        g.add_edge("tools", "agent")
        g.add_conditional_edges("verify", self._after_verify, {"agent": "agent", "end": END})
        return g.compile()

    def _agent(self, s: State) -> dict[str, Any]:
        tr = s["trace"]
        reply = self.llm.chat(s["messages"], tools=TOOLS)
        tr.llm_calls += 1
        tr.input_tokens += reply.input_tokens
        tr.output_tokens += reply.output_tokens
        msgs = list(s["messages"])
        if reply.tool_calls and len(tr.steps) >= self.max_steps:
            tr.stopped = "max_steps"
            return {"messages": msgs, "draft": ""}
        if reply.tool_calls:
            msgs.append({"role": "assistant", "content": reply.content,
                         "tool_calls": [{"function": {"name": c.name, "arguments": c.args}} for c in reply.tool_calls],
                         "_pending": [(c.name, c.args) for c in reply.tool_calls]})
            return {"messages": msgs, "draft": ""}
        msgs.append({"role": "assistant", "content": reply.content})
        return {"messages": msgs, "draft": reply.content.strip()}

    def _after_agent(self, s: State) -> str:
        if s["draft"]:
            return "verify"
        return "end" if s["trace"].stopped == "max_steps" else "tools"

    def _tools(self, s: State) -> dict[str, Any]:
        tr = s["trace"]
        msgs = list(s["messages"])
        pending = msgs[-1].pop("_pending", [])
        for name, args in pending:
            step = Step(tool=name, args=args)
            tr.steps.append(step)
            t0 = time.perf_counter()
            try:
                if name == "search_docs":
                    hits = self.retriever.search(str(args.get("query", "")), k=min(int(args.get("k") or self.k), 10),
                                                 company=args.get("company"), year=args.get("year"))
                    step.result_ids = [h.chunk.id for h in hits]
                    blocks = []
                    for h in hits:
                        tr.contexts[h.chunk.id] = h.chunk.text
                        blocks.append(f'<document id="{h.chunk.id}">\n{h.chunk.company} {h.chunk.year} — '
                                      f"{h.chunk.section}\n{h.chunk.text[: self.max_chars]}\n</document>")
                    out = "\n".join(blocks) or "No passages found."
                elif name == "calculator":
                    step.result = safe_calc(str(args.get("expression", "")))
                    out = json.dumps({"result": round(step.result, 6)})
                else:
                    raise ValueError(f"unknown tool {name}")
            except Exception as e:  # noqa: BLE001
                step.error = f"{type(e).__name__}: {e}"
                out = f"Tool error: {step.error}"
            step.latency_s = time.perf_counter() - t0
            msgs.append({"role": "tool", "content": out})
        return {"messages": msgs}

    def _verify(self, s: State) -> dict[str, Any]:
        tr, draft = s["trace"], s["draft"]
        if REFUSAL.search(draft):
            return {"issues": []}  # declining is a valid final answer
        issues: list[str] = []
        cites = CITE_RE.findall(draft)
        if not cites:
            issues.append("The answer has no citations. Cite the passage id for every fact, e.g. [DOC#item7-004].")
        bad = [c for c in cites if c not in tr.contexts]
        if bad:
            issues.append(f"These cited ids were never retrieved: {', '.join(bad)}. Cite only ids from search results.")
        if self.check_claims and cites and not bad:
            passages = "\n\n".join(f"[{c}] {tr.contexts[c]}" for c in dict.fromkeys(cites))[:6000]
            calc = [f"{st.args.get('expression')} = {st.result}" for st in tr.steps
                    if st.tool == "calculator" and st.result is not None]
            if calc:
                passages += "\n\nCalculator results: " + "; ".join(calc)
            for claim in _claims(draft)[: self.max_claims]:  # the answer leads, so check the first claims
                raw = self.llm.complete(CHECK_PROMPT.format(passages=passages, claim=claim), json_mode=True)
                tr.llm_calls += 1
                m = re.search(r"\{.*\}", raw or "", re.S)
                try:
                    ok = bool(json.loads(m.group(0)).get("supported")) if m else False
                except ValueError:
                    ok = False
                if not ok:
                    issues.append(f'This claim is not supported by the passages you cited: "{claim}". '
                                  "Search again, correct it, or remove it.")
        update: dict[str, Any] = {"issues": issues}
        if issues and s["revisions"] < self.max_revisions and len(tr.steps) < self.max_steps:
            update["messages"] = s["messages"] + [{"role": "user", "content":
                                                   "Before you finalize, fix these problems:\n- " + "\n- ".join(issues)}]
            update["revisions"] = s["revisions"] + 1
            tr.revisions = update["revisions"]
        return update

    def _after_verify(self, s: State) -> str:
        # verify appended feedback only if another attempt is allowed
        return "agent" if s["issues"] and s["messages"][-1]["role"] == "user" else "end"

    # ------------------------------------------------------------------ run
    def run(self, question: str) -> Trace:
        t0 = time.perf_counter()
        trace = Trace(answer="", model=getattr(self.llm, "model", ""), framework="langgraph")
        state: State = {"messages": [{"role": "system", "content": self.system_prompt},
                                     {"role": "user", "content": f"Question: {question}"}],
                        "trace": trace, "draft": "", "revisions": 0, "issues": []}
        final = self.graph.invoke(state, {"recursion_limit": 4 * self.max_steps + 10})
        trace.answer = final["draft"] or ("I could not finish within the step limit."
                                          if trace.stopped == "max_steps" else "")
        trace.unresolved_issues = len(final.get("issues") or [])
        trace.citations = list(dict.fromkeys(CITE_RE.findall(trace.answer)))
        trace.latency_s = time.perf_counter() - t0
        return trace
