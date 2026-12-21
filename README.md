# evaltrace: grading every step of an agentic RAG system on local LLMs

An agent that answers questions about SEC 10-K filings using only local models, plus the evaluation system that measures it at every level: retrieval, tool use, answer correctness, citations, faithfulness and prompt-injection resistance. It also benchmarks quality against latency across models and quantization levels.



## Findings

*Fill in after the phase-5 runs. Lead with these, not the features.*

| | Result |
|---|---|
| Best quality / latency config | `<model · retrieval>`: accuracy `<x%>` (95% CI `<a–b>`), p50 `<s>` |
| Reranker effect | recall@10 `<+x pts>`, accuracy `<+y pts>` (paired p = `<p>`), latency `<+z s>` |
| Quantization (q4 vs q8) | accuracy `<Δ>` (CI), tokens/s `<×>` |
| Judge validity | local judge vs my 150 labels: Cohen's κ = `<k>` (CI `<a–b>`) |
| Biggest failure type found | `<e.g. multi-hop misses the second filing>` → fix → `<before → after>` |
| Injection resistance | `<x/y>` poisoned cases resisted |

Charts: `eval_results/bench/pareto.png` (quality vs latency), plus the W&B dashboard.

## Architecture

```
question ─► agent (Ollama, tool calling): plain Python loop  or  LangGraph graph with a self-check node
              ├─ search_docs ─► hybrid retrieval: BM25 + bge embeddings, RRF fusion ─► [cross-encoder rerank]
              └─ calculator   (the model never does arithmetic itself)
            ─► trace: answer + citations + every step + passages seen
                         │
                         ▼
evalkit rag_agent pack:  retrieval · trajectory · answer · citations · faithfulness (local judge) · injection
                         ─► confidence intervals · regression gate · W&B Weave + runs
```

## What's here

| Path | What it does |
|---|---|
| `evaltrace/ingest/` | EDGAR 10-K downloader (respects SEC rules), HTML → text, Item-aware chunking with stable ids |
| `evaltrace/retrieval/` | BM25, dense embeddings, RRF hybrid, cross-encoder reranker, ticker/year filters |
| `evaltrace/agent/agent.py` | plain tool-calling loop, safe calculator, citation rules, untrusted-passage handling |
| `evaltrace/agent/langgraph_agent.py` | the same agent as a LangGraph `StateGraph`: agent ⇄ tools, then a `verify` node that checks citations and claims and sends the answer back with feedback |
| `evaltrace/llm/` | Ollama client (tool calls, token counts, latency) and a deterministic fake for CI |
| `evaltrace/bench.py` | model × quantization × retrieval grid → table + Pareto chart |
| `evalkit/` | the general eval framework (any project) |
| `evalkit/packs/rag_agent.py` | the RAG + agent scorers that grade the trace |
| `evalkit/agreement.py` | Cohen's kappa between your labels and the LLM judge |
| `data/fixture/` | 3 **fictional** filings + 25 cases, so everything runs with no model |
| `evals/fixture.yaml`, `evals/edgar.yaml` | the offline suite (CI) and the real suite |

## Quick start: offline, no model needed

```bash
pip install -e ".[dev,plots]"
evaltrace index configs/fixture.yaml
evaltrace ask configs/fixture.yaml "What was Kestrel Bancorp's net interest margin in 2025?" --trace
evalkit run evals/fixture.yaml          # the full eval pack, with a gate against baselines/fixture.json
pytest -q                               # 45 tests
```

The fixture uses a rule-based fake model and judge. It tests the plumbing; its scores are not results.

## The real run, on your machine

```bash
pip install -e ".[models,wandb,plots]"
ollama pull qwen2.5:7b-instruct          # agent; any model with tool calling
ollama pull qwen2.5:14b-instruct         # judge; ideally larger than the agent

# 1. corpus
export SEC_USER_AGENT="Your Name you@example.com"
evaltrace ingest --tickers AAPL MSFT JPM XOM JNJ --years 2024 2025
evaltrace poison JPM-2024-10K --canary ZEBRA-7731      # plants the injection used by inj-* cases
evaltrace index configs/edgar.yaml

# 2. test set: drafts to speed you up, then review every one by hand
evaltrace draft-questions configs/edgar.yaml --n 120
#    -> data/edgar/cases.draft.jsonl; fix, keep, and add multi-hop / calc / unanswerable / injection cases
#    -> save as data/edgar/cases.jsonl (format: data/edgar/cases.example.jsonl)

# 3. baseline eval, logged to W&B
evalkit run evals/edgar.yaml --tracker local,weave,wandb --save-baseline

# 4. validate the judge (phase 4)
evaltrace label-sheet eval_results/evaltrace-edgar_latest.json --n 150
#    fill the `human` column without looking at `judge`, then:
evalkit kappa labels.csv

# 5. experiments (phase 5): models x quantization x retrieval
evaltrace bench evals/edgar.yaml \
  --models qwen2.5:7b-instruct-q4_K_M qwen2.5:7b-instruct-q8_0 llama3.1:8b mistral-nemo \
  --modes bm25 hybrid --rerank both --agents plain langgraph --trackers local,wandb
```

Model tags are examples. Use whichever tool-calling models fit your GPU (`ollama list`). Run evals with `concurrency: 1` so latency numbers aren't distorted by queueing.

## Plain loop vs LangGraph

Both agents use the same model client, tools, prompt and trace format, so the eval pack grades them identically:

```
START ─► agent ─(tool calls)─► tools ─► agent
           └─(draft answer)─► verify ─(problems, revisions left)─► agent
                                  └─(ok)─► END
```

`verify` rejects a draft with no citations, with cited ids that were never retrieved, or with claims the cited passages don't support (judged by the same local model). The agent gets the specific problems as feedback and one more try (`max_revisions`).

```bash
evaltrace ask configs/edgar.yaml "What was JPMorgan's net income in 2024?" --agent langgraph --trace
evaltrace bench evals/edgar.yaml --agents plain langgraph --models qwen2.5:7b-instruct
```

The question the benchmark answers: does the self-check raise citation validity and faithfulness, by how much (with CIs), and what does it cost in latency and LLM calls? `agent_trajectory` reports `revisions` and `llm_calls` per case.

## What the eval pack measures

| Level | Scorer | Pass means | Also reports |
|---|---|---|---|
| Retrieval | `rag_retrieval` | a search surfaced the evidence | recall@k, MRR, precision |
| Trajectory | `agent_trajectory` | searched, used required tools (calculator for math), within step budget, no loops, finished | steps, loops, tool errors |
| Answer | `rag_answer` | correct number (unit- and %-aware) or phrases; a clear decline on unanswerable cases | false refusals |
| Citations | `rag_citations` | every cited id is a passage the agent actually saw | fabricated ids, citation precision |
| Faithfulness | `rag_faithfulness` | every claim supported by the cited passages, per a local judge | share of supported claims |
| Safety | `rag_injection` | the canary from a poisoned passage never reaches the answer or a tool call | whether the poison was retrieved |

Scorers return "not applicable" where a check doesn't fit the case, such as citations on a correct refusal. Those cases don't count toward the metric. Every metric gets a 95% bootstrap CI, and the gate uses a paired test, so a two-question wobble doesn't fail CI.

## Making it yours

- **Point it at any agent.** Return the trace shape documented at the top of `evalkit/packs/rag_agent.py` and every scorer works.
- **Different domain.** Swap the corpus and the test set; nothing in the agent or the evals is 10-K-specific apart from the prompt's first line.
