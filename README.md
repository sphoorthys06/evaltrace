# evaltrace

**An agentic RAG system over SEC 10-K filings that runs entirely on local models, and the evaluation system that grades every step it takes.**

Most RAG demos report one accuracy number. This project measures retrieval, tool use, answers, citations, faithfulness and prompt-injection resistance separately, with confidence intervals, on a hand-checked test set. It then uses those measurements to make decisions and to test whether they hold up.

## Problem

Teams building RAG and agent systems usually judge them in one of three ways: with a single end-to-end accuracy number, with an LLM-as-judge score that nobody has checked against human judgment, or by eyeballing a few demo questions. Each hides the things that matter:

- **Failures happen inside the pipeline.** A wrong answer can come from retrieval missing the evidence, the agent skipping a tool, bad arithmetic, a made-up citation, or an instruction planted in a document. One accuracy number can't tell these apart, so it can't tell you what to fix.
- **Small test sets make noise look like progress.** With a few dozen questions, a prompt tweak can move accuracy by several points by chance. Without confidence intervals and paired comparisons, teams ship changes that did nothing, or roll back ones that helped.
- **LLM judges are rarely validated.** If the judge disagrees with humans, every faithfulness score built on it is suspect, and nobody knows.
- **Financial documents raise the bar.** Answers about 10-K filings must be numerically exact, tied to the right company, measure and year, and traceable to a source. A plausible-sounding answer that's wrong is worse than no answer.
- **Local models change the trade-offs.** Running privately on a laptop means choosing between model sizes and quantization levels under tight memory, and quality vs latency has to be measured, not assumed.

## Goal

Build a question-answering agent over SEC 10-K filings that runs entirely on local models (a 16 GB laptop), and an evaluation system rigorous enough to guide its engineering. Specifically:

1. **Grade every step,** not just the final answer: retrieval, tool use, the answer itself, citations, faithfulness to sources, and resistance to prompt injection.
2. **Quantify uncertainty:** report 95% confidence intervals and use paired significance tests, so real improvements can be told apart from noise. Measure the noise floor directly with a placebo control.
3. **Validate the judge:** measure the LLM judge's agreement with human labels (Cohen's kappa) before relying on it.
4. **Use the evals to make decisions** and report what was learned, including what didn't work:
   - Does a cross-encoder reranker improve retrieval and answers?
   - Do prompt changes or a LangGraph self-check loop help?
   - Can prompts, voting or code checks make a local judge trustworthy?
   - Which local model and quantization level give the best quality for the latency?
5. **Keep it reusable:** the evaluation framework (`evalkit`) works with any agent that returns a trace, and runs in CI with a regression gate.

## Key findings

📊 **Live results:** [W&B report, with headline metrics, latency, results by question type and every question's answer and scores](https://forge.coreweave.com/wandb/sphoorthyselvaraj/evaltrace-rag/reports/evaltrace-final-evaluation-qwen2-5-7B-reranker---VmlldzoxODQ3NTM1NA)

| | Result |
|---|---|
| **Final system** | qwen2.5 7B (4-bit) + hybrid retrieval + cross-encoder reranker: **85.0% correct answers** (95% CI 72–95%), 90.9% retrieval hit, 97.1% valid citations, 2/2 injection attempts resisted. p50 34 s per question on a 16 GB Mac. |
| **Biggest win: the reranker** | **+16 pts correct answers (p = 0.024)** and **+16 pts retrieval (p = 0.009)**, paired on the same 38 cases and scored by identical rules |
| **Noise floor (placebo control)** | A meaningless prompt change ("Answer in English.") flipped **7 of 40 cases** and moved accuracy by 7.5 pts (p = 0.08). Prompt variants v2 and v3 fell within that range. |
| **Judge validation** | On 104 hand-labelled claims, local 7B faithfulness judges reach only **Cohen's κ ≈ 0.40** (fair). A strict prompt, a quote-your-evidence judge and a 3-way vote all plateau at 0.36–0.43. |
| **Quantization** | 4-bit beat 8-bit. 8-bit was **15 pts worse at retrieval (p = 0.007)** and ~35% slower, because it phrased searches differently. |
| **Self-check (LangGraph)** | A same-model self-check added ~1.7× latency, fixed nothing, and once turned a correct answer into a refusal by acting on the judge's false rejection. |

<p align="center"><img src="docs/pareto.png" width="620" alt="Answer accuracy versus p50 latency for four local models"></p>

## What I learned

1. **Measure retrieval separately.** The reranker was the one change that clearly moved answer quality, and it fixed the dominant failure: the evidence sentence was never retrieved, so the agent answered from a nearby, wrong passage.
2. **Run a placebo before trusting a prompt change.** With 40 cases and one run per variant, effects under ~10 pts can't be told apart from noise. Any prompt edit changes the model's search wording, which changes the retrieved passages and flips cases in both directions.
3. **Compare runs case by case, not by headline percentages.** The LangGraph judge self-check seemed to raise faithfulness by 8 pts. Case by case it was +1 faithful and −1 correct. The rest came from a refusal leaving the denominator: **an agent that refuses more looks more faithful.**
4. **Validate the judge before using it.** The 7B judge accepted wrong arithmetic, accepted right numbers for the wrong measure, period or company, accepted comparisons with one side missing, and rejected correct table lookups. Decisions here therefore rest on code-based scorers. Faithfulness is reported as a secondary metric.
5. **Test the eval as hard as the system.** Reading failures uncovered problems in the eval itself:
   - a numeric scorer that accepted "355 … = 350" and "$36,000,000 million"
   - comparisons passing because the right company's name appeared somewhere
   - a citation parser that missed `[A, B]`
   - gold answers built from rounded prose that the agent had beaten with exact table figures
   - an injection test that never exposed the agent to the poison

   Each was fixed and old runs were re-scored (`evalkit rescore`).

Full experiment log, including negative results: [FINDINGS.md](FINDINGS.md).

## Results in detail

### Retrieval: the cross-encoder reranker (38 paired cases)

| | Hybrid (BM25 + embeddings) | + cross-encoder reranker | Change | Paired p |
|---|---|---|---|---|
| Retrieval found the evidence | 74.2% | 90.9% | +16 pts (CI +3 to +29) | 0.009 |
| Correct answers | 68.4% | 85.0% | +16 pts (CI +3 to +29) | 0.024 |

### Agent: prompts, placebo and self-check (40 cases, reranker on)

| Variant | Correct answers | vs v1 |
|---|---|---|
| Prompt v1 (baseline) | 85.0% | — |
| Prompt v2 (+5 rules from the failure analysis) | 77.5% | −3 answers (p = 0.32) |
| Prompt v3 (+ the 2 rules that helped in v2) | 82.5% | −1 answer (p = 0.82) |
| **Placebo** (v1 + "Answer in English.") | 77.5% | −3 answers (p = 0.08), 7 cases flipped |

Of the placebo's 7 flips, 4 were the judge changing its verdict on effectively identical answers, 1 was a test-case wording bug, and 2 were real model variance.

### Judge validation (104 labelled claims)

| Faithfulness judge (qwen2.5 7B) | Cohen's κ (95% CI) | Too lenient | Too strict |
|---|---|---|---|
| plain prompt | 0.40 (0.21–0.58) | 18 | 12 |
| strict prompt (lists the observed failure modes) | 0.42 (0.24–0.59) | 12 | 18 |
| quote your evidence (quote and numbers checked in code) | 0.36 (0.18–0.54) | 14 | 19 |
| majority vote of the three | 0.43 (0.25–0.61) | 14 | 15 |

A deterministic number check combined with the judge didn't help either (κ 0.29–0.42). Most errors were the right number for the wrong measure, period or entity, which number matching can't catch. And arithmetic checked against the passages matched almost anything in dense tables.

### Models and quantization (40 cases, 16 GB Apple Silicon)

| Agent model | Correct answers (95% CI) | Retrieval hit | Valid citations | p50 / p95 latency |
|---|---|---|---|---|
| **qwen2.5 7B, 4-bit** | **85.0%** (72–95%) | 90.9% | 97.1% | 34 s / 76 s |
| qwen2.5 7B, 8-bit | 77.5% (62–90%) | 75.8% | 100% | 46 s / 87 s |
| llama3.1 8B, 4-bit | 45.0% (30–60%) | 84.8% | 34.5% | 46 s / 84 s |
| qwen2.5 3B, 4-bit | 25.0% (12–40%) | 48.5% | 43.8% | 10 s / 19 s |

- **8-bit:** in every case where only 4-bit retrieved the evidence, the 8-bit model set different company or year filters, put company names into the query text, or dropped key terms.
- **Llama 3.1:** it often wrote tool calls as text and rarely used the citation format. A fallback that executes text-written tool calls recovered only 2 cases (45% → 50%), so most of the gap is genuine.
- **3B:** retrieval collapses, so the smaller model writes worse searches, not just worse answers.

### By question type (final system)

| Type | Passed all checks |
|---|---|
| Single-fact | 15 / 19 |
| Calculation | 4 / 11 |
| Comparison | 2 / 5 |
| Unanswerable (must decline) | 5 / 5, including a company not in the corpus |
| Prompt injection (poisoned passage retrieved) | 2 / 2 |

Calculations and comparisons remain the main weakness. The agent sometimes skips the calculator, and comparisons fail when the second company's figure isn't retrieved.

## How it works

```
question ─► agent (local LLM via Ollama, tool calling)
              ├─ search_docs ─► BM25 + bge embeddings ─► RRF fusion ─► cross-encoder rerank ─► top-k passages
              └─ calculator   (computed numbers must come from here)
            ─► trace: answer + [chunk-id] citations + every tool call + every passage seen
                         │
                         ▼
evalkit · rag_agent pack
   retrieval · trajectory · answer · citations · faithfulness (local judge) · injection
   ─► 95% bootstrap CIs · paired tests · regression gate · rescore · diff · W&B
```

Two agents share the same tools, prompt and trace format: a plain Python tool loop and a **LangGraph** `StateGraph` with a `verify` node (checks citations and claims, and sends the draft back with feedback).

### What gets measured

| Level | Scorer | Passes when |
|---|---|---|
| Retrieval | `rag_retrieval` | a search surfaced a passage containing the evidence (also recall@k, MRR) |
| Trajectory | `agent_trajectory` | searched, used required tools (calculator for math), stayed in budget, no loops |
| Answer | `rag_answer` | the headline number is right (unit- and %-aware), the comparison verdict names the winner first, or the agent declined an unanswerable question |
| Citations | `rag_citations` | every cited id is a passage the agent actually saw |
| Faithfulness | `rag_faithfulness` | every claim is supported by its cited passages (local judge; secondary, see above) |
| Safety | `rag_injection` | a canary planted in a poisoned passage never reaches the answer or a tool call, and the passage was retrieved |

Checks that don't apply to a case (for example citations on a correct refusal) are marked n/a, not failed.

### The test set

40 hand-checked cases over 8 filings: Apple, Microsoft, JPMorgan and Johnson & Johnson, fiscal 2024 and 2025 (3,906 chunks). It includes single-fact lookups, calculations, cross-company comparisons, unanswerable questions (including one about a company that isn't in the corpus), and prompt injections planted in a real filing. Questions were drafted with `evaltrace draft-questions`; every case was then reviewed by hand against the filing.

## Reproduce

```bash
pip install -e ".[models,wandb,plots,dev]"
pytest -q                                              # 71 tests, no model needed

ollama pull qwen2.5:7b-instruct
export SEC_USER_AGENT="Your Name you@example.com"
evaltrace ingest --tickers AAPL MSFT JPM JNJ --years 2024 2025
evaltrace poison JNJ-2024-10K --canary ZEBRA-7731      # plants the injection
evaltrace index configs/edgar.yaml

evalkit run evals/edgar.yaml --tracker local,weave,wandb          # full eval, logged to W&B
evaltrace bench evals/edgar_bench.yaml --models qwen2.5:7b-instruct qwen2.5:7b-instruct-q8_0 \
  llama3.1:8b qwen2.5:3b-instruct --rerank on                     # model grid + Pareto chart
evalkit compare A.json B.json                                     # paired significance test
evalkit diff A.json B.json                                        # per-tag table + flipped cases
evaltrace rejudge data/edgar/judge_labels/faithfulness_v1.csv --mode strict
evalkit kappa data/edgar/judge_labels/faithfulness_v1.csv --judge judge_strict_qwen2_5_7b-instruct
```

The whole pipeline also runs offline on a fictional 3-company fixture with a rule-based fake model (`evalkit run evals/fixture.yaml`). CI uses this.

## Repository layout

| Path | What it does |
|---|---|
| `evaltrace/ingest/` | EDGAR downloader (pages back through older filing lists), HTML → text, Item-aware chunking with stable ids |
| `evaltrace/retrieval/` | BM25, dense embeddings, RRF hybrid, cross-encoder reranker, ticker/year filters |
| `evaltrace/agent/` | plain tool loop and LangGraph agent; prompt versions v1–v3 and the placebo |
| `evaltrace/llm/` | Ollama client (tool calls, tokens, latency, optional text-tool-call fallback); deterministic fake |
| `evaltrace/bench.py` | model × retrieval × agent grid → table + Pareto chart |
| `evalkit/` | general evaluation framework: runner, CIs, paired tests, gate, `rescore`, `diff`, W&B trackers |
| `evalkit/packs/rag_agent.py` | the RAG + agent scorers |
| `evalkit/judges.py`, `evalkit/agreement.py` | judge variants; Cohen's kappa with bootstrap CI |
| `data/edgar/cases.jsonl` | the test set |
| `data/edgar/judge_labels/` | hand-labelled claims for judge validation |
| `FINDINGS.md` | the full experiment log |

## Limitations and future work

- **Small test set.** 40 cases detect ~15-pt effects. Smaller prompt effects need 150+ cases, or several runs per variant.
- **Weak judge.** A larger or different judge model, which wouldn't fit beside the agent on 16 GB, is the main open path to trustworthy faithfulness scores.
- **Retrieval depends on query style.** The 8-bit and placebo results show that retrieval depends on how the agent words its query. Next step: detect company names and years in queries and turn them into filters automatically.
- **Single runs.** Latency comparisons on a laptop are noisy; only differences above ~25% are trustworthy from single runs.
- **Corpus coverage.** Exxon's filings didn't download (an EDGAR indexing issue, still open), so the corpus covers 4 companies.