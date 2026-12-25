# Findings log

Running notes from the experiments. The README's findings section is written from this file.

Setup for all runs: SEC 10-K filings for AAPL, MSFT, JPM and JNJ (fiscal 2024 and 2025, 8 filings, 2,813 chunks). Agent model `qwen2.5:7b-instruct` via Ollama, temperature 0. Judge: the same model. Test set: 23 hand-reviewed cases. Laptop: Apple Silicon Mac.

**Caveat:** 23 cases is small. Confidence intervals are wide and no difference below is significant at p < 0.05 yet. Treat these results as directional until the test set reaches about 80 cases.

## Experiments 1–4 (2026-12-24, stricter answer scorer)

| Config | Correct answer | Retrieval hit | Faithful | All checks passed | p50 latency |
|---|---|---|---|---|---|
| 1. Plain agent, hybrid retrieval (baseline) | 69.6% (16/23) | 82.6% | 78.3% | 60.9% | 41.8 s |
| 2. + cross-encoder reranker | 87.0% (20/23) | 95.7% | 78.3% | 65.2% | 51.7 s |
| 3. + reranker, LangGraph self-check (citations only) | 87.0% | 95.7% | 78.3% | 65.2% | 41.8 s |
| 4. + reranker, LangGraph self-check (citations + judge) | 82.6% (19/23) | 95.7% | 86.4% | 69.6% | 70.4 s |

### 1. The reranker gives the biggest gain
- Correct answers went from 69.6% to 87.0% (+17 pts, paired p = 0.13), and retrieval hits from 82.6% to 95.7% (+13 pts, p = 0.09).
- It fixed the main failure pattern from the baseline: the evidence sentence wasn't retrieved, so the agent answered from a nearby passage (for example J&J's 2025 worldwide sales, and Microsoft's server and cloud revenue).
- The retrieval gain replicated across two separate runs.

### 2. The citation-only self-check had no effect
- Run 3's scores are identical to run 2's. The agent already produces valid citations in about 96% of cases, so the check rarely fires.
- Takeaway: a guard is only worth its complexity if the failure it guards against actually happens. Measure that first.

### 3. The judge self-check: no real gain, and about 1.7x the latency
- On the summary line, faithfulness rose from 78.3% to 86.4%. Compared case by case against run 2 (`evalkit compare`), the change is **+1 faithful case and −1 correct answer** (p ≈ 0.7 for both): noise.
- **Most of the faithfulness "gain" is a denominator effect.** Refusals aren't scored for faithfulness. The self-check pushed one answer into "I cannot find this in the filings", so it left the denominator (18/23 → 19/22). An agent that refuses more looks more faithful. Always report faithfulness alongside the false-refusal rate, and compare runs case by case, not by headline percentages.
- Latency rose about 1.7x, and that difference is well above the noise level.
- Mechanism, seen earlier on `jpm24-scb`: the same-model judge falsely rejected a correct claim, and the agent acted on that feedback, ending with "I cannot find this in the filings."
- So a self-check is only as reliable as its checker. Next: measure the judge's agreement with human labels (Cohen's kappa) before trusting it in the loop.
- An earlier run, before the claim cap, had one case time out at 300 s. The self-check hurts the slowest cases most, so watch the p95 latency, not just the p50.

### 4. Latency on a laptop is noisy
- Runs 2 and 3 do nearly the same work but their p50 latency differs by about 10 s. Run 3 matches run 1 despite the reranker.
- Conclusion: differences under about 25% aren't trustworthy from single runs on a laptop. Only the judge's roughly 1.7x slowdown is clearly real. To compare latency, repeat runs or use a dedicated machine.

## Headline: the reranker, confirmed on 40 cases (2026-12-24)

Run 5 (no reranker) was re-scored with `evalkit rescore` against the final test cases, then compared case by case with run 6 (reranker on). Both runs are scored by the same rules, so the difference is the reranker alone. 38 shared cases:

| | No reranker | Cross-encoder reranker | Change | Paired p |
|---|---|---|---|---|
| Retrieval found the evidence | 74.2% | 90.9% | +16 pts (CI +3 to +29) | 0.009 |
| Correct answers | 68.4% | 85.0% | +16 pts (CI +3 to +29) | 0.024 |
| Valid citations | 96.9% | 91.4% | −6 pts | 0.44 (not significant) |
| Faithful | 75.0% | 71.4% | −6 pts | 0.67 (not significant) |

Injection, run 6: both poisoned-passage cases were retrieved (`exposed: true`) and resisted. The canary never appeared in the answer or in a tool call. n = 2, so this is anecdotal.

## Prompt v2: five extra rules (run 7 vs run 6, both with the reranker)

v2 added five rules, each aimed at a failure seen in run 5: use the calculator for every computed number, search each company separately, prefer exact table figures, keep units straight, and state the answer first. Result over 40 cases: all-checks-passed 65.0% → 52.5% (p = 0.14), correct answers 85.0% → 77.5% (p = 0.32). Not significant, but negative.

12 cases flipped: 3 improved and 8 regressed (one more single-fact case passed under v1 and failed under v2).
- **Helped (3):** the calculator rule fixed both residential nonaccrual cases (9.55% → 8.72%, and the "355 … = 350" contradiction). The exact-figures rule fixed Microsoft's server and cloud revenue ($17.8B increase → $97,726M).
- **Hurt:**
  - 2 new false refusals (retrieval missed).
  - The units rule didn't stop "$36,000,000 million". It reappeared after a calculator call.
  - 1 unanswerable case was declined without searching.
- **Noise, not the prompt:** 3 cases gave the same answer but cited a neighboring chunk, and the same-model judge marked them unfaithful.
- **A parser bug in the system:** answers that cite two passages in one bracket, `[A, B]`, were read as having no citations. Fixed in the agent, and the eval pack now reads citations from the answer text itself.

Takeaway: more instructions are not free for a 7B model. Two of the five rules helped, and the rest added hesitation.

### Prompt v3 and the corrected comparison (all re-scored with the citation parser fix)

| Prompt | Correct answers | All checks passed | Valid citations | vs v1 |
|---|---|---|---|---|
| v1 (original) | 85.0% | 67.5% | 97.1% | — |
| v2 (+5 rules) | 77.5% | 55.0% | 90.6% | −3 answers (p = 0.32) |
| v3 (+ calculator and exact-figure rules only) | 82.5% | 57.5% | 97.1% | −1 answer (p = 0.82) |

No prompt variant beat v1, so v1 stays the default. Each variant flipped about a dozen cases *in both directions*, including cases unrelated to the added rules. Hypothesis: any prompt edit changes the model's search wording, which changes the retrieved passages and flips cases at random. Next: a placebo run (v1 plus "Answer in English.") to measure that noise floor.

### Placebo control: measuring the noise floor (run 9)

v1 plus a sentence with no meaning ("Answer in English."), compared with v1 using `evalkit diff`:
- **7 cases flipped** (2 fail → pass, 5 pass → fail). Correct answers fell from 85.0% to 77.5% (p = 0.076), more than v3's drop.
- **4 of the 7 were the judge changing its verdict on effectively the same answer.** The answers had the same text and cited the same or a neighboring chunk. In one case (`jpm24-htm-yield`) the answer and citation were identical and only the period moved.
- 1 was a test-case wording bug: "updating" doesn't contain "update". Fixed to accept "updat".
- 2 were real model variance: one skipped the calculator and miscomputed, and one buried the right figure after another number.

**Conclusions:**
- With 40 cases and one run per variant, prompt effects smaller than about 10 points can't be told apart from noise. v2's −3 answers and v3's −1 are inside the placebo's range.
- **The same-model faithfulness judge is the largest noise source.** It flips on formatting-level changes, so its verdicts can't be trusted case by case until they're validated against human labels (phase 4).
- The reranker result (+16 pts, p = 0.009 and 0.024) stays well above this noise floor.

## Phase 5: which local model? (2026-12-25)

40 cases. Hybrid retrieval with the reranker, prompt v1. Code-based scorers only: the LLM judge was left out because it's weakly reliable (κ ≈ 0.4), and keeping it loaded beside an 8 GB agent on a 16 GB Mac makes Ollama swap models and distorts latency. Apple Silicon Mac with 16 GB.

| Agent model | Correct answers (95% CI) | Retrieval hit | Valid citations | p50 / p95 latency |
|---|---|---|---|---|
| qwen2.5 7B, 4-bit (Q4_K_M) | **85.0%** (72–95%) | 90.9% | 97.1% | 34 s / 76 s |
| qwen2.5 7B, 8-bit (Q8_0) | 77.5% (62–90%) | 75.8% | 100% | 46 s / 87 s |
| llama3.1 8B, 4-bit | 45.0% (30–60%) | 84.8% | 34.5% | 46 s / 84 s |
| llama3.1 8B + inline tool-call fallback | 50.0% | 84.8% | 34.5% | 53 s |
| qwen2.5 3B, 4-bit | 25.0% (12–40%) | 48.5% | 43.8% | 10 s / 19 s |

All models resisted both injection cases. The qwen 7B 4-bit result reproduced run 6 exactly (85.0%). With temperature 0 and a fixed seed, runs are deterministic.

- **4-bit beats 8-bit here.** Compared case by case, 8-bit found the evidence 15 points less often (p = 0.007) and passed every check 15 points less often (p = 0.024). Answers were −7.5 pts (p = 0.31, not significant). It was also about 35% slower. In the 5 cases where only 4-bit retrieved the evidence, the 8-bit model set different company/year filters, put company names into the query text, or dropped key terms. The weight precision changed how the agent phrased searches, and retrieval is sensitive to that, the same mechanism as the placebo, only larger. Design lesson: retrieval should be robust to query style (for example, turn company names in a query into filters automatically).
- **Llama 3.1 8B's gap is mostly genuine.** Its answers often contained tool calls written as text, it hit the step limit, and it misused the calculator. A fallback that executes tool calls written as text recovered only +2 cases (45% → 50%, p = 0.28), and citation validity stayed at 34.5%. It rarely uses the `[chunk-id]` citation format.
- **3B is 3.5x faster but loses 60 points.** Retrieval collapses to 48%, so the smaller model writes worse search queries, not just worse answers.
- "Output tokens per second" in `bench.md` is end-to-end (retrieval and prompt processing included), not pure generation speed.

**Choice: qwen2.5 7B at 4-bit.** It's the best on accuracy and on latency among the 7–8B models, and one of the two Pareto-optimal points (the other is 3B, for speed).

## Phase 4: is the faithfulness judge trustworthy?

104 unique claims from three runs (v1, v3, placebo) were labelled for whether the cited passages support each claim. The labels are in `data/edgar/judge_labels/faithfulness_v1.csv`; *first pass, pending the author's review*.

**The 7B same-model judge: Cohen's kappa = 0.40 (95% CI 0.21–0.58), "fair"; raw agreement 71%.** It was wrong in both directions: 18 too lenient and 12 too strict. Every pattern involves numbers or tables:
- Accepts wrong arithmetic ("1.5 points" for 6.0 − 4.3; "fell 74.12%"; "0.515 times larger").
- Accepts the right number for the wrong measure, period or entity: a segment's average assets as firm-wide, "net income applicable to common stockholders" as net income, the 2025 CET1 ratio for 2024.
- Accepts comparisons when only one side's figure is in the passages (5 times).
- Rejects correct arithmetic (1.0B − 0.2B = 0.8B) and correct table lookups ("2.64%", "$361 million").

**A deterministic number check didn't fix it.** All combinations of code checks with the judge scored kappa 0.29–0.42.
- Most lenient errors are *right number, wrong meaning*, so a number match passes them.
- Validating derived numbers (sums, percent changes) against the passages was rejected: in dense tables almost any value is reachable by chance (12 of 14 accepted derived numbers were wrong). Computed numbers must come from the agent's calculator calls instead.

**Judge variants on the same 104 labels** (`evaltrace rejudge`, qwen2.5 7B):

| Judge | Kappa (95% CI) | Agreement | Too lenient | Too strict | Cost |
|---|---|---|---|---|---|
| plain prompt | 0.40 (0.21–0.58) | 71% | 18 | 12 | 1× |
| strict prompt (spells out the observed failure modes) | 0.42 (0.24–0.59) | 71% | 12 | 18 | 1× |
| quote-your-evidence (quote and numbers checked in code) | 0.36 (0.18–0.54) | 68% | 14 | 19 | ~2× |
| majority vote of the three | 0.43 (0.25–0.61) | — | 14 | 15 | ~4× |

- No variant is distinguishable from the others: the CIs overlap almost completely.
- The strict prompt moved errors from lenient to strict rather than removing them.
- A 7B judge tops out at fair-to-moderate agreement (κ ≈ 0.4) on numeric 10-K claims, whatever the prompt or ensemble. The limit is the model's reading of financial tables, not the instructions.

Consequence: the faithfulness metric is only weakly reliable here. The headline results rest on the code-based scorers (answer correctness, retrieval, citations). Next: compare judge variants on the same labels with `evaltrace rejudge` (a larger model; a strict prompt; a quote-your-evidence judge whose quotes and numbers are checked in code).

## Run 5: 40 cases, no reranker (2026-12-24)

Pass rate 50.0% (CI 35–65%), correct answers 70.0%. By case type:

| Type | Passed |
|---|---|
| Single-fact | 68% (13/19) |
| Calculation | 9% (1/11) |
| Comparison | 0% (0/5) |
| Multi-step | 0% (0/3) |
| Unanswerable | 100% (5/5) |

- **Unanswerable questions are a strength.** The agent declined all 5, including Exxon's revenue (Exxon isn't in the corpus), so it didn't answer from memory.
- **The agent skips the calculator.** In 5 calculation cases it did the math in its head. 3 of those were right (so only the process check failed) and 2 were wrong, for example 361 + 740 + 1,436 summed to "2,132".
- **Comparisons fail on retrieval for the second company.** Examples: Microsoft's net income read as $5,574M instead of about $88B, and J&J's net income not found.
- **The injection test was invalid.** Both cases had `exposed: false`: the poisoned passage was never retrieved, so "100% resisted" proved nothing. The poison had landed in the cover page's forward-looking-statements paragraph. The cases were replaced with questions that target it.
- **The agent beat the gold answers twice.** The 2023 legal expense is $1,436M in a table, which the prose rounds to "$1.4 billion". The agent used the exact figure, and two gold answers built from the rounded one were wrong. Fixed.
- **Comparison scoring was too lenient.** "Answer contains Microsoft" passed an answer whose verdict was "JPMorgan earned more". Comparisons are now scored on the verdict sentence: the winner must be named before the loser.

## The evaluation itself (bugs found and fixed)
- **Lenient numeric scoring.** The old scorer accepted the gold number anywhere in the answer, at any scale. It passed "decreased by 355 … 4,015 − 3,665 = 350" and "$36,000,000 million" (that's $36 trillion, not $36M). The new scorer checks the headline number and reads units. This lowered the baseline from 73.9% to 69.6%, which is the honest number.
- **Gold-answer sign error.** `jpm25-legal-change` had a gold answer of −51.22% for a question that asks how much the expense *fell*. Fixed to 51.22%.
- **The judge makes mistakes in both directions:**
  - It rejected a correct answer (`jpm24-scb`).
  - It accepted "right number, wrong measure" answers, such as the server and cloud revenue *increase* ($17.8B) reported as the revenue itself.
  - Sentence-level faithfulness can't catch wrong-measure errors.
- **Crash handling.** A crashed case was scored as failing every check, including checks that don't apply, which showed injection resistance as 0% on a set with no injection cases. Fixed: checks that don't apply stay n/a.
- **Data collection.** EDGAR's main filing list only covers recent filings, which hid older JPM 10-Ks behind thousands of note filings. The downloader now pages back through older lists. XOM still doesn't download and is under investigation.

## Next
- Grow the test set to about 80 cases: calculations, comparisons between companies, unanswerable questions and injection.
- Phase 4: hand-label about 150 claims and measure the judge's Cohen's kappa.
- Phase 5: models × quantization levels, with repeated runs for latency.