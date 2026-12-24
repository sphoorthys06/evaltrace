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
