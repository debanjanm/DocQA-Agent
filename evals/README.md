# evals

Offline batch evals. Dev tools, run on demand (not by pytest, not by the backend).
Dependency rule: `evals` imports `ai` and `etl`; nothing imports `evals`
(checked in `tests/evals/`).

## `retrieval.py` — Docugami sec-10-q

20 quarterly-report PDFs (AAPL, AMZN, INTC, MSFT, NVDA; 2022 Q3 to 2023 Q3) and 195
human-reviewed questions, MIT licensed. No LLM, no API key.

```bash
scripts/run_eval.sh fetch                                         # data/raw/docugami/
scripts/run_etl.sh transform --src data/raw/docugami --kb sec-10q-eval
scripts/run_etl.sh load --kb sec-10q-eval
scripts/run_eval.sh run [--k 10]                                  # report: data/raw/docugami/report.json
```

**Ground truth.** The files named on each answer's `SOURCE(S):` line (193 of 195 questions
have one; the other 2 are skipped).

**Metrics**, over passage ranks from `search(k)`:
- `recall@k`: an expected file shows up in the first k passages
- `mrr`: 1 / rank of the first expected-file passage
- `all_covered@k`: every expected file shows up in the first k passages (multi-doc questions)

Also broken down by question type and table vs text. Misses are listed in the report.

**Limits.** File-level, not passage-level (the dataset has no chunk ids). PDF path only. A hit
means the right file, not that the passage holds the answer. Answer text is unused here; see
`answers.py` below for the LLM-judged answer eval.

### `--agent`: Instant vs Deep on the real agent

```bash
scripts/run_eval.sh run --agent [--sample 30] [--modes instant,deep] [--type "Multi-Doc RAG"]
```

Runs `make_kb_agent` on an evenly spaced sample of one question type and records every `search()` the
agent makes (the module's `search` is wrapped during the run; `ai/` is not changed). Needs
`OPENROUTER_API_KEY` in the environment (or in `.env`, which the script reads but never writes) and
costs tokens: about `--sample` x number of modes model runs. Report: `data/raw/docugami/agent_report.json`.

- `avg_searches`: searches per question (does Deep search more than Instant?)
- `retrieved_all`: every expected file appeared in some search's results
- `cited_all` / `cited_any`: every / at least one expected file is in the answer's **Sources** footer
- `errors`: questions where the agent call failed (counted as misses, run continues)

Not measured here: whether the answer text is correct. `answers.py` does that.

## `ablation.py` — which retrieval strategy, and does reranking pay?

```bash
scripts/run_eval.sh ablation [--k 10] [--configs dense,bm25,hybrid,hybrid+rerank]
```

Runs the retrieval eval once per configuration on the same questions and index:

- `dense`: FAISS only. `bm25`: keyword only. `hybrid`: both, merged with Reciprocal Rank Fusion
  (what the app uses). `hybrid+rerank`: the fused top 30 re-scored by a local cross-encoder.
- Columns: recall@{1,3,5,10}, MRR, all-covered@10 on multi-doc questions, ms per query.

Report: `data/raw/docugami/ablation.json` and `ablation.md` (paste into the README with the date).

## `answers.py` — answer quality, citations and cost (LLM judge)

```bash
scripts/run_eval.sh answers run [--sample 20] [--modes instant,deep] [--type all]
```

Runs the real agent on an evenly spaced, reproducible sample (same questions for every mode), with a
trace per question, then scores each answer (`answer_metrics.py`):

1. Split the answer (minus its Sources footer) into claims: sentences and bullet items, without
   follow-up questions or fragments under 4 words.
2. For each claim, the judge (`judge.py`, `EVAL_JUDGE_MODEL`, temperature 0, structured output) sees
   the passages the claim cites, or every retrieved passage if it cites none or only invalid numbers,
   and returns `yes / partial / no` plus which cited passages support it on their own.
3. One more judge call compares the whole answer with the dataset's reference answer.

| metric | definition |
|---|---|
| `correctness` | judge vs reference answer: correct 1, partial 0.5, incorrect 0 |
| `faithfulness` | mean claim support (yes 1, partial 0.5, no 0) |
| `citation_precision` | supporting (claim, citation) pairs / all (claim, citation) pairs |
| `citation_recall` | claims with ≥1 supporting citation / claims |
| `citation_coverage` | claims with any `[n]` / claims (no judge) |
| `citation_validity` | cited numbers that were retrieved this turn / cited numbers (no judge) |
| `source_precision` / `source_recall` | cited files vs expected files (no judge) |
| `p50_ms`, `p95_ms`, `avg_searches`, `avg_*_tokens`, `avg_cost_usd` | from the traces |

Citation precision/recall follow the ALCE idea (Gao et al., 2023) at claim level. Costs tokens for
the agent and the judge: about `sample x modes x (1 + claims per answer + 1)` calls. The report
records the judge's own cost. Reports: `answer_report.json` (every answer and judged claim) and
`answer_report.md`.

### Trusting the judge: `calibration.py`

```bash
scripts/run_eval.sh answers export-labels --n 50     # -> data/raw/docugami/judge_labels.csv
# fill the `human` column with yes / partial / no
scripts/run_eval.sh answers calibrate                # -> judge_calibration.json
```

Reports raw agreement, Cohen's kappa and a judge-by-human confusion matrix. Publish the kappa with
the judge's numbers; if it is low, change the judge model or prompt before trusting the metrics.

## `ragbench.py` (parked)

Retrieval eval on Vectara's `open_ragbench` (50-paper arXiv slice, `--fetch` / `--run`).
Needs `huggingface_hub`. Not part of the current workflow.
