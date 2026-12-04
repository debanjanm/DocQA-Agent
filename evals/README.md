# evals

Offline batch evals. Dev tools, run on demand (not by pytest, not by the backend).
Dependency rule: `evals` imports `backend` and `etl`; nothing imports `evals`
(checked in `tests/evals/`).

## `retrieval.py` — Docugami sec-10-q

20 quarterly-report PDFs (AAPL, AMZN, INTC, MSFT, NVDA; 2022 Q3 to 2023 Q3) and 195
human-reviewed questions, MIT licensed. No LLM, no API key.

```bash
scripts/run_eval.sh fetch                                         # data/raw/docugami/
scripts/run_etl.sh transform --src data/raw/docugami --kb sec-10q-eval
scripts/run_etl.sh load --kb sec-10q-eval
scripts/run_eval.sh run [--k 10]                                  # report: artifacts/docugami_report.json
```

**Ground truth.** The files named on each answer's `SOURCE(S):` line (193 of 195 questions
have one; the other 2 are skipped).

**Metrics**, over passage ranks from `search(k)`:
- `recall@k`: an expected file shows up in the first k passages
- `mrr`: 1 / rank of the first expected-file passage
- `all_covered@k`: every expected file shows up in the first k passages (multi-doc questions)

Also broken down by question type and table vs text. Misses are listed in the report.

**Limits.** File-level, not passage-level (the dataset has no chunk ids). PDF path only. A hit
means the right file, not that the passage holds the answer. Answer text is unused; an
LLM-judged answer eval would be a separate mode.

### `custom.py` — your own questions

`python -m evals.custom --kb <slug> --questions q.jsonl` scores `search()` on any KB from a JSONL of
`{"question", "expected": [file stems], "type"}` rows. Format and metrics are in the module docstring.

### `--agent`: Instant vs Deep on the real agent

```bash
scripts/run_eval.sh run --agent [--sample 30] [--modes instant,deep] [--type "Multi-Doc RAG"]
```

Runs `make_kb_agent` on an evenly spaced sample of one question type and records every `search()` the
agent makes (the module's `search` is wrapped during the run; `backend/` is not changed). Needs
`OPENROUTER_API_KEY` in the environment (or in `.env`, which the script reads but never writes) and
costs tokens: about `--sample` x number of modes model runs. Report: `artifacts/docugami_agent_report.json`.

- `avg_searches`: searches per question (does Deep search more than Instant?)
- `retrieved_all`: every expected file appeared in some search's results
- `cited_all` / `cited_any`: every / at least one expected file is in the answer's **Sources** footer
- `errors`: questions where the agent call failed (counted as misses, run continues)

Not measured: whether the answer text is correct. That needs an LLM judge or hand review.

## `ragbench.py` (parked)

Retrieval eval on Vectara's `open_ragbench` (50-paper arXiv slice, `--fetch` / `--run`).
Needs `huggingface_hub`. Not part of the current workflow.
