# notebooks

Explore DocQA in-process, without running the backend or the UI. Notebooks only call into
`ai/`, `etl/` and `evals/`; no logic lives here, so anything worth keeping moves into a package.

```bash
pip install -r notebooks/requirements.txt
jupyter lab notebooks/
```

| Notebook | What it does | Needs API key |
|----------|--------------|---------------|
| `01_retrieval.ipynb` | Build a KB index, run hybrid searches, inspect chunks and period parsing | No |
| `02_agent.ipynb` | Ask the agent, compare Instant vs Deep, trace its tool calls and citations | Yes (`OPENROUTER_API_KEY`) |
| `03_eval_results.ipynb` | Load the retrieval eval report, plot recall@k by question type, list misses | No |

Commit notebooks with outputs cleared, so diffs stay readable.
