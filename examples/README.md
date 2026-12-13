# examples

Run the agent's building blocks straight from Python, without starting the backend or
the Streamlit UI. Run from the repo root.

**1. Build the index once** for the KB you want (the two small sample KBs take seconds):

```bash
scripts/run_etl.sh load --kb hr-policies
scripts/run_etl.sh load --kb product-docs
```

**2. Search only** (no LLM, no API key):

```bash
python -m examples.search --kb hr-policies "How many PTO days do I get?"
```

**3. Ask the agent** (needs `OPENROUTER_API_KEY` in `.env`):

```bash
python -m examples.ask --kb hr-policies "Can I work remotely from another country?"
python -m examples.ask --kb product-docs --mode deep "How does a question flow through the system?"
```

The answer streams to the terminal and ends with a Sources list. Every `[n]` in the text
maps to a passage the agent actually retrieved; a number it never retrieved is flagged
as unverified.

## Questions to try

| KB | Question | What it shows |
|----|----------|---------------|
| `hr-policies` | How many PTO days do I get, and do they roll over? | Answer stitched from one policy, cited |
| `hr-policies` | Can I work remotely from another country? | Grounded "not covered": the policy doesn't say |
| `product-docs` | How does a question flow through the system? | Multi-passage answer across two docs |
| `sec-10q` | What was NVIDIA's revenue in Q&lt;n&gt; &lt;year&gt;? | Exact-period filter picks the right filing |
| `sec-10q` (`--mode deep`) | Compare Apple's and Microsoft's R&D spend in Q&lt;n&gt; &lt;year&gt;. | Deep mode: one search per company, then compare |

`sec-10q` needs its filings downloaded first (see [docs/ETL.md](../docs/ETL.md)); use a quarter you downloaded.

For step-by-step exploration (inspect chunks, compare modes, read eval results), use the
notebooks in [`notebooks/`](../notebooks/).
