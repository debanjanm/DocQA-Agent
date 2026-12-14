# Contributing

Every check below runs in CI on each pull request. Run them all locally with
`scripts/check.sh` (`scripts/check.sh --fix` formats and auto-fixes first). Install the tools
with `pip install -r requirements-dev.txt`; optionally `pre-commit install` to format on commit.

## Code standard

| Rule | Tool | Enforced in CI |
|------|------|----------------|
| Formatting, 120-char lines | black | yes |
| Import order (isort rules, black-compatible) | ruff `I` | yes |
| Type hints on every function signature | ruff `ANN` + mypy `disallow_untyped_defs` | yes |
| Docstrings on every module, class and public function, Google style | ruff `D` (pydocstyle, google) | yes |
| Cognitive complexity ≤ 15 per function | complexipy | yes |
| Cyclomatic complexity ≤ 12 per function | ruff `C90` (mccabe) | yes |
| No file at 400+ lines | `scripts/check_file_length.py` | yes |
| Security lint | bandit, ruff `S` | yes |
| Known-vulnerable dependencies | pip-audit | advisory |
| Section dividers in multi-part modules | convention (below) | review |

Tests and notebooks are exempt from the docstring and annotation rules: a test's name is its
documentation.

### Docstrings

Google style. One-line summary in the imperative or as a noun phrase, ending with a period.
Add `Args:`, `Returns:` and `Raises:` sections when the signature alone doesn't say enough.

```python
def search(kb_slug: str, query: str, k: int = 6) -> list[Document]:
    """Hybrid FAISS + BM25 search over one KB.

    Args:
        kb_slug: KB to search.
        query: User or agent query.
        k: Number of passages to return.

    Returns:
        Up to `k` passages, best first.
    """
```

### Section dividers

When a module has more than one logical part, separate the parts with a divider comment,
padded with `─` to 79 characters, followed by one blank line:

```python
# ── Index loading ────────────────────────────────────────────────────────────
```

Typical sections: config and constants, each group of related functions, CLI entry point.
A module short enough to read in one screen doesn't need them.

### Keeping functions small

When complexipy or mccabe flags a function, split it into named helpers (see
`etl/load/ingest.py` or the Streamlit pages in `frontend/app.py`) rather than adding a
`noqa`.
