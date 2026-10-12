"""etl must stay separable from the backend: it may not import it (the backend imports etl)."""

import ast
from pathlib import Path

ETL_DIR = Path(__file__).resolve().parents[2] / "etl"


def test_etl_never_imports_backend():
    offenders = []
    for path in ETL_DIR.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            if any(n == "backend" or n.startswith("backend.") for n in names):
                offenders.append(f"{path.relative_to(ETL_DIR.parent)}: {names}")
    assert not offenders, offenders
