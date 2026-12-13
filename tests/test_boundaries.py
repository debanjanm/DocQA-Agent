"""Layering: etl <- ai <- backend. Lower layers never import higher ones; nothing imports evals."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _imports(package_dir: Path) -> list[tuple[Path, str]]:
    found = []
    for path in package_dir.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                found += [(path, a.name) for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.append((path, node.module))
    return found


@pytest.mark.parametrize(
    ("package", "forbidden"),
    [
        ("etl", ("ai", "backend", "evals")),
        ("ai", ("backend", "evals")),
        ("backend", ("evals",)),
        ("frontend", ("evals",)),
    ],
)
def test_lower_layers_never_import_higher(package, forbidden):
    offenders = [
        f"{path.relative_to(ROOT)}: {name}"
        for path, name in _imports(ROOT / package)
        if any(name == f or name.startswith(f + ".") for f in forbidden)
    ]
    assert not offenders, offenders
