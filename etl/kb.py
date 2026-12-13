"""KB registry.

Scans data/kbs/*/kb.yaml, plus CRUD for the admin UI (create/delete a KB, add/remove its source documents).
"""

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

from etl.load.loaders import SUPPORTED_EXTENSIONS
from etl.paths import INDEX_DIR, KB_DATA_DIR

# ── Registry ─────────────────────────────────────────────────────────────────

_SLUG_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


@dataclass(frozen=True)
class KnowledgeBase:
    """A knowledge base: its slug (folder name), display name and description."""

    slug: str
    name: str
    description: str


def list_knowledge_bases() -> list[KnowledgeBase]:
    """All KBs under data/kbs/ that have a kb.yaml, sorted by slug."""
    kbs: list[KnowledgeBase] = []
    if not KB_DATA_DIR.exists():
        return kbs
    for kb_dir in sorted(KB_DATA_DIR.iterdir()):
        yaml_path = kb_dir / "kb.yaml"
        if not kb_dir.is_dir() or not yaml_path.exists():
            continue
        meta = yaml.safe_load(yaml_path.read_text()) or {}
        kbs.append(
            KnowledgeBase(
                slug=kb_dir.name,
                name=meta.get("name", kb_dir.name),
                description=meta.get("description", ""),
            )
        )
    return kbs


def get_kb(slug: str) -> KnowledgeBase:
    """Look up one KB.

    Raises:
        KeyError: No KB with that slug.
    """
    for kb in list_knowledge_bases():
        if kb.slug == slug:
            return kb
    raise KeyError(f"Unknown knowledge base: {slug}")


# ── KB CRUD ──────────────────────────────────────────────────────────────────


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def create_kb(name: str, description: str = "", slug: str | None = None) -> KnowledgeBase:
    """Create a KB folder with its kb.yaml; the slug defaults to a slugified name."""
    slug = slug or _slugify(name)
    if not slug or not _SLUG_RE.match(slug):
        raise ValueError(f"Invalid slug: {slug!r} (lowercase letters, digits, hyphens only)")
    kb_dir = KB_DATA_DIR / slug
    if kb_dir.exists():
        raise FileExistsError(f"Knowledge base already exists: {slug}")
    kb_dir.mkdir(parents=True)
    (kb_dir / "kb.yaml").write_text(yaml.safe_dump({"name": name, "description": description}))
    return KnowledgeBase(slug=slug, name=name, description=description)


def delete_kb(slug: str) -> None:
    """Delete a KB: its source folder and its search index."""
    get_kb(slug)  # raises KeyError if unknown
    shutil.rmtree(KB_DATA_DIR / slug, ignore_errors=True)
    shutil.rmtree(INDEX_DIR / slug, ignore_errors=True)


# ── Document CRUD ────────────────────────────────────────────────────────────


def list_kb_documents(slug: str) -> list[dict]:
    """List a KB's source documents with name and size."""
    get_kb(slug)
    kb_dir = KB_DATA_DIR / slug
    return [
        {"filename": str(path.relative_to(kb_dir)), "size": path.stat().st_size}
        for path in sorted(kb_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]


def save_kb_document(slug: str, filename: str, content: bytes) -> str:
    """Save an uploaded document into a KB and return its stored file name.

    Raises:
        ValueError: The file type is not supported.
    """
    get_kb(slug)
    safe_name = Path(filename).name
    if Path(safe_name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {safe_name}")
    (KB_DATA_DIR / slug / safe_name).write_bytes(content)
    return safe_name


def delete_kb_document(slug: str, filename: str) -> None:
    """Delete one source document from a KB.

    Raises:
        FileNotFoundError: The document doesn't exist.
    """
    get_kb(slug)
    path = KB_DATA_DIR / slug / Path(filename).name
    if not path.exists():
        raise FileNotFoundError(filename)
    path.unlink()
