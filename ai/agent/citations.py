"""Per-turn citation numbering and verification.

The search tool numbers every retrieved chunk [n]; the model cites those
numbers; footer() turns the numbers it actually used into a source list and
flags any number that was never retrieved, so a hallucinated citation is
visible instead of silently looking real.
"""

import re

from langchain_core.documents import Document

_CITE_RE = re.compile(r"\[(\d+)\]")


def source_label(doc: Document) -> str:
    source = doc.metadata.get("source") or doc.metadata.get("doc_title") or "unknown"
    page = doc.metadata.get("page")
    section = doc.metadata.get("section")
    label = f"{source}, p.{page + 1}" if isinstance(page, int) else source
    return f"{label}, {section[:60]}" if section else label


class CitationLog:
    def __init__(self) -> None:
        self._entries: dict[int, tuple[str, str | None]] = {}
        self._by_chunk: dict[tuple, int] = {}

    def add(self, doc: Document) -> int:
        key = (doc.metadata.get("source"), doc.metadata.get("chunk_index"))
        if key not in self._by_chunk:
            n = len(self._entries) + 1
            self._by_chunk[key] = n
            self._entries[n] = (source_label(doc), doc.metadata.get("source_url"))
        return self._by_chunk[key]

    def footer(self, answer: str) -> str:
        cited = sorted({int(n) for n in _CITE_RE.findall(answer)})
        if not cited:
            return ""
        lines = []
        for n in cited:
            if n in self._entries:
                label, url = self._entries[n]
                lines.append(f"- [{n}] {label}" + (f" — {url}" if url else ""))
            else:
                lines.append(f"- [{n}] unverified citation (not in retrieved sources)")
        return "\n\n**Sources**\n" + "\n".join(lines)
