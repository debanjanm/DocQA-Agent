"""Per-turn citation numbering and verification.

The search tool numbers every retrieved chunk [n]; the model cites those
numbers; footer() turns the numbers it actually used into a source list and
flags any number that was never retrieved, so a hallucinated citation is
visible instead of silently looking real.
"""

import re

from langchain_core.documents import Document

_CITE_RE = re.compile(r"\[(\d+)\]")


def cited_numbers(text: str) -> list[int]:
    """Distinct `[n]` citation numbers in `text`, ascending."""
    return sorted({int(n) for n in _CITE_RE.findall(text)})


def source_label(doc: Document) -> str:
    """Human-readable source for a passage: file name, plus 1-based page when known."""
    source = doc.metadata.get("source") or doc.metadata.get("doc_title") or "unknown"
    page = doc.metadata.get("page")
    section = doc.metadata.get("section")
    label = f"{source}, p.{page + 1}" if isinstance(page, int) else source
    return f"{label}, {section[:60]}" if section else label


class CitationLog:
    """Per-turn citation registry.

    Numbers each retrieved chunk `[n]` (deduplicated across searches) and turns the numbers an
    answer actually used into a verified Sources footer.
    """

    def __init__(self) -> None:
        self._entries: dict[int, tuple[str, str | None]] = {}
        self._passages: dict[int, str] = {}
        self._by_chunk: dict[tuple, int] = {}

    def add(self, doc: Document) -> int:
        """Register a retrieved passage and return its citation number."""
        key = (doc.metadata.get("source"), doc.metadata.get("chunk_index"))
        if key not in self._by_chunk:
            n = len(self._entries) + 1
            self._by_chunk[key] = n
            self._entries[n] = (source_label(doc), doc.metadata.get("source_url"))
            self._passages[n] = doc.page_content
        return self._by_chunk[key]

    def passage(self, n: int) -> str | None:
        """Text of retrieved passage `n`, or None if no passage got that number."""
        return self._passages.get(n)

    def label(self, n: int) -> str | None:
        """Source label of retrieved passage `n`, or None if no passage got that number."""
        entry = self._entries.get(n)
        return entry[0] if entry else None

    def numbers(self) -> list[int]:
        """Every citation number handed out this turn, in order."""
        return sorted(self._entries)

    def footer(self, answer: str) -> str:
        """Build the Sources footer for the numbers cited in `answer`.

        Numbers that were never retrieved are flagged as unverified. Returns an empty string
        when the answer cites nothing.
        """
        cited = cited_numbers(answer)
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
