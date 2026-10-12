from langchain_core.documents import Document

from backend.agents.docqa.citations import CitationLog, source_label


def _doc(source, idx, page=None, url=None):
    meta = {"source": source, "chunk_index": idx}
    if page is not None:
        meta["page"] = page
    if url:
        meta["source_url"] = url
    return Document("text", metadata=meta)


def test_source_label_uses_one_based_page():
    assert source_label(_doc("a.pdf", 0, page=11)) == "a.pdf, p.12"
    assert source_label(_doc("a.md", 0)) == "a.md"


def test_add_dedupes_same_chunk_and_numbers_across_searches():
    log = CitationLog()
    assert log.add(_doc("a.pdf", 0)) == 1
    assert log.add(_doc("b.pdf", 3)) == 2
    assert log.add(_doc("a.pdf", 0)) == 1


def test_footer_lists_only_cited_sources_with_url():
    log = CitationLog()
    log.add(_doc("a.pdf", 0, page=0, url="https://x/a"))
    log.add(_doc("b.pdf", 1))
    footer = log.footer("Revenue was up [1].")
    assert "[1] a.pdf, p.1 — https://x/a" in footer
    assert "b.pdf" not in footer


def test_footer_flags_hallucinated_number():
    log = CitationLog()
    log.add(_doc("a.pdf", 0))
    footer = log.footer("Fact [1] and fact [9].")
    assert "[9] unverified citation" in footer


def test_footer_empty_when_no_citations():
    assert CitationLog().footer("No sources needed.") == ""


def test_label_includes_section_and_page():
    d = _doc("2025 Q1 AAPL.md", 0)
    d.metadata["section"] = "PART I > Item 2. Management's Discussion and Analysis"
    assert source_label(d) == "2025 Q1 AAPL.md, PART I > Item 2. Management's Discussion and Analysis"
    d.metadata["page"] = 2
    assert source_label(d).startswith("2025 Q1 AAPL.md, p.3, PART I")
