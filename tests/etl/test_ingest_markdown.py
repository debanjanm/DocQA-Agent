from etl.load.ingest import _split_markdown

DOC = """# PART I

## Item 1A. Risk Factors

Supply chain risk text.

## Item 2. MD&A

Net sales grew.

# PART II

## Item 1. Legal Proceedings

No material proceedings.
"""


def test_chunks_carry_their_section():
    chunks = _split_markdown(DOC)
    by_section = {c.metadata["section"]: c.page_content for c in chunks}
    assert "Supply chain" in by_section["PART I > Item 1A. Risk Factors"]
    assert "Net sales" in by_section["PART I > Item 2. MD&A"]
    assert "No material" in by_section["PART II > Item 1. Legal Proceedings"]


def test_page_markers_become_page_metadata():
    chunks = _split_markdown("<!-- page 1 -->\n\nfirst page text\n\n<!-- page 2 -->\n\nsecond page text")
    assert [(c.metadata["page"], c.page_content) for c in chunks] == [(0, "first page text"), (1, "second page text")]


def test_plain_markdown_without_headings_has_no_section():
    chunks = _split_markdown("just some notes")
    assert chunks[0].page_content == "just some notes" and "section" not in chunks[0].metadata


def test_oversize_section_is_split_further():
    chunks = _split_markdown("## Big\n\n" + "word " * 600)
    assert len(chunks) > 1 and all(c.metadata["section"] == "Big" for c in chunks)


def test_single_h1_is_the_title_not_part_of_section():
    chunks = _split_markdown("# Paper Title\n\nintro text\n\n## 1 Introduction\n\nbody text")
    assert [c.metadata.get("section") for c in chunks] == [None, "1 Introduction"]
