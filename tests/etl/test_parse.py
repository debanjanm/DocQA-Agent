from etl.transform.parse import html_to_markdown, pages_to_markdown, promote_sec_headings

SEC_HTML = """<html><body>
<ix:header><ix:hidden>HIDDEN XBRL</ix:hidden></ix:header><script>var x=1;</script>
<div style="display:none">invisible</div>
<div><b>PART I &#8212; FINANCIAL INFORMATION</b></div>
<div><b>Item 1.&#160;&#160;&#160;Financial Statements</b></div>
<table>
<tr><td>Three Months Ended</td><td></td><td>Mar 29, 2025</td></tr>
<tr><td>Net sales</td><td></td><td>$</td><td>95,359</td></tr>
<tr><td>Operating loss</td><td>(</td><td>1,200</td><td>)</td><td>5</td><td>%</td></tr>
<tr><td></td><td></td></tr>
</table>
<div><b>Item 1A. Risk Factors</b></div>
<p>We refer you to Part I, Item 1A of the 10-K.</p>
<table><tr><td>Item 2.</td><td>Management's Discussion</td><td>14</td></tr></table>
</body></html>"""


def test_html_to_markdown_removes_noise():
    md = html_to_markdown(SEC_HTML)
    assert "HIDDEN XBRL" not in md and "var x" not in md and "invisible" not in md


def test_table_cleanup_merges_symbols_and_uses_first_row_as_header():
    md = html_to_markdown(SEC_HTML)
    assert "| Three Months Ended | Mar 29, 2025 |" in md
    assert "| Net sales | $95,359 |" in md
    assert "| Operating loss | (1,200) | 5% |" in md


def test_sec_headings_promoted_but_not_sentences_or_table_rows():
    md = promote_sec_headings(html_to_markdown(SEC_HTML))
    assert "# PART I — FINANCIAL INFORMATION" in md
    assert "## Item 1. Financial Statements" in md
    assert "## Item 1A. Risk Factors" in md
    assert "## Item 2." not in md  # the table-of-contents row stays a table row
    assert "# We refer you" not in md


def test_arxiv_style_headings_survive_without_sec_pass():
    md = html_to_markdown("<h1>Title</h1><h2>1 Introduction</h2><p>Hello.</p>")
    assert "# Title" in md and "## 1 Introduction" in md


def test_pages_to_markdown_marks_each_page_even_if_empty():
    md = pages_to_markdown(["one\n\n\n\ntwo", "", "three"])
    assert "<!-- page 1 -->" in md and "<!-- page 2 -->" in md and "<!-- page 3 -->" in md
    assert "one\n\ntwo" in md and "\n\n\n" not in md
