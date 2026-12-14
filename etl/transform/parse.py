"""Raw file -> clean Markdown. Pure functions, no I/O beyond reading a PDF.

HTML (SEC filings, arXiv) goes through BeautifulSoup + markdownify after the
noise is removed. SEC filings additionally get their Part/Item outline promoted
to headings (they are bold text in the HTML, not heading tags). PDFs become
per-page text with `<!-- page N -->` markers, which ingest turns back into page
numbers; no headings are invented for them.
"""

import re
from pathlib import Path

from bs4 import BeautifulSoup, Tag
from markdownify import markdownify
from pypdf import PdfReader

# ── Patterns ─────────────────────────────────────────────────────────────────

PAGE_MARKER = "<!-- page {n} -->"
PAGE_MARKER_RE = re.compile(r"<!-- page (\d+) -->")

_DROP_TAGS = ("script", "style", "noscript", "ix:header", "ix:hidden")
_HIDDEN_STYLE_RE = re.compile(r"display\s*:\s*none", re.IGNORECASE)
_PART_RE = re.compile(r"^(PART\s+[IVX]+)\b[.:\- ]*(.*)$", re.IGNORECASE)
_ITEM_RE = re.compile(r"^(ITEM\s+\d+[A-C]?)\s*[.:\-–—]\s*(.*)$", re.IGNORECASE)
_MAX_HEADING_CHARS = 150


# ── HTML tables ──────────────────────────────────────────────────────────────


def _cell_text(cell: Tag) -> str:
    return re.sub(r"\s+", " ", cell.get_text(" ", strip=True)).replace("\xa0", " ").strip()


def _tidy_tables(soup: Tag) -> None:
    """Clean SEC tables: drop empty spacer cells, glue lone symbols onto neighbours.

    SEC tables use many empty spacer cells and put "$", "%" and ")" in cells of their own.
    """
    for table in soup.find_all("table"):
        for row in table.find_all("tr"):
            _rebuild_row(soup, row, _merged_cell_texts(row))
        first = table.find("tr")
        if first is not None and table.find("th") is None:  # first row becomes the Markdown header
            for cell in first.find_all("td"):
                cell.name = "th"


def _merged_cell_texts(row: Tag) -> list[str]:
    """Non-empty cell texts of a row, with lone "$", "(", ")" and "%" glued to their neighbour."""
    kept: list[str] = []
    for cell in row.find_all(["td", "th"]):
        text = _cell_text(cell)
        if not text:
            continue
        if kept and (text in (")", "%") or kept[-1] in ("$", "(")):
            kept[-1] += text
        else:
            kept.append(text)
    return kept


def _rebuild_row(soup: Tag, row: Tag, texts: list[str]) -> None:
    """Replace a row's cells with one `<td>` per text; drop the row if there are none."""
    for cell in row.find_all(["td", "th"]):
        cell.decompose()
    if not texts:
        row.decompose()
        return
    for text in texts:
        cell = soup.new_tag("td")
        cell.string = text
        row.append(cell)


# ── arXiv math ───────────────────────────────────────────────────────────────


def _simplify_math_and_equations(soup: Tag) -> None:
    """Keep each arXiv formula's TeX once and unwrap equation tables into plain lines.

    ArXiv's HTML renders each formula as MathML plus its TeX source, which reads as the formula twice.
    """
    for math in soup.find_all("math"):
        tex = str(math.get("alttext") or "").strip()
        math.replace_with(f" ${tex}$ " if tex else " ")
    for table in soup.find_all("table", class_=lambda c: c and ("ltx_eqn_table" in c or "ltx_equation" in c)):
        for number in table.find_all(class_="ltx_eqn_eqno"):
            number.decompose()
        lines = [t for t in (re.sub(r"\s+", " ", row.get_text(" ", strip=True)) for row in table.find_all("tr")) if t]
        holder = soup.new_tag("div")
        for line in lines:
            para = soup.new_tag("p")
            para.string = line
            holder.append(para)
        table.replace_with(holder)


# ── HTML to Markdown ─────────────────────────────────────────────────────────


def html_to_markdown(html: str) -> str:
    """Convert raw HTML (SEC or arXiv) into clean Markdown."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(_DROP_TAGS):
        tag.decompose()
    for tag in soup.find_all(style=_HIDDEN_STYLE_RE):
        tag.decompose()
    # arXiv pages wrap the paper in a nav bar, report-issue dialog and table of contents;
    # the paper itself is the <article>.
    root = soup.find("article", class_="ltx_document") or soup
    _simplify_math_and_equations(root)
    _tidy_tables(root)
    md = markdownify(str(root), heading_style="ATX", strip=["img", "a"], bullets="-")
    md = md.replace("\xa0", " ").replace("​", "")
    md = re.sub(r"[ \t]+\n", "\n", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip() + "\n"


# ── SEC headings ─────────────────────────────────────────────────────────────


def promote_sec_headings(md: str) -> str:
    """Turn standalone SEC part/item lines into Markdown headings.

    `PART II` -> `# PART II`, `Item 1A. Risk Factors` -> `## Item 1A. Risk Factors`, only when
    the line stands alone (not a sentence, not a table row).
    """
    out = []
    for line in md.split("\n"):
        stripped = re.sub(r"\s+", " ", line.strip().strip("*_ ").strip())
        if stripped and not stripped.startswith(("|", "#", "-", "<")) and len(stripped) <= _MAX_HEADING_CHARS:
            if _ITEM_RE.match(stripped):
                out.append(f"## {stripped}")
                continue
            if _PART_RE.match(stripped):
                out.append(f"# {stripped}")
                continue
        out.append(line)
    return "\n".join(out)


# ── PDF ──────────────────────────────────────────────────────────────────────


def pages_to_markdown(pages: list[str]) -> str:
    """Join PDF page texts into Markdown with a `<!-- page N -->` marker before each page."""
    blocks = []
    for n, text in enumerate(pages, 1):
        text = re.sub(r"[ \t]+\n", "\n", text.strip())
        text = re.sub(r"\n{3,}", "\n\n", text)
        blocks.append(f"{PAGE_MARKER.format(n=n)}\n\n{text}" if text else PAGE_MARKER.format(n=n))
    return "\n\n".join(blocks) + "\n"


def pdf_to_markdown(path: Path | str) -> str:
    """Extract a PDF's text into page-marked Markdown."""
    return pages_to_markdown([page.extract_text() or "" for page in PdfReader(str(path)).pages])
