import json
import os

import pytest

from etl import common
from etl.extract import download_arxiv, download_sec
from etl.load.ingest import _load_sidecar

BLOCK = {
    "form": ["10-Q", "8-K", "10-Q", "10-K", "10-Q"],
    "accessionNumber": ["0001-25-000001", "0001-25-000002", "0001-24-000003", "0001-25-000004", "0001-25-000001"],
    "filingDate": ["2025-05-02", "2025-05-03", "2024-08-01", "2025-11-01", "2025-05-02"],
    "reportDate": ["2025-03-29", "", "2024-06-30", "2025-09-27", "2025-03-29"],
    "primaryDocument": ["a-20250329.htm", "b.htm", "c-20240630.htm", "d-20250927.htm", "a-20250329.htm"],
}


def test_parse_filings_filters_form_and_year():
    got = download_sec.parse_filings(BLOCK, "AAPL", "0000320193", {"10-Q"}, 2025, 2025)
    assert [(f["form"], f["period_end"], f["quarter"]) for f in got] == [("10-Q", "2025-03-29", 1)] * 2


def test_parse_filings_multiple_forms_and_period_fallbacks():
    block = {**BLOCK, "reportDate": ["", "", "", "", ""]}
    got = download_sec.parse_filings(block, "AAPL", "1", {"10-Q", "10-K"}, 2024, 2025)
    assert {f["period_end"] for f in got if f["accession"] == "000125000001"} == {"2025-03-29"}  # from doc name
    assert any(f["form"] == "10-K" for f in got)


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class _FakeSession:
    def get(self, url):
        if url.endswith("CIK0000000001.json"):
            return _FakeResponse({"filings": {"recent": BLOCK, "files": [{"name": "old.json"}]}})
        return _FakeResponse(BLOCK)  # archived block repeats the same filings


def test_fetch_filings_dedupes_across_recent_and_archived(monkeypatch):
    monkeypatch.setattr(download_sec, "RATE_LIMIT_SEC", 0)
    got = download_sec.fetch_filings(_FakeSession(), "0000000001", "AAPL", {"10-Q"}, 2024, 2025)
    assert len({f["accession"] for f in got}) == len(got) == 2
    assert [f["period_end"] for f in got] == sorted(f["period_end"] for f in got)


def test_output_stem_keeps_period_convention():
    f = {"year": 2025, "quarter": 2, "form": "10-Q", "ticker": "MSFT"}
    assert download_sec.output_stem(f) == "2025 Q2 MSFT"
    assert download_sec.output_stem({**f, "form": "10-K"}) == "2025 10-K MSFT"


def test_arxiv_full_text_detection():
    assert download_arxiv._is_full_text_html('<article class="ltx_document">body</article>')
    assert not download_arxiv._is_full_text_html('<div id="abs">abstract</div><article>x</article>')
    assert download_arxiv._clean_filename("A: Title (v2)!") == "A_Title_v2"


def test_atomic_write_leaves_no_partial_file_on_failure(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        common.atomic_write(tmp_path / "doc.pdf", b"data")
    assert list(tmp_path.iterdir()) == []


def test_manifest_resumes_only_completed_with_file_present(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    m = common.Manifest(tmp_path)
    m.record_ok("a", "a.txt", "http://u", b"x")
    m.record_failed("b", "http://u2", "timeout")
    reloaded = common.Manifest(tmp_path)
    assert reloaded.is_done("a") and not reloaded.is_done("b")
    assert list(reloaded.failures()) == ["b"]
    (tmp_path / "a.txt").unlink()
    assert not common.Manifest(tmp_path).is_done("a")  # file gone -> refetch


def test_session_retries_transient_errors():
    session = common.make_session("test-agent")
    retry = session.get_adapter("https://x").max_retries
    assert retry.total == 5 and 503 in retry.status_forcelist
    assert session.headers["User-Agent"] == "test-agent"


def test_sidecar_merged_but_reserved_keys_protected(tmp_path):
    doc = tmp_path / "2025 Q1 AAPL.pdf"
    common.write_sidecar(doc, {"source_url": "http://x", "fiscal_year": 2025, "source": "evil", "page": 99})
    assert (tmp_path / "2025 Q1 AAPL.meta.json").exists()
    assert _load_sidecar(doc) == {"source_url": "http://x", "fiscal_year": 2025}
    assert _load_sidecar(tmp_path / "none.pdf") == {}


class _FilingSession:
    def __init__(self, content):
        self._content = content

    def get(self, url):
        resp = _FakeResponse(None)
        resp.content = self._content
        return resp


FILING = {
    "accession": "000125000001",
    "filing_date": "2025-05-02",
    "period_end": "2025-03-29",
    "primary_doc": "a.htm",
    "cik": "0000320193",
    "ticker": "AAPL",
    "form": "10-Q",
    "year": 2025,
    "quarter": 1,
}


def test_process_filing_stores_raw_html_sidecar_and_manifest(tmp_path):
    html = b"<html><body>" + b"Revenue grew. " * 200 + b"</body></html>"
    manifest = common.Manifest(tmp_path)
    assert download_sec.process_filing(_FilingSession(html), FILING, tmp_path, manifest)
    assert (tmp_path / "2025 Q1 AAPL.htm").read_bytes() == html
    meta = json.loads((tmp_path / "2025 Q1 AAPL.meta.json").read_text())
    assert meta["fiscal_quarter"] == 1 and meta["source_url"].endswith("/a.htm")
    assert manifest.is_done("000125000001")


def test_process_filing_rejects_error_page_and_records_failure(tmp_path):
    manifest = common.Manifest(tmp_path)
    assert not download_sec.process_filing(_FilingSession(b"<html>blocked</html>"), FILING, tmp_path, manifest)
    assert not list(tmp_path.glob("*.htm")) and "000125000001" in manifest.failures()
