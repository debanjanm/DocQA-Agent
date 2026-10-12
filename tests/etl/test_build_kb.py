import json

import pytest

from etl import common
from etl.transform import build_kb as bk


@pytest.fixture
def kb_env(tmp_path, monkeypatch):
    kbs = tmp_path / "kbs"
    kbs.mkdir()
    monkeypatch.setattr(bk, "KB_DATA_DIR", kbs)
    monkeypatch.setattr("etl.kb.KB_DATA_DIR", kbs)
    raw = tmp_path / "raw"
    raw.mkdir()
    return raw, kbs / "test-kb"


def _raw_filing(raw):
    html = "<html><body><div><b>Item 1A. Risk Factors</b></div><p>Risks exist.</p></body></html>"
    (raw / "2025 Q1 AAPL.htm").write_text(html)
    common.write_sidecar(raw / "2025 Q1 AAPL.htm", {"source_url": "http://sec/x", "ticker": "AAPL", "form": "10-Q"})


def test_build_converts_raw_to_markdown_with_sidecar(kb_env):
    raw, kb_dir = kb_env
    _raw_filing(raw)
    assert bk.build_kb(raw, "test-kb") == {"built": 1, "skipped": 0, "failed": 0}
    assert "## Item 1A. Risk Factors" in (kb_dir / "2025 Q1 AAPL.md").read_text()
    meta = json.loads((kb_dir / "2025 Q1 AAPL.meta.json").read_text())
    assert meta["source_url"] == "http://sec/x" and meta["raw_file"] == "2025 Q1 AAPL.htm"


def test_build_is_resumable_and_force_rebuilds(kb_env):
    raw, _ = kb_env
    _raw_filing(raw)
    bk.build_kb(raw, "test-kb")
    assert bk.build_kb(raw, "test-kb")["skipped"] == 1
    assert bk.build_kb(raw, "test-kb", force=True)["built"] == 1


def test_build_records_failure_and_continues(kb_env):
    raw, kb_dir = kb_env
    (raw / "empty.html").write_text("<html><body></body></html>")
    _raw_filing(raw)
    result = bk.build_kb(raw, "test-kb")
    assert result == {"built": 1, "skipped": 0, "failed": 1}
    assert "empty.html" in common.Manifest(kb_dir, bk.MANIFEST_NAME).failures()


def test_build_ignores_non_raw_files(kb_env):
    raw, _ = kb_env
    _raw_filing(raw)
    (raw / "download_manifest.json").write_text("{}")
    assert bk.build_kb(raw, "test-kb")["built"] == 1
