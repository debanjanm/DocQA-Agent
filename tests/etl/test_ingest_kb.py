"""ingest_kb end to end: incremental new / changed / removed / unchanged bookkeeping."""

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

import etl.index_store as index_store
import etl.load.ingest as ingest
from etl.kb import KnowledgeBase


@pytest.fixture
def kb_dir(tmp_path, monkeypatch):
    fake = DeterministicFakeEmbedding(size=8)
    monkeypatch.setattr(ingest, "KB_DATA_DIR", tmp_path / "kbs")
    monkeypatch.setattr(ingest, "INDEX_DIR", tmp_path / "idx")
    monkeypatch.setattr(index_store, "INDEX_DIR", tmp_path / "idx")
    monkeypatch.setattr(ingest, "get_embeddings", lambda: fake)
    monkeypatch.setattr(index_store, "get_embeddings", lambda: fake)
    d = tmp_path / "kbs" / "t"
    d.mkdir(parents=True)
    return d


KB = KnowledgeBase(slug="t", name="t", description="")


def test_incremental_ingest_tracks_file_changes(kb_dir):
    (kb_dir / "a.md").write_text("# A\nhello world")
    (kb_dir / "b.md").write_text("# B\nfoo bar")
    first = ingest.ingest_kb(KB)
    assert (first["new"], first["total_chunks"]) == (2, 2)

    (kb_dir / "a.md").write_text("# A\nchanged")
    (kb_dir / "b.md").unlink()
    (kb_dir / "c.md").write_text("# C\nnew")
    second = ingest.ingest_kb(KB)
    assert (second["new"], second["changed"], second["removed"]) == (1, 1, 1)
    assert second["total_chunks"] == 2

    third = ingest.ingest_kb(KB)
    assert (third["unchanged"], third["new"], third["changed"]) == (2, 0, 0)


def test_empty_kb_removes_stale_index(kb_dir, tmp_path):
    (kb_dir / "a.md").write_text("# A\nhello")
    ingest.ingest_kb(KB)
    assert (tmp_path / "idx" / "t").exists()

    (kb_dir / "a.md").unlink()
    summary = ingest.ingest_kb(KB)
    assert summary["total_chunks"] == 0
    assert not (tmp_path / "idx" / "t").exists()
