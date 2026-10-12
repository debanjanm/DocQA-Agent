import threading
import time

from langchain_huggingface import HuggingFaceEmbeddings

from etl.embeddings import _SerializedEmbeddings


def test_encode_calls_never_overlap(monkeypatch):
    """Parallel agent tool calls segfaulted torch (MPS) when two threads encoded at once."""
    active, peak = [0], [0]

    def fake_embed_query(self, text):
        active[0] += 1
        peak[0] = max(peak[0], active[0])
        time.sleep(0.02)
        active[0] -= 1
        return [0.0]

    monkeypatch.setattr(HuggingFaceEmbeddings, "embed_query", fake_embed_query)
    emb = _SerializedEmbeddings.model_construct()
    threads = [threading.Thread(target=emb.embed_query, args=("q",)) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert peak[0] == 1
