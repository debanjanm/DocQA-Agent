from etl.index_store import tokenize


def test_tokenize_drops_stopwords_and_lowercases():
    assert tokenize("What was the Revenue in Q1?") == ["revenue", "q1"]


def test_tokenize_empty_string():
    assert tokenize("") == []
