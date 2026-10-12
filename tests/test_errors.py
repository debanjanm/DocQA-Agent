import httpx
import openai

from backend.agents.docqa.errors import friendly_error


def _status_error(cls, status):
    req = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return cls("x", response=httpx.Response(status, request=req), body=None)


def test_missing_index_names_the_kb_and_the_fix():
    msg = friendly_error(FileNotFoundError("No FAISS index for KB 'hr-policies'. Run ..."), "hr-policies")
    assert "hr-policies" in msg and "run_etl.sh load --kb hr-policies" in msg


def test_missing_api_key():
    assert "OPENROUTER_API_KEY" in friendly_error(KeyError("OPENROUTER_API_KEY"), "kb")


def test_bad_key_and_no_credits():
    assert "rejected the API key" in friendly_error(_status_error(openai.AuthenticationError, 401), "kb")
    assert "out of credits" in friendly_error(_status_error(openai.APIStatusError, 402), "kb")


def test_unknown_error_is_never_empty():
    assert "ValueError" in friendly_error(ValueError("boom"), "kb")
