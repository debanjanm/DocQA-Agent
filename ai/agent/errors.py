"""Turns the failures a chat turn can hit into messages the user can act on.

Anything unrecognised still gets a generic message — never an empty answer.
"""

import openai


def friendly_error(exc: BaseException, kb_slug: str) -> str:
    """Map an exception from a chat turn to a message the user can act on."""
    text = str(exc)
    if isinstance(exc, FileNotFoundError) and "No FAISS index" in text:
        return (
            f"The knowledge base '{kb_slug}' isn't indexed yet. Build its index first: "
            f"`scripts/run_etl.sh load --kb {kb_slug}` (or Ingest now on the Knowledge Bases page)."
        )
    if isinstance(exc, KeyError) and "OPENROUTER_API_KEY" in text:
        return "OPENROUTER_API_KEY isn't set. Add it to the repo-root .env and restart the backend."
    if isinstance(exc, openai.AuthenticationError):
        return "OpenRouter rejected the API key. Check OPENROUTER_API_KEY in .env and restart the backend."
    if isinstance(exc, openai.APIStatusError) and exc.status_code == 402:
        return "OpenRouter says this account is out of credits (402). Add credits or lower the model's max tokens."
    if isinstance(exc, (openai.APIConnectionError, openai.APITimeoutError)):
        return "Couldn't reach the model provider. Check your network connection and try again."
    return f"Something went wrong while answering ({type(exc).__name__}). Check the backend log for details."
