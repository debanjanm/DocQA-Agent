"""Streamlit UI for DocQA Agent.

Chat (pick a KB, Instant/Deep, cited answers) and Knowledge Bases (create, upload, ingest, delete). The
backend is the source of truth — conversation history is fetched from it and the active conversation lives in
the URL (?conversation_id=), so a browser refresh or a backend restart loses nothing.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import requests
import streamlit as st
from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Settings ─────────────────────────────────────────────────────────────────
# Defined here, not in an importable module: `streamlit run frontend/app.py` puts frontend/ (not the repo
# root) on sys.path, and the UI must stay independent of ai/ and etl/.


class FrontendSettings(BaseSettings):
    """UI settings read from the environment or the repo-root ``.env``."""

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parent.parent / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    docqa_backend_url: str = "http://localhost:8000"


BACKEND_URL = FrontendSettings().docqa_backend_url
AGENT_TYPE, SOURCE_TYPE = "docqa", "kb"
MODES = {"Instant": "instant", "Deep": "deep"}
MODE_HELP = {
    "Instant": "Fast: one search, concise answer.",
    "Deep": "Slower: breaks the question down, searches more, cross-checks citations.",
}

st.set_page_config(page_title="DocQA Agent", page_icon="💬", layout="wide")
st.markdown(f"<style>{(Path(__file__).parent / 'neobrutalism.css').read_text()}</style>", unsafe_allow_html=True)


def api(method: str, path: str, **kwargs: Any) -> Any:
    """Call the backend and return its JSON.

    Raises:
        RuntimeError: The backend answered with an error; carries its detail.
    """
    resp = requests.request(method, f"{BACKEND_URL}{path}", timeout=kwargs.pop("timeout", 30), **kwargs)
    if not resp.ok:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError:
            detail = resp.text
        raise RuntimeError(detail)
    return resp.json()


@st.cache_data(ttl=30)
def get_kbs() -> list[dict]:
    """Knowledge bases from the backend, cached for 30 s."""
    return api("GET", "/kbs")


def backend_or_stop() -> list[dict]:
    """Knowledge bases, or an error and a stopped page if the backend is down."""
    try:
        return get_kbs()
    except requests.RequestException:
        st.error(f"Can't reach the backend at {BACKEND_URL}. Start it with scripts/run_backend.sh.")
        st.stop()  # raises: the rest of the script never runs
        return []


# ── Chat ─────────────────────────────────────────────────────────────────────


def _new_conversation(slug: str) -> dict:
    return api(
        "POST", "/conversations", json={"agent_type": AGENT_TYPE, "source_type": SOURCE_TYPE, "source_ref": slug}
    )


def _load_active_conversation() -> dict | None:
    conversation_id = st.query_params.get("conversation_id")
    if not conversation_id:
        return None
    try:
        return api("GET", f"/conversations/{conversation_id}")
    except RuntimeError:
        return None


def _conversation_history(slug: str, active: dict | None) -> None:
    st.caption("History")
    history = api(
        "GET", "/conversations", params={"agent_type": AGENT_TYPE, "source_type": SOURCE_TYPE, "source_ref": slug}
    )
    for conv in history:
        is_active = active is not None and conv["id"] == active["id"]
        label = ("→ " if is_active else "") + (conv["title"] or "New chat")
        if st.button(label, key=f"conv-{conv['id']}", use_container_width=True):
            st.query_params["conversation_id"] = str(conv["id"])
            st.rerun()


def _chat_sidebar(kbs: list[dict], active: dict | None) -> tuple[str, str]:
    """Render the KB picker, mode toggle and history. Returns (kb slug, mode label)."""
    slugs = [kb["slug"] for kb in kbs]
    default_slug = active["source_ref"] if active else st.session_state.get("last_kb", slugs[0])
    with st.sidebar:
        st.header("Knowledge Base")
        slug = st.selectbox(
            "Choose a knowledge base",
            slugs,
            index=slugs.index(default_slug) if default_slug in slugs else 0,
            format_func=lambda s: next(kb["name"] for kb in kbs if kb["slug"] == s),
        )
        st.session_state.last_kb = slug
        st.caption(next(kb["description"] for kb in kbs if kb["slug"] == slug))

        st.header("Thinking mode")
        mode_label = st.radio("Mode", list(MODES), horizontal=True, label_visibility="collapsed")
        st.caption(MODE_HELP[mode_label])

        # A conversation stays locked to the KB it started with.
        if active and active["source_ref"] != slug:
            del st.query_params["conversation_id"]
            st.rerun()

        st.divider()
        if st.button("New chat"):
            st.query_params["conversation_id"] = str(_new_conversation(slug)["id"])
            st.rerun()

        _conversation_history(slug, active)
    return slug, mode_label


def _iter_sse_payloads(resp: requests.Response) -> Iterator[dict]:
    """Yield decoded JSON payloads from the backend's SSE stream until [DONE]."""
    for line in resp.iter_lines():
        decoded = line.decode("utf-8") if line else ""
        if not decoded.startswith("data: "):
            continue
        data = decoded[len("data: ") :]
        if data == "[DONE]":
            return
        yield json.loads(data)


def trace_caption(summary: dict) -> str:
    """One line under an answer: latency, searches, model calls, tokens and cost."""
    secs = (summary.get("duration_ms") or 0) / 1000
    cost = summary.get("cost_usd")
    tokens = summary.get("input_tokens", 0) + summary.get("output_tokens", 0)
    return " · ".join(
        [
            f"{secs:.1f}s",
            f"{summary.get('searches', 0)} searches",
            f"{summary.get('llm_calls', 0)} model calls",
            f"{tokens:,} tokens",
            f"${cost:.4f}" if cost is not None else "cost unknown",
        ]
    )


def _stream_reply(conversation_id: int, prompt: str, mode_label: str) -> bool:
    """Stream the assistant reply into the page. Returns False if it failed."""
    placeholder, full_text = st.empty(), ""
    try:
        with requests.post(
            f"{BACKEND_URL}/chat",
            json={"conversation_id": conversation_id, "message": prompt, "mode": MODES[mode_label]},
            stream=True,
            timeout=300,
        ) as resp:
            resp.raise_for_status()
            for payload in _iter_sse_payloads(resp):
                if "error" in payload:
                    placeholder.empty()
                    st.error(payload["error"])
                    return False
                if "trace" in payload:
                    st.session_state["last_trace"] = payload["trace"]
                    continue
                full_text += payload.get("delta", "")
                placeholder.markdown(full_text)
    except requests.RequestException as exc:
        st.error(f"Chat request failed: {exc}")
        return False
    return True


def chat_page() -> None:
    """Chat page: KB and mode picker, history, streamed cited answers."""
    st.title("DocQA Agent")
    kbs = backend_or_stop()
    if not kbs:
        st.info("No knowledge bases yet — create one in the Knowledge Bases page.")
        return

    active = _load_active_conversation()
    slug, mode_label = _chat_sidebar(kbs, active)

    if active:
        for msg in api("GET", f"/conversations/{active['id']}/messages"):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        _last_trace_caption()
    else:
        st.info("Start typing to begin a new chat, or pick one from the sidebar.")

    prompt = st.chat_input("Ask something about this knowledge base...")
    if not prompt:
        return
    if active is None:
        active = _new_conversation(slug)
        st.query_params["conversation_id"] = str(active["id"])

    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        ok = _stream_reply(active["id"], prompt, mode_label)
    if ok:
        st.rerun()


def _last_trace_caption() -> None:
    """Show the previous answer's cost/latency line once, under the history."""
    summary = st.session_state.pop("last_trace", None)
    if summary:
        st.caption(f"Last answer: {trace_caption(summary)}")


# ── Observability ────────────────────────────────────────────────────────────


def traces_page() -> None:
    """Latency, tokens and cost of recent chat turns, from the backend's trace log."""
    st.title("Observability")
    backend_or_stop()
    summary = api("GET", "/traces/summary")
    overall = summary["all"]
    if not overall["n"]:
        st.info("No traces yet. Ask something on the Chat page first.")
        return
    cols = st.columns(4)
    cols[0].metric("Turns", overall["n"])
    cols[1].metric(
        "p50 / p95 latency", f"{(overall['p50_ms'] or 0) / 1000:.1f}s / {(overall['p95_ms'] or 0) / 1000:.1f}s"
    )
    cols[2].metric("Avg tokens in / out", f"{overall['avg_input_tokens']:,} / {overall['avg_output_tokens']:,}")
    avg_cost = overall["avg_cost_usd"]
    cols[3].metric("Avg cost per turn", f"${avg_cost:.4f}" if avg_cost is not None else "unknown")
    st.subheader("By mode")
    st.dataframe([{"mode": mode, **stats} for mode, stats in summary["by_mode"].items()], hide_index=True)
    st.subheader("Recent turns")
    rows = [
        {"started": t["started_at"][:19], "mode": t["attrs"].get("mode"), "kb": t["attrs"].get("kb"), **t["totals"]}
        for t in api("GET", "/traces", params={"limit": 50})
    ]
    st.dataframe(rows, hide_index=True)


# ── Knowledge Bases ──────────────────────────────────────────────────────────


def _create_kb_form(expanded: bool) -> None:
    """Form that creates a knowledge base."""
    with st.expander("Create a knowledge base", expanded=expanded), st.form("create-kb", clear_on_submit=True):
        name = st.text_input("Name")
        description = st.text_input("Description")
        if st.form_submit_button("Create") and name.strip():
            try:
                api("POST", "/kbs", json={"name": name.strip(), "description": description.strip()})
                get_kbs.clear()
                st.rerun()
            except RuntimeError as exc:
                st.error(str(exc))


def _documents_section(slug: str) -> None:
    """List a KB's documents with a delete button each."""
    st.subheader("Documents")
    docs = api("GET", f"/kbs/{slug}/documents")
    if not docs:
        st.caption("No documents yet.")
    for doc in docs:
        name_col, size_col, action_col = st.columns([6, 2, 2])
        name_col.write(doc["filename"])
        size_col.caption(f"{doc['size'] / 1024:.0f} KB")
        if action_col.button("Delete", key=f"del-{slug}-{doc['filename']}"):
            api("DELETE", f"/kbs/{slug}/documents/{doc['filename']}")
            st.rerun()


def _upload_section(slug: str) -> None:
    """Upload documents into a KB; the uploader resets after each upload."""
    upload_key = st.session_state.setdefault("upload_key", 0)
    files = st.file_uploader(
        "Upload documents (.md, .txt, .pdf, .docx)",
        accept_multiple_files=True,
        type=["md", "txt", "pdf", "docx"],
        key=f"upload-{upload_key}",
    )
    if not (files and st.button(f"Upload {len(files)} file(s)")):
        return
    for f in files:
        try:
            api("POST", f"/kbs/{slug}/documents", files={"file": (f.name, f.getvalue())})
        except RuntimeError as exc:
            st.error(f"{f.name}: {exc}")
    st.session_state.upload_key = upload_key + 1
    st.rerun()


def _ingest_section(slug: str) -> None:
    """Re-index a KB and show what changed."""
    st.subheader("Index")
    st.caption("Documents are searchable only after ingest. Unchanged files are skipped.")
    if st.button("Ingest now"):
        with st.spinner("Embedding documents..."):
            result = api("POST", f"/kbs/{slug}/ingest", timeout=900)
        st.success(
            f"new {result['new']}, changed {result['changed']}, removed {result['removed']}, "
            f"unchanged {result['unchanged']} → {result['total_chunks']} chunks"
        )


def _danger_zone(slug: str) -> None:
    """Delete a KB, behind a confirmation checkbox."""
    st.subheader("Danger zone")
    confirm = st.checkbox(f"I want to delete this knowledge base and its index ({slug})")
    if st.button("Delete knowledge base", disabled=not confirm):
        api("DELETE", f"/kbs/{slug}")
        get_kbs.clear()
        st.rerun()


def kb_page() -> None:
    """Knowledge Bases page: create, upload documents, re-index and delete KBs."""
    st.title("Knowledge Bases")
    kbs = backend_or_stop()
    _create_kb_form(expanded=not kbs)
    if not kbs:
        return

    slug = st.selectbox(
        "Knowledge base",
        [kb["slug"] for kb in kbs],
        format_func=lambda s: next(kb["name"] for kb in kbs if kb["slug"] == s),
    )
    st.caption(next(kb["description"] for kb in kbs if kb["slug"] == slug))
    _documents_section(slug)
    _upload_section(slug)
    _ingest_section(slug)
    _danger_zone(slug)


st.navigation(
    [
        st.Page(chat_page, title="Chat", icon="💬", default=True),
        st.Page(kb_page, title="Knowledge Bases", icon="📚", url_path="kbs"),
        st.Page(traces_page, title="Observability", icon="📈", url_path="traces"),
    ]
).run()
