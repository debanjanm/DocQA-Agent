"""FastAPI backend: agents, KBs, conversations (SQLite-persisted), streamed chat."""

import json
import logging
import threading
import time
from collections.abc import Iterator
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from ai.agent.citations import CitationLog
from ai.agent.errors import friendly_error
from ai.agent.run import stream_answer
from ai.memory import get_memory_manager
from ai.memory.models import MemoryScope
from ai.observability import Trace, read_traces, record_trace, summarize_traces
from backend.app import db
from backend.app.logging_config import configure_logging
from etl.kb import (
    create_kb,
    delete_kb,
    delete_kb_document,
    get_kb,
    list_kb_documents,
    list_knowledge_bases,
    save_kb_document,
)
from etl.load.ingest import ingest_kb

# ── App setup ────────────────────────────────────────────────────────────────

configure_logging()
logger = logging.getLogger(__name__)
db.init_db()

DEFAULT_USER_ID = "shonku_user"  # single-user app, no auth — one fixed memory owner

try:
    memory_manager: Any = get_memory_manager()
except Exception:
    # A memory backend hiccup (e.g. Chroma failing to init) shouldn't take
    # the whole backend down — chat just runs without memory recall/storage.
    logger.exception("memory manager unavailable at startup, continuing without it")
    memory_manager = None

app = FastAPI(title="DocQA Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request models ───────────────────────────────────────────────────────────


class ChatRequest(BaseModel):
    """Body of POST /chat."""

    conversation_id: int
    message: str
    mode: Literal["instant", "deep"] = "instant"


class CreateConversationRequest(BaseModel):
    """Body of POST /conversations."""

    agent_type: str
    source_type: str
    source_ref: str


def _validate_source(agent_type: str, source_type: str, source_ref: str) -> None:
    if agent_type != "docqa":
        raise HTTPException(status_code=400, detail=f"Unknown agent_type: {agent_type}")
    if source_type != "kb":
        raise HTTPException(status_code=400, detail="docqa requires source_type='kb'")
    try:
        get_kb(source_ref)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ── Knowledge bases ──────────────────────────────────────────────────────────


@app.get("/kbs")
def list_kbs() -> list[dict]:
    """List knowledge bases."""
    return [{"slug": kb.slug, "name": kb.name, "description": kb.description} for kb in list_knowledge_bases()]


class CreateKbRequest(BaseModel):
    """Body of POST /kbs."""

    name: str
    description: str = ""
    slug: str | None = None


@app.post("/kbs")
def create_kb_endpoint(req: CreateKbRequest) -> dict:
    """Create a knowledge base."""
    try:
        kb = create_kb(req.name, req.description, req.slug)
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"slug": kb.slug, "name": kb.name, "description": kb.description}


@app.delete("/kbs/{slug}")
def delete_kb_endpoint(slug: str) -> dict:
    """Delete a knowledge base and its index."""
    try:
        delete_kb(slug)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True}


@app.get("/kbs/{slug}/documents")
def list_kb_documents_endpoint(slug: str) -> list[dict]:
    """List a knowledge base's source documents."""
    try:
        return list_kb_documents(slug)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/kbs/{slug}/documents")
async def upload_kb_document_endpoint(slug: str, file: UploadFile = File(...)) -> dict:
    """Upload a source document into a knowledge base."""
    try:
        filename = save_kb_document(slug, file.filename or "", await file.read())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"filename": filename}


@app.delete("/kbs/{slug}/documents/{filename}")
def delete_kb_document_endpoint(slug: str, filename: str) -> dict:
    """Delete a source document from a knowledge base."""
    try:
        delete_kb_document(slug, filename)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ok": True}


@app.post("/kbs/{slug}/ingest")
def ingest_kb_endpoint(slug: str) -> dict:
    """Re-index a knowledge base (incremental)."""
    try:
        kb = get_kb(slug)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ingest_kb(kb)


# ── Conversations ────────────────────────────────────────────────────────────


@app.post("/conversations")
def create_conversation(req: CreateConversationRequest) -> dict | None:
    """Create a conversation bound to one agent and source."""
    _validate_source(req.agent_type, req.source_type, req.source_ref)
    conversation_id = db.create_conversation(req.agent_type, req.source_type, req.source_ref)
    return db.get_conversation(conversation_id)


@app.get("/conversations")
def list_conversations(
    agent_type: str | None = None, source_type: str | None = None, source_ref: str | None = None
) -> list[dict]:
    """List conversations, optionally filtered."""
    return db.list_conversations(agent_type, source_type, source_ref)


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: int) -> dict:
    """Return one conversation."""
    conversation = db.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail=f"Unknown conversation: {conversation_id}")
    return conversation


@app.get("/conversations/{conversation_id}/messages")
def get_conversation_messages(conversation_id: int) -> list[dict]:
    """Return a conversation's messages."""
    if db.get_conversation(conversation_id) is None:
        raise HTTPException(status_code=404, detail=f"Unknown conversation: {conversation_id}")
    return db.get_messages(conversation_id)


# ── Chat ─────────────────────────────────────────────────────────────────────


def _store_memory_background(user_message: str, assistant_message: str, scope: MemoryScope) -> None:
    """Run the extract->update->store memory pipeline off the request thread.

    Keeps memory storage from adding latency to the streamed chat response.
    """
    try:
        result = memory_manager.add(user_message, assistant_message, scope)
        logger.info("memory stored user_id=%s %s", scope.user_id, result.summary())
    except Exception:
        logger.exception("memory storage failed user_id=%s", scope.user_id)


@app.post("/chat")
def chat(req: ChatRequest) -> StreamingResponse:
    """Stream the agent's answer to a chat message as server-sent events.

    Stores the user message and the final answer, injects recalled memories, and stores new
    memories in the background after the answer completes.
    """
    conversation = db.get_conversation(req.conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail=f"Unknown conversation: {req.conversation_id}")
    agent_type = conversation["agent_type"]
    source_type = conversation["source_type"]
    source_ref = conversation["source_ref"]

    logger.info(
        "chat request conversation_id=%d agent_type=%s source_type=%s source_ref=%s mode=%s message_len=%d",
        req.conversation_id,
        agent_type,
        source_type,
        source_ref,
        req.mode,
        len(req.message),
    )

    db.append_message(req.conversation_id, "user", req.message)
    db.set_title_if_unset(req.conversation_id, req.message)
    messages = [{"role": m["role"], "content": m["content"]} for m in db.get_messages(req.conversation_id)]

    memory_scope = MemoryScope(user_id=DEFAULT_USER_ID, agent_id=agent_type, run_id=str(req.conversation_id))
    memory_context = memory_manager.get_context(req.message, memory_scope) if memory_manager else ""

    if agent_type != "docqa":
        raise HTTPException(status_code=400, detail=f"Unknown agent_type: {agent_type}")
    citations = CitationLog()
    trace = Trace("chat", conversation_id=req.conversation_id, kb=source_ref, mode=req.mode)

    def event_stream() -> Iterator[str]:
        start = time.monotonic()
        chunk_count = 0
        parts: list[str] = []
        try:
            for text in stream_answer(
                source_ref, messages, mode=req.mode, memory_context=memory_context, citations=citations, trace=trace
            ):
                chunk_count += 1
                parts.append(text)
                yield f"data: {json.dumps({'delta': text})}\n\n"
            full_text = "".join(parts)
            if full_text:
                db.append_message(req.conversation_id, "assistant", full_text)
                if memory_manager:
                    threading.Thread(
                        target=_store_memory_background,
                        args=(req.message, full_text, memory_scope),
                        daemon=True,
                    ).start()
            logger.info(
                "chat response conversation_id=%d agent_type=%s chunks=%d chars=%d duration=%.2fs",
                req.conversation_id,
                agent_type,
                chunk_count,
                len(full_text),
                time.monotonic() - start,
            )
        except Exception as exc:
            logger.exception("chat stream failed conversation_id=%d agent_type=%s", req.conversation_id, agent_type)
            trace.finish(error=type(exc).__name__)
            yield f"data: {json.dumps({'error': friendly_error(exc, source_ref)})}\n\n"
        record_trace(trace)
        yield f"data: {json.dumps({'trace': trace.summary()})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ── Observability ────────────────────────────────────────────────────────────


@app.get("/traces")
def list_traces(limit: int = 50, conversation_id: int | None = None, mode: str | None = None) -> list[dict]:
    """Most recent chat traces (latency, searches, model calls, tokens, cost), newest first."""
    filters: dict[str, Any] = {}
    if conversation_id is not None:
        filters["conversation_id"] = conversation_id
    if mode is not None:
        filters["mode"] = mode
    return read_traces(limit=limit, **filters)


@app.get("/traces/summary")
def traces_summary(limit: int = 500) -> dict:
    """p50/p95 latency, average tokens and cost over recent traces, overall and per mode."""
    return summarize_traces(read_traces(limit=limit))
