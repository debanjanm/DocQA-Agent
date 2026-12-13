"""Memory pipeline: extract facts from a turn, format recalled memories for injection.

Ported from AIF-Remembrane's
pipeline/{extractor,synthesizer}.py (its LLM update-decision stage was dropped — see MemoryManager's
similarity replace). Uses the same sync ChatOpenAI client the docqa agent uses for OpenRouter, called directly
instead of through create_deep_agent.
"""

import json
import logging
import os
from datetime import datetime

from langchain_openai import ChatOpenAI

from ai.memory.models import ExtractedFact, MemoryScope, ScoredMemory

logger = logging.getLogger(__name__)


def _get_model() -> ChatOpenAI:
    return ChatOpenAI(
        model=os.environ.get("LLM_MODEL", "openai/gpt-5.4-nano"),
        api_key=os.environ["OPENROUTER_API_KEY"],  # type: ignore[arg-type]
        base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
    )


def _complete_json(messages: list[dict], temperature: float) -> dict:
    model = _get_model()
    response = model.invoke(messages, temperature=temperature)
    text = response.content if isinstance(response.content, str) else str(response.content)
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())


_EXTRACT_SYSTEM_PROMPT = """You are a memory extraction assistant for an AI agent system.

Your task is to analyze a conversation and extract key facts worth remembering long-term.
These are facts about the USER — their preferences, biographical details, goals, skills,
relationships, and any other information that would help an AI assistant serve them better
in future conversations.

Rules:
- Only extract facts with lasting relevance (skip pleasantries, filler, or one-time requests)
- Only record facts about the USER as a person: name, role, expertise, preferences, goals, constraints.
  NEVER record what a knowledge base or document contains, what the assistant said or can do, or what the
  user asked about in this conversation — a question is not a fact about the user.
- Write each fact as a concise, standalone third-person statement about the user
  (e.g. "The user prefers Python over Java" not "I like Python")
- IMPORTANT: If the user corrects or updates previously stated information (e.g. "actually my name is X",
  "I meant Y", "I misspelled — it's Z"), extract the CORRECTED fact. Corrections are high-value facts.
- Assign confidence: 1.0 = stated explicitly, 0.8 = strongly implied, 0.6 = inferred
- If the conversation has no memorable facts (e.g. it's just a greeting, or the user asked what you
  know about them and nothing new was actually said), return an EMPTY facts list. Do not invent a fact
  just to have something to return.

Return ONLY valid JSON in this exact schema:
{
  "facts": [
    {
      "content": "<fact as a statement>",
      "confidence": <0.0 to 1.0>
    }
  ]
}

If there are no memorable facts, return {"facts": []}.

Below are two EXAMPLES showing the expected input/output shape. They are reference material only —
NOT part of any real conversation. Never extract a fact from the example text itself; only extract
facts from the actual conversation given in the user's message, which follows after "Conversation:".

Example 1 — input:
Conversation:
User: I'm a backend engineer at a startup in Berlin. I mostly work with Python and FastAPI.
Assistant: That's great! Do you use any databases?
User: Yes, PostgreSQL mostly. I hate dealing with ORMs though.

Example 1 — output:
{"facts": [
  {"content": "The user is a backend engineer at a startup in Berlin.", "confidence": 1.0},
  {"content": "The user primarily works with Python and FastAPI.", "confidence": 1.0},
  {"content": "The user uses PostgreSQL as their primary database.", "confidence": 1.0},
  {"content": "The user dislikes working with ORMs.", "confidence": 1.0}
]}

Example 2 — input:
Conversation:
User: Sorry, I misspelled my name earlier — it's Sarah Connor, not Sara Connor.
Assistant: No problem, Sarah Connor!

Example 2 — output:
{"facts": [
  {"content": "The user's name is Sarah Connor.", "confidence": 1.0}
]}
"""

# Guards against the model echoing example content as if it were a real
# extracted fact (observed live on a nano-tier model) — reject any fact that
# matches an example's output verbatim, even though the prompt above now also
# tells it not to.
_EXAMPLE_FACT_CONTENTS = frozenset(
    {
        "the user is a backend engineer at a startup in berlin.",
        "the user primarily works with python and fastapi.",
        "the user uses postgresql as their primary database.",
        "the user dislikes working with orms.",
        "the user's name is sarah connor.",
    }
)


def extract_facts(user_message: str, assistant_message: str, scope: MemoryScope) -> list[ExtractedFact]:
    """Extract memorable facts from one user/assistant exchange."""
    conversation_text = f"User: {user_message}\nAssistant: {assistant_message}"
    llm_messages = [
        {"role": "system", "content": _EXTRACT_SYSTEM_PROMPT},
        {"role": "user", "content": f"Conversation:\n{conversation_text}\n\nExtract memorable facts."},
    ]
    try:
        result = _complete_json(llm_messages, temperature=0.1)
        raw_facts = result.get("facts", [])
    except Exception as e:
        logger.warning("memory extraction failed, skipping user_id=%s error=%s", scope.user_id, e)
        return []

    facts: list[ExtractedFact] = []
    for item in raw_facts:
        try:
            content = item["content"]
            if content.strip().lower() in _EXAMPLE_FACT_CONTENTS:
                logger.warning("dropped extracted fact matching a few-shot example verbatim user_id=%s", scope.user_id)
                continue
            facts.append(
                ExtractedFact(
                    content=content,
                    confidence=float(item.get("confidence", 1.0)),
                )
            )
        except (KeyError, ValueError):
            continue
    logger.info("extracted facts count=%d user_id=%s", len(facts), scope.user_id)
    return facts


_CONTEXT_HEADER = (
    "## Background about this user (personal context only — never a source for answers; "
    "always answer from the knowledge base search)\n"
)


def synthesize(scored_memories: list[ScoredMemory], max_memories: int = 10, min_score: float = 0.4) -> str:
    """Format scored memories into an LLM-injectable context block."""
    filtered = [sm for sm in scored_memories if sm.score >= min_score]
    if not filtered:
        return ""
    ordered = sorted(
        filtered,
        key=lambda sm: (round(sm.score, 1), sm.memory.metadata.updated_at or datetime.min),
        reverse=True,
    )
    lines = [_CONTEXT_HEADER]
    for i, sm in enumerate(ordered[:max_memories], 1):
        lines.append(f"{i}. {sm.memory.content}")
    return "\n".join(lines)
