"""LLM-as-judge for answer quality: is a claim supported, by which citations, is the answer right.

The judge is a separate model call per claim (and one per answer for correctness) with a
structured reply, temperature 0. Its verdicts are only as good as its agreement with a human,
so `evals/calibration.py` measures that on a hand-labelled sample before the numbers are trusted.
"""

from typing import Literal, Protocol

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from ai.config import get_settings
from ai.observability import Trace, TraceCallback

# ── Verdicts ─────────────────────────────────────────────────────────────────

Support = Literal["yes", "partial", "no"]
SUPPORT_SCORE: dict[str, float] = {"yes": 1.0, "partial": 0.5, "no": 0.0}
CORRECT_SCORE: dict[str, float] = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

MAX_PASSAGES = 15
MAX_PASSAGE_CHARS = 1500


class ClaimVerdict(BaseModel):
    """Judge's view of one claim from an answer."""

    supported: Support = Field(description="Do the passages, taken together, support the claim?")
    supporting_citations: list[int] = Field(
        default_factory=list, description="Numbers of the given passages that support the claim on their own."
    )
    reason: str = Field(default="", description="One short sentence.")


class CorrectnessVerdict(BaseModel):
    """Judge's view of a whole answer against the reference answer."""

    verdict: Literal["correct", "partial", "incorrect"]
    reason: str = ""


class Judge(Protocol):
    """Anything that can judge claims and answers (the LLM judge, or a fake in tests)."""

    def judge_claim(self, claim: str, passages: dict[int, str]) -> ClaimVerdict:
        """Judge whether `passages` support `claim`."""
        ...

    def judge_answer(self, question: str, reference: str, answer: str) -> CorrectnessVerdict:
        """Judge `answer` against the `reference` answer."""
        ...


# ── Prompts ──────────────────────────────────────────────────────────────────

_CLAIM_PROMPT = """You check whether a claim from an AI answer is supported by source passages.

Claim:
{claim}

Passages (numbered):
{passages}

Rules:
- "yes": every fact in the claim is stated in or directly follows from the passages.
- "partial": some facts are supported and some are not.
- "no": the passages do not support the claim, or contradict it.
- supporting_citations: the passage numbers that, on their own, support the claim (may be empty).
- Judge only against the passages, not your own knowledge. Numbers must match exactly (rounding is fine)."""

_ANSWER_PROMPT = """Compare an AI answer with a reference answer to the same question.

Question: {question}

Reference answer: {reference}

AI answer: {answer}

"correct": it gives the reference's key facts and nothing that contradicts them.
"partial": some key facts right, some missing or wrong. "incorrect": the key facts are wrong or absent.
Ignore style, length and citation markers."""


def format_passages(passages: dict[int, str]) -> str:
    """Numbered, truncated passages for a judge prompt (at most MAX_PASSAGES)."""
    items = sorted(passages.items())[:MAX_PASSAGES]
    return "\n\n".join(f"[{n}] {text[:MAX_PASSAGE_CHARS]}" for n, text in items)


# ── LLM judge ────────────────────────────────────────────────────────────────


class LLMJudge:
    """Judge backed by an OpenRouter model; its own token use and cost go on `trace`."""

    def __init__(self, model: str | None = None, trace: Trace | None = None) -> None:
        settings = get_settings()
        self.model = model or settings.eval_judge_model
        self.trace = trace or Trace("judge", model=self.model)
        llm = ChatOpenAI(
            model=self.model,
            api_key=settings.require_api_key(),
            base_url=settings.openrouter_base_url,
            temperature=0,
        )
        self._claim = llm.with_structured_output(ClaimVerdict, method="function_calling")
        self._answer = llm.with_structured_output(CorrectnessVerdict, method="function_calling")
        self._config = {"callbacks": [TraceCallback(self.trace)]}

    def judge_claim(self, claim: str, passages: dict[int, str]) -> ClaimVerdict:
        """Judge whether `passages` support `claim`."""
        if not passages:
            return ClaimVerdict(supported="no", reason="no passages retrieved")
        prompt = _CLAIM_PROMPT.format(claim=claim, passages=format_passages(passages))
        verdict = self._claim.invoke(prompt, config=self._config)  # type: ignore[arg-type]
        if not isinstance(verdict, ClaimVerdict):
            raise TypeError(f"judge returned {type(verdict).__name__}, expected ClaimVerdict")
        verdict.supporting_citations = [n for n in verdict.supporting_citations if n in passages]
        return verdict

    def judge_answer(self, question: str, reference: str, answer: str) -> CorrectnessVerdict:
        """Judge `answer` against the `reference` answer."""
        prompt = _ANSWER_PROMPT.format(question=question, reference=reference, answer=answer)
        verdict = self._answer.invoke(prompt, config=self._config)  # type: ignore[arg-type]
        if not isinstance(verdict, CorrectnessVerdict):
            raise TypeError(f"judge returned {type(verdict).__name__}, expected CorrectnessVerdict")
        return verdict
