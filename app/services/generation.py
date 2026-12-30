"""Grounded generation service.

Pipeline: retrieval result -> grounded prompt -> LLM answer -> sentence/citation
parsing -> one verification call for all claims (LLM judge) -> gate -> confidence.
Only sentences a cited passage supports are returned; when none is left, or the
model finds no answer, the result is an honest "insufficient" instead of a guess.
 Model versions are stamped on every result for traceability.
"""

from __future__ import annotations

import json
import time
from typing import Any

from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.core.generation.citations import (
    has_unsafe_link,
    normalize_answer,
    sentence_citations,
    split_sentences,
    strip_citation_markers,
)
from app.core.generation.confidence import ConfidenceBreakdown, score_confidence
from app.core.generation.prompts import (
    GROUNDED_SYSTEM_PROMPT,
    INSUFFICIENT_SENTINEL,
    PARTIAL_SENTINEL,
    VERIFY_SCHEMA,
    VERIFY_SYSTEM_PROMPT,
    build_grounded_user_prompt,
    build_verify_prompt,
)
from app.logging import get_logger
from app.services.llm import LLMClient, LLMResponse, LLMUnavailableError
from app.services.retrieval import RetrievalResult

logger = get_logger("app.services.generation")

PARTIAL_NOTE = "The documents do not cover every part of this question."


class CitationCheck(BaseModel):
    index: int
    chunk_id: str
    supported: bool
    reason: str = ""


class SentenceCheck(BaseModel):
    sentence: str
    checks: list[CitationCheck] = Field(default_factory=list)


class GenerationResult(BaseModel):
    question: str
    answer: str
    insufficient: bool
    partial: bool = False
    withheld_sentences: int = 0
    citations: list[CitationCheck] = Field(default_factory=list)
    sentences: list[SentenceCheck] = Field(default_factory=list)
    confidence: ConfidenceBreakdown = Field(default_factory=ConfidenceBreakdown)
    llm_model: str
    input_tokens: int = 0
    output_tokens: int = 0
    generate_ms: float = 0.0
    verify_ms: float = 0.0
    verify_input_tokens: int = 0
    verify_output_tokens: int = 0
    latency_ms: float = 0.0
    model_versions: dict[str, str] = Field(default_factory=dict)


class GenerationService:
    """Produce grounded, verified answers from retrieved chunks."""

    def __init__(
        self,
        llm: LLMClient,
        context_k: int = 6,
        insufficient_sentinel: str = INSUFFICIENT_SENTINEL,
        verify_llm: LLMClient | None = None,
    ) -> None:
        self.llm = llm
        self.verify_llm = verify_llm or llm
        self.context_k = context_k
        self.sentinel = insufficient_sentinel

    def generate(self, question: str, retrieval: RetrievalResult) -> GenerationResult:
        start = time.perf_counter()

        contexts = [(c.chunk_id, c.text) for c in retrieval.chunks[: self.context_k]]
        user_prompt = build_grounded_user_prompt(question, contexts)
        t_gen = time.perf_counter()
        response = self.llm.complete(GROUNDED_SYSTEM_PROMPT, user_prompt)
        generate_ms = (time.perf_counter() - t_gen) * 1000.0
        answer = normalize_answer(response.text)

        sentences: list[str] = []
        partial = False
        if answer and self.sentinel.upper() not in answer.upper():
            partial = PARTIAL_SENTINEL in answer
            sentences = split_sentences(answer.replace(PARTIAL_SENTINEL, ""))
        if not sentences:
            return self._insufficient(question, response, generate_ms, start)

        passages = {i: text for i, (_id, text) in enumerate(contexts, start=1)}
        chunk_ids = {i: chunk_id for i, (chunk_id, _text) in enumerate(contexts, start=1)}
        cited = [[i for i in sentence_citations(s) if i in passages] for s in sentences]

        t_verify = time.perf_counter()
        verdicts, verify_tokens = self._verify(sentences, cited, passages, chunk_ids)
        verify_ms = (time.perf_counter() - t_verify) * 1000.0

        # The gate: a sentence reaches the user only when a cited passage supports it.
        kept: list[int] = []
        for i, sentence in enumerate(sentences):
            unsafe = has_unsafe_link(sentence, [passages[n] for n in cited[i]])
            if any(c.supported for c in verdicts[i]) and not unsafe:
                kept.append(i)
        withheld = len(sentences) - len(kept)
        timing: dict[str, Any] = {
            "verify_ms": round(verify_ms, 2),
            "verify_input_tokens": verify_tokens[0],
            "verify_output_tokens": verify_tokens[1],
        }
        if not kept:
            logger.warning("answer_withheld", extra={"sentences": len(sentences)})
            return self._insufficient(
                question, response, generate_ms, start, withheld_sentences=withheld, **timing
            )

        by_index: dict[int, list[CitationCheck]] = {}
        for i in kept:
            for check in verdicts[i]:
                by_index.setdefault(check.index, []).append(check)
        citations = [
            CitationCheck(
                index=index,
                chunk_id=chunk_ids[index],
                supported=all(c.supported for c in checks),
                reason="; ".join(c.reason for c in checks if c.reason),
            )
            for index, checks in sorted(by_index.items())
        ]
        # Scored on everything the model wrote, so a removed sentence lowers confidence.
        confidence = score_confidence(
            answer_sentences=sentences,
            supported_indices={c.index for c in citations if c.supported},
            # 0 is no passage number, so a removed sentence counts as unsupported.
            sentence_citations_map={
                i: c if i in kept else [0] * len(c) for i, c in enumerate(cited) if c
            },
            dense_scores={
                i: float(c.dense_score or 0.0)
                for i, c in enumerate(retrieval.chunks[: self.context_k], start=1)
            },
            insufficient=False,
        )

        final = " ".join(sentences[i] for i in kept)
        if partial:
            final = f"{final} {PARTIAL_NOTE}"
        result = GenerationResult(
            question=question,
            answer=final,
            insufficient=False,
            partial=partial,
            withheld_sentences=withheld,
            citations=citations,
            sentences=[
                SentenceCheck(sentence=strip_citation_markers(sentences[i]), checks=verdicts[i])
                for i in kept
            ],
            confidence=confidence,
            llm_model=self.llm.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            generate_ms=round(generate_ms, 2),
            latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            model_versions=_model_versions(),
            **timing,
        )
        logger.info(
            "generation",
            extra={
                "insufficient": False,
                "sentences": len(sentences),
                "withheld": withheld,
                "citations": len(citations),
                "supported": sum(1 for c in citations if c.supported),
                "confidence": confidence.composite,
                "latency_ms": result.latency_ms,
                "tokens": response.total_tokens,
            },
        )
        return result

    def _insufficient(
        self,
        question: str,
        response: LLMResponse,
        generate_ms: float,
        start: float,
        **extra: Any,
    ) -> GenerationResult:
        return GenerationResult(
            question=question,
            answer="",
            insufficient=True,
            llm_model=self.llm.model,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            generate_ms=round(generate_ms, 2),
            latency_ms=round((time.perf_counter() - start) * 1000.0, 2),
            model_versions=_model_versions(),
            **extra,
        )

    def _verify(
        self,
        sentences: list[str],
        cited: list[list[int]],
        passages: dict[int, str],
        chunk_ids: dict[int, str],
    ) -> tuple[list[list[CitationCheck]], tuple[int, int]]:
        """Check every cited sentence in one call. Anything unclear counts as unsupported."""
        order = [i for i, indices in enumerate(cited) if indices]
        checks: list[list[CitationCheck]] = [[] for _ in sentences]
        if not order:
            return checks, (0, 0)
        used = {n: passages[n] for i in order for n in cited[i]}
        prompt = build_verify_prompt(
            [(strip_citation_markers(sentences[i]), cited[i]) for i in order], used
        )
        tokens = (0, 0)
        verdicts: dict[int, dict[str, Any]] = {}
        fallback = "no verdict returned"
        try:
            response = self.verify_llm.complete(
                VERIFY_SYSTEM_PROMPT, prompt, json_schema=VERIFY_SCHEMA
            )
            tokens = (response.input_tokens, response.output_tokens)
            verdicts = {v["claim"]: v for v in json.loads(response.text)["claims"]}
        except LLMUnavailableError:
            raise  # an outage is an error, not a finding about the answer
        except Exception as exc:  # noqa: BLE001
            logger.warning("verification_failed", extra={"error": str(exc)})
            fallback = "verification call failed"
        for number, i in enumerate(order, start=1):
            verdict = verdicts.get(number, {})
            backing = verdict.get("passages", []) if verdict.get("supported") is True else []
            checks[i] = [
                CitationCheck(
                    index=n,
                    chunk_id=chunk_ids[n],
                    supported=n in backing,
                    reason=str(verdict.get("reason", fallback)),
                )
                for n in cited[i]
            ]
        return checks, tokens


def _model_versions() -> dict[str, str]:
    settings = get_settings()
    return {
        "llm_provider": settings.models.llm_provider,
        "llm_model": settings.models.llm_model,
        "embedding_model": settings.models.embedding_model_id,
        "reranker": settings.models.reranker_cross_encoder_id,
    }


def build_generation_service(settings: Settings | None = None) -> GenerationService:
    """Construct the generation service from settings (single wiring point)."""
    settings = settings or get_settings()
    if not settings.effective_groq_keys:
        raise RuntimeError("GROQ_API_KEY required for generation")
    llm = LLMClient(
        api_keys=settings.effective_groq_keys,
        model=settings.models.llm_model,
        temperature=settings.generation_temperature,
        max_tokens=settings.generation_max_tokens,
        reasoning_effort=settings.generation_reasoning_effort,
    )
    return GenerationService(
        llm=llm,
        verify_llm=build_judge_llm(settings),
        context_k=settings.generation_context_k,
    )


def build_judge_llm(settings: Settings) -> LLMClient:
    """The smaller model that verifies citations and scores evaluations."""
    return LLMClient(
        api_keys=settings.effective_groq_keys,
        model=settings.models.judge_model,
        temperature=0.0,
        max_tokens=settings.generation_max_tokens,
        reasoning_effort="low",
    )
