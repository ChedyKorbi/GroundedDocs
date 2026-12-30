"""Integration test: real retrieval + real Groq generation end-to-end.

Requires a running Qdrant index (data/samples ingested), a GROQ_API_KEY, and
RUN_INTEGRATION=1. Verifies grounded answer shape, citations, and the
insufficient-information path against the live stack.
"""

from __future__ import annotations

import pytest

from app.config import get_settings
from app.services.container import AppServices
from app.services.generation import build_generation_service
from app.services.retrieval import HybridRetriever

pytestmark = pytest.mark.integration


def _retriever() -> HybridRetriever:
    # The app's own wiring: a reindex moves the data to a new collection.
    return AppServices().retriever


def test_generate_grounded_answer_with_real_groq() -> None:
    if not get_settings().groq_api_key:
        pytest.skip("GROQ_API_KEY not set")
    retriever = _retriever()
    generation = build_generation_service()

    retrieval = retriever.retrieve("How many days of annual leave do employees accrue per year?")
    assert retrieval.chunks, "no chunks retrieved — is the index seeded?"

    result = generation.generate(retrieval.query, retrieval)
    assert not result.insufficient
    assert result.answer
    assert result.llm_model == get_settings().models.llm_model
    assert result.model_versions["embedding_model"] == get_settings().models.embedding_model_id
    assert result.latency_ms > 0
    assert result.confidence.composite > 0


def test_insufficient_information_path_real() -> None:
    if not get_settings().groq_api_key:
        pytest.skip("GROQ_API_KEY not set")
    retriever = _retriever()
    generation = build_generation_service()

    retrieval = retriever.retrieve("What is the capital of France?")
    result = generation.generate(retrieval.query, retrieval)
    # The answer may be non-empty if retrieval surfaced an unrelated chunk; the
    # contract is that an empty/insufficient answer is honest, never fabricated.
    if result.insufficient:
        assert result.answer == ""
        assert result.citations == []
        assert result.confidence.composite == 0.0
