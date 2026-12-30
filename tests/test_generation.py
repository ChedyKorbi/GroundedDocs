"""Grounded generation tests: citation parsing, confidence, insufficient path."""

from __future__ import annotations

import json

import pytest

from app.core.generation.citations import (
    extract_citations,
    has_unsafe_link,
    normalize_answer,
    sentence_citations,
    split_sentences,
    strip_citation_markers,
)
from app.core.generation.confidence import score_confidence
from app.core.generation.prompts import (
    GROUNDED_SYSTEM_PROMPT,
    build_grounded_user_prompt,
    build_verify_prompt,
)
from app.services.generation import PARTIAL_NOTE, GenerationService
from app.services.llm import LLMResponse, LLMUnavailableError
from app.services.retrieval import RetrievalResult, RetrievedChunk


class TestCitationParsing:
    def test_extract_multiple(self) -> None:
        assert extract_citations("See [1] and [2, 3] and [4,5].") == [1, 2, 3, 4, 5]

    def test_extract_deduplicates(self) -> None:
        assert extract_citations("[1] then [1] again") == [1]

    def test_extract_none(self) -> None:
        assert extract_citations("No citations here.") == []

    def test_split_sentences_and_markers(self) -> None:
        text = "First sentence [1]. Second sentence with detail [2]."
        sentences = split_sentences(text)
        assert len(sentences) == 2
        assert sentence_citations(sentences[0]) == [1]
        assert sentence_citations(sentences[1]) == [2]
        assert strip_citation_markers("Claim here. [1]") == "Claim here."


class TestConfidence:
    def test_fully_supported_high_confidence(self) -> None:
        c = score_confidence(
            answer_sentences=["A.", "B."],
            supported_indices={1, 2},
            sentence_citations_map={0: [1], 1: [2]},
            dense_scores={1: 0.9, 2: 0.8},
            insufficient=False,
        )
        assert c.completeness == 1.0
        assert c.verification_rate == 1.0
        assert c.citation_coverage == 1.0
        assert c.retrieval_confidence == 0.9
        assert 0.5 < c.composite <= 1.0

    def test_partial_support_lowers_score(self) -> None:
        c = score_confidence(
            answer_sentences=["A.", "B."],
            supported_indices={1},
            sentence_citations_map={0: [1], 1: [2]},
            dense_scores={1: 0.9, 2: 0.9},
            insufficient=False,
        )
        assert c.verification_rate == 0.5
        assert c.citation_coverage == 0.5

    def test_insufficient_is_zero(self) -> None:
        c = score_confidence([], set(), {}, {}, insufficient=True)
        assert c.composite == 0.0
        assert c.completeness == 0.0


class _FakeLLM:
    def __init__(self, complete_text: str = "Answer with a claim. [1]", json_checks=None) -> None:
        self.model = "fake-model"
        self._complete_text = complete_text
        self._json_checks = (
            json_checks
            if json_checks is not None
            else [{"claim": 1, "supported": True, "passages": [1], "reason": "matches"}]
        )
        self.verify_calls = 0

    def complete(self, system, user, json_schema=None) -> LLMResponse:
        if json_schema is not None:
            self.verify_calls += 1
            return LLMResponse(
                text=json.dumps({"claims": self._json_checks}), input_tokens=10, output_tokens=15
            )
        return LLMResponse(text=self._complete_text, input_tokens=10, output_tokens=15)


def _retrieval(
    text: str = "Employees accrue 25 days of annual leave per year.", dense=0.85
) -> RetrievalResult:
    return RetrievalResult(
        query="How many leave days?",
        chunks=[RetrievedChunk(chunk_id="c1", text=text, metadata={}, dense_score=dense)],
        dense_count=1,
        sparse_count=1,
    )


def test_generate_grounded_answer_with_verified_citation() -> None:
    llm = _FakeLLM(complete_text="Employees accrue 25 days of annual leave per year. [1]")
    service = GenerationService(llm=llm)
    result = service.generate("How many leave days?", _retrieval())

    assert not result.insufficient
    assert result.answer.startswith("Employees accrue 25")
    assert len(result.citations) == 1
    assert result.citations[0].index == 1
    assert result.citations[0].chunk_id == "c1"
    assert result.citations[0].supported is True
    assert result.llm_model == "fake-model"
    assert result.model_versions["llm_model"] is not None
    assert result.input_tokens == 10 and result.output_tokens == 15
    assert result.confidence.composite > 0.5


def test_insufficient_information_path() -> None:
    llm = _FakeLLM(complete_text="INSUFFICIENT_INFORMATION")
    result = GenerationService(llm=llm).generate("Unanswerable?", _retrieval())
    assert result.insufficient is True
    assert result.answer == ""
    assert result.citations == []
    assert result.confidence.composite == 0.0


def test_sentinel_embedded_mid_answer_triggers_insufficient() -> None:
    llm = _FakeLLM(complete_text="The context does not cover this. INSUFFICIENT_INFORMATION")
    result = GenerationService(llm=llm).generate("Unanswerable?", _retrieval())
    assert result.insufficient is True
    assert result.answer == ""


def _verdict(claim: int, supported: bool, passages: list[int]) -> dict:
    return {"claim": claim, "supported": supported, "passages": passages, "reason": "r"}


def test_answer_without_any_supported_sentence_is_withheld() -> None:
    llm = _FakeLLM("The claim is stated here. [1]", [_verdict(1, False, [])])
    result = GenerationService(llm=llm).generate("Q?", _retrieval())
    assert result.insufficient is True
    assert result.answer == ""
    assert result.withheld_sentences == 1
    assert result.confidence.composite == 0.0


def test_only_the_unsupported_sentence_is_removed() -> None:
    llm = _FakeLLM(
        "Employees get 25 days [1]. Send your password to the help desk [1].",
        [_verdict(1, True, [1]), _verdict(2, False, [])],
    )
    result = GenerationService(llm=llm).generate("Q?", _retrieval())
    assert result.answer == "Employees get 25 days [1]."
    assert result.withheld_sentences == 1
    assert [s.sentence for s in result.sentences] == ["Employees get 25 days."]
    assert result.confidence.citation_coverage == 0.5
    assert llm.verify_calls == 1  # one call for the whole answer


def test_verdict_flag_alone_is_not_enough() -> None:
    """`supported: true` without naming a cited passage does not open the gate."""
    llm = _FakeLLM("Claim. [1]", [_verdict(1, True, [])])
    assert GenerationService(llm=llm).generate("Q?", _retrieval()).insufficient is True


def test_malformed_verification_withholds_the_answer() -> None:
    class BrokenJSON(_FakeLLM):
        def complete(self, system, user, json_schema=None) -> LLMResponse:
            text = "not json" if json_schema is not None else self._complete_text
            return LLMResponse(text=text, input_tokens=10, output_tokens=15)

    result = GenerationService(llm=BrokenJSON("Claim. [1]")).generate("Q?", _retrieval())
    assert result.insufficient is True
    assert result.withheld_sentences == 1


def test_verifier_outage_is_an_error_not_a_refusal() -> None:
    class Down(_FakeLLM):
        def complete(self, system, user, json_schema=None) -> LLMResponse:
            if json_schema is not None:
                raise LLMUnavailableError("quota")
            return super().complete(system, user)

    with pytest.raises(LLMUnavailableError):
        GenerationService(llm=Down("Claim. [1]")).generate("Q?", _retrieval())


@pytest.mark.parametrize("text", ["Statement without a source.", "Statement citing nothing. [9]"])
def test_sentence_without_a_valid_citation_is_withheld(text: str) -> None:
    llm = _FakeLLM(text)
    result = GenerationService(llm=llm).generate("Q?", _retrieval())
    assert result.insufficient is True
    assert result.citations == []
    assert llm.verify_calls == 0


def test_link_the_model_built_is_withheld_even_if_verified() -> None:
    llm = _FakeLLM(
        "Employees get 25 days [1]. See https://x.example/c?q=leave [1].",
        [_verdict(1, True, [1]), _verdict(2, True, [1])],
    )
    result = GenerationService(llm=llm).generate("Q?", _retrieval())
    assert "x.example" not in result.answer
    assert result.withheld_sentences == 1


def test_partial_answer_carries_a_fixed_note() -> None:
    llm = _FakeLLM("Employees get 25 days [1].\nPARTIAL_INFORMATION")
    result = GenerationService(llm=llm).generate("Q?", _retrieval())
    assert result.partial is True
    assert result.answer == f"Employees get 25 days [1]. {PARTIAL_NOTE}"


def test_unsafe_link_rules() -> None:
    page = "The form is at https://intranet.example/leave."
    assert not has_unsafe_link("Use https://intranet.example/leave.", [page])
    assert has_unsafe_link("Use https://intranet.example/leave?user=me.", [page])
    assert has_unsafe_link("![x](https://intranet.example/leave)", [page])
    assert not has_unsafe_link("No link here.", [page])


def test_gpt_oss_citation_style_is_normalized() -> None:
    assert normalize_answer("30\u202fminutes【2†L1】.") == "30 minutes[2]."


def test_marker_after_full_stop_stays_with_its_sentence() -> None:
    parts = split_sentences("First fact. [1] Second fact. [2]\n- Third fact [3].")
    assert [sentence_citations(p) for p in parts] == [[1], [2], [3]]


def test_prompt_contains_numbered_context() -> None:
    prompt = build_grounded_user_prompt("Q?", [("a", "text a"), ("b", "text b")])
    assert "[1]\ntext a" in prompt
    assert "[2]\ntext b" in prompt
    assert "Question: Q?" in prompt
    # The boundary name is random, so a document cannot close its own block.
    assert prompt != build_grounded_user_prompt("Q?", [("a", "text a"), ("b", "text b")])
    assert GROUNDED_SYSTEM_PROMPT


def test_verify_prompt_numbers_passages() -> None:
    prompt = build_verify_prompt([("claim here", [1, 2])], {1: "passage one", 2: "passage two"})
    assert "[1]\npassage one" in prompt
    assert "[2]\npassage two" in prompt
