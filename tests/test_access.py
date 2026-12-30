"""Access rights: labels on documents, groups on keys, enforced in every search path."""

from __future__ import annotations

import uuid

import pytest
from qdrant_client import QdrantClient

from app.access import ADMIN, EVERYTHING, Principal, parse_access
from app.api.auth import resolve_principal
from app.config import Settings
from app.core.ingestion.dedup import Deduplicator
from app.core.retrieval.sparse import SparseIndex
from app.services.ingestion import IngestionPipeline
from app.services.loaders import load_document
from app.services.retrieval import HybridRetriever
from app.store.base import VectorPoint
from app.store.qdrant import QdrantStore

HR = Principal(groups=frozenset({"hr"}))
SALES = Principal(groups=frozenset({"sales"}))
NOBODY = Principal()


@pytest.fixture
def retriever(tmp_path, store, embedder) -> HybridRetriever:
    pipeline = IngestionPipeline(
        embedder=embedder, store=store, dedup=Deduplicator(store=store, threshold=0.95)
    )
    (tmp_path / "salaries.md").write_text(
        "---\naccess: HR, legal\n---\n# Salary bands\n\nThe salary band for engineers is B4.",
        encoding="utf-8",
    )
    (tmp_path / "handbook.md").write_text(
        "# Salary review\n\nThe salary review takes place every January.", encoding="utf-8"
    )
    for name in ("Parking", "Travel", "Printers"):  # BM25 needs a few unrelated texts
        (tmp_path / f"{name}.md").write_text(f"# {name}\n\n{name} desk.", encoding="utf-8")
    pipeline.ingest_directory(tmp_path)
    sparse = SparseIndex()
    sparse.build(store.all_points())
    return HybridRetriever(store=store, embedder=embedder, sparse=sparse)


@pytest.mark.parametrize("mode", [{}, {"dense_only": True}, {"sparse_only": True}])
@pytest.mark.parametrize(
    ("caller", "expected"),
    [
        (HR, {"handbook", "salaries"}),
        (EVERYTHING, {"handbook", "salaries"}),
        (SALES, {"handbook"}),
        (NOBODY, {"handbook"}),
    ],
)
def test_search_only_returns_what_the_caller_may_read(retriever, caller, expected, mode) -> None:
    result = retriever.retrieve("What is the salary band for engineers?", principal=caller, **mode)
    found = {c.metadata["source"] for c in result.chunks} - {"Parking", "Travel", "Printers"}
    assert found == expected


def test_label_is_removed_from_the_text(tmp_path) -> None:
    path = tmp_path / "a.md"
    path.write_text("---\ntitle: x\naccess: [hr]\n---\nBody.", encoding="utf-8")
    segment = load_document(path)[0]
    assert segment.access == ["hr"]
    assert segment.text == "Body."


def test_front_matter_without_a_label_is_left_alone(tmp_path) -> None:
    path = tmp_path / "a.md"
    path.write_text("---\ntitle: x\n---\nBody.", encoding="utf-8")
    segment = load_document(path)[0]
    assert segment.access == []
    assert "title: x" in segment.text


def test_empty_label_fails_closed() -> None:
    assert parse_access("  , ") == [ADMIN]
    assert not HR.can_read({"access": [ADMIN]})
    assert EVERYTHING.can_read({"access": [ADMIN]})


def test_copy_with_other_readers_is_not_a_duplicate(tmp_path, store, embedder) -> None:
    """Skipping it would hide the text from callers who cannot see the first copy."""
    pipeline = IngestionPipeline(
        embedder=embedder, store=store, dedup=Deduplicator(store=store, threshold=0.95)
    )
    path = tmp_path / "a.md"
    path.write_text("Office opens at nine.", encoding="utf-8")
    pipeline.ingest_file(path, access=["hr"])
    copy = tmp_path / "b.md"
    copy.write_text("Office opens at nine.", encoding="utf-8")
    assert pipeline.ingest_file(copy).inserted == 1


def test_nobody_can_search_a_quarantined_document() -> None:
    held = {"quarantined": True, "access": []}
    assert not EVERYTHING.can_retrieve(held)
    assert EVERYTHING.can_read(held)


def test_keys_resolve_to_callers() -> None:
    settings = Settings(api_key="root", access_keys={"k-hr": ["HR"], "k-admin": ["*"]})
    assert resolve_principal(settings, "root") == EVERYTHING
    assert resolve_principal(settings, "k-admin") == EVERYTHING
    assert resolve_principal(settings, "k-hr") == HR
    assert resolve_principal(settings, "wrong") is None
    assert resolve_principal(settings, None) is None
    assert resolve_principal(Settings(api_key=None, access_keys={}), None) == EVERYTHING


def test_model_names_can_be_set_from_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("GROUNDEDDOCS_MODELS_LLM_MODEL", "some/model")
    monkeypatch.setenv("GROUNDEDDOCS_ACCESS_KEYS", '{"k": ["hr"]}')
    settings = Settings()
    assert settings.models.llm_model == "some/model"
    assert settings.models.judge_model == "openai/gpt-oss-20b"
    assert settings.access_keys == {"k": ["hr"]}


def test_qdrant_applies_the_same_rules() -> None:
    client = QdrantClient(":memory:")
    store = QdrantStore(collection="t", vector_size=2, client=client)
    store.ensure_collection()
    rows = {"open": {}, "empty": {"access": []}, "hr": {"access": ["hr"]}}
    rows["held"] = {"access": [], "quarantined": True}
    store.upsert(
        [
            VectorPoint(id=str(uuid.uuid4()), vector=[1.0, 0.0], payload={"document_id": k, **v})
            for k, v in rows.items()
        ]
    )

    def seen(caller: Principal) -> set[str]:
        hits = store.search([1.0, 0.0], principal=caller)
        return {h.payload["document_id"] for h in hits}

    assert seen(HR) == {"open", "empty", "hr"}
    assert seen(EVERYTHING) == {"open", "empty", "hr"}
    assert seen(SALES) == seen(NOBODY) == {"open", "empty"}
    store.release_document("held")
    assert "held" in seen(NOBODY)
