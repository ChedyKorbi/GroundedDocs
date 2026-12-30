"""The service container on an empty Qdrant database, as on a first boot."""

from __future__ import annotations

import pytest
from qdrant_client import QdrantClient

from app.config import ModelRegistry, Settings
from app.services import container
from app.services.container import AppServices


@pytest.fixture
def services(monkeypatch, tmp_path, embedder) -> AppServices:
    client = QdrantClient(":memory:")
    monkeypatch.setattr(container, "QdrantClient", lambda **_kw: client)
    monkeypatch.setattr(container, "EmbeddingService", lambda **_kw: embedder)
    monkeypatch.setattr(AppServices, "_make_reranker", staticmethod(lambda: None))
    size = len(embedder.embed_queries(["x"])[0])
    return AppServices(
        Settings(
            groq_api_key="unused",
            querylog_path=str(tmp_path / "log.db"),
            models=ModelRegistry(embedding_dim=size),
        )
    )


def test_starts_empty_then_seeds_and_searches(services) -> None:
    assert services.retriever.retrieve("annual leave").chunks == []
    services.seed_samples()
    assert services.store.count() > 0
    assert services.retriever.retrieve("annual leave").chunks


def test_deleting_every_document_leaves_a_working_index(services) -> None:
    services.seed_samples()
    for document in services.documents():
        services.store.delete_by_document(document["document_id"])
    services.refresh_sparse()
    assert services.retriever.retrieve("annual leave").chunks == []
