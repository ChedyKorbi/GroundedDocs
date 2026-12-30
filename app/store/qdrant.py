"""Qdrant-backed vector store.

Wraps qdrant-client behind the `VectorStore` protocol. Chunk ids are UUIDs
(see `Chunk.new`), which Qdrant accepts directly. Cosine distance is used to
match the normalized embeddings produced by the embedding service.
"""

from __future__ import annotations

from typing import Any

from qdrant_client import QdrantClient, models

from app.access import Principal
from app.logging import get_logger
from app.store.base import SearchHit, VectorPoint

logger = get_logger("app.store.qdrant")


class QdrantStore:
    """Production vector store adapter."""

    def __init__(
        self,
        collection: str,
        vector_size: int,
        url: str | None = None,
        client: QdrantClient | None = None,
        distance: models.Distance = models.Distance.COSINE,
    ) -> None:
        if (url is None) == (client is None):
            raise ValueError("provide exactly one of `url` or `client`")
        self.client = client or QdrantClient(url=str(url))
        self.collection = collection
        self.vector_size = vector_size
        self.distance = distance

    def ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            logger.info("collection_exists", extra={"collection": self.collection})
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(size=self.vector_size, distance=self.distance),
        )
        logger.info(
            "collection_created",
            extra={"collection": self.collection, "vector_size": self.vector_size},
        )

    def upsert(self, points: list[VectorPoint]) -> None:
        if not points:
            return
        self.client.upsert(
            collection_name=self.collection,
            points=[
                models.PointStruct(id=point.id, vector=point.vector, payload=point.payload)
                for point in points
            ],
        )

    def search(
        self,
        vector: list[float],
        limit: int = 10,
        filter_payload: dict[str, Any] | None = None,
        principal: Principal | None = None,
    ) -> list[SearchHit]:
        must: list[Any] = [
            models.FieldCondition(key=key, match=models.MatchValue(value=value))
            for key, value in (filter_payload or {}).items()
        ]
        must_not: list[Any] = []
        if principal is not None:
            must_not.append(
                models.FieldCondition(key="quarantined", match=models.MatchValue(value=True))
            )
            if not principal.is_admin:
                must.append(_readable_by(principal))
        query_filter = models.Filter(must=must, must_not=must_not) if must or must_not else None
        response = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            limit=limit,
            query_filter=query_filter,
            with_payload=True,
        )
        return [
            SearchHit(id=point.id, score=float(point.score), payload=point.payload or {})
            for point in response.points
        ]

    def count(self) -> int:
        return self.client.count(collection_name=self.collection).count

    def all_points(self) -> list[VectorPoint]:
        points = self.client.scroll(
            collection_name=self.collection,
            limit=10000,
            with_vectors=False,
            with_payload=True,
        )[0]
        return [
            VectorPoint(id=str(point.id), vector=[], payload=point.payload or {})
            for point in points
        ]

    def delete_by_document(self, document_id: str) -> bool:
        result = self.client.delete(
            collection_name=self.collection, points_selector=_document_selector(document_id)
        )
        logger.info("deleted_document_chunks", extra={"document_id": document_id})
        return bool(result)

    def release_document(self, document_id: str) -> None:
        self.client.set_payload(
            collection_name=self.collection,
            payload={"quarantined": False},
            points=_document_selector(document_id),
        )
        logger.info("released_document", extra={"document_id": document_id})


def _document_selector(document_id: str) -> models.FilterSelector:
    condition = models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))
    return models.FilterSelector(filter=models.Filter(must=[condition]))


def _readable_by(principal: Principal) -> models.Filter:
    """Unlabelled chunks, or chunks sharing a group with the caller."""
    return models.Filter(
        should=[
            models.IsEmptyCondition(is_empty=models.PayloadField(key="access")),
            models.FieldCondition(
                key="access", match=models.MatchAny(any=sorted(principal.groups))
            ),
        ]
    )
