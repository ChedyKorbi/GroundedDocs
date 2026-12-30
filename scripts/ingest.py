"""Ingest one or more documents into the vector index.

Usage:
    uv run python scripts/ingest.py [path_or_directory ...]

Connects to Qdrant (see GROUNDEDDOCS_QDRANT_URL), loads the configured embedding
model, chunks each document, deduplicates, and prints per-file reports.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.access import parse_access
from app.config import get_settings
from app.core.ingestion.dedup import Deduplicator
from app.services.container import resolve_active_collection
from app.services.embeddings import EmbeddingService
from app.services.ingestion import IngestionPipeline, IngestReport
from app.services.safety_scan import build_scanner
from app.store.qdrant import QdrantStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest documents into GroundedDocs.")
    parser.add_argument("paths", nargs="+", type=Path, help="files or directories to ingest")
    parser.add_argument("--no-dedup", action="store_true", help="disable deduplication")
    parser.add_argument("--strategy", default=None, help="override default chunking strategy")
    parser.add_argument("--access", default=None, help="groups that may read them, e.g. hr,legal")
    args = parser.parse_args(argv)
    access = parse_access(args.access) if args.access else None

    settings = get_settings()
    store = QdrantStore(
        collection=resolve_active_collection(settings),
        vector_size=settings.models.embedding_dim,
        url=settings.qdrant_url,
    )
    store.ensure_collection()

    embedder = EmbeddingService(model_id=settings.models.embedding_model_id)
    print(f"embedding model: {embedder.model_id} on {embedder.device}", file=sys.stderr)

    dedup = (
        None
        if args.no_dedup
        else Deduplicator(
            store=store,
            threshold=settings.dedup_threshold,
            mode=settings.dedup_mode,
            scope=settings.dedup_scope,
            top_k=settings.dedup_top_k,
        )
    )

    pipeline = IngestionPipeline(
        embedder=embedder,
        store=store,
        chunk_size=settings.ingestion_chunk_size,
        overlap=settings.ingestion_overlap,
        default_strategy=args.strategy or settings.ingestion_default_strategy,
        dedup=dedup,
        scanner=build_scanner(settings),
    )

    reports: list[IngestReport] = []
    for path in args.paths:
        if path.is_dir():
            reports.extend(pipeline.ingest_directory(path, access=access))
        elif path.is_file():
            reports.append(pipeline.ingest_file(path, access=access))
        else:
            print(f"skipping missing path: {path}", file=sys.stderr)

    print(json.dumps([r.model_dump(mode="json") for r in reports], indent=2))
    total_inserted = sum(r.inserted for r in reports)
    total_skipped = sum(r.skipped for r in reports)
    for r in reports:
        if r.quarantined:
            print(f"held back for review: {r.file} ({', '.join(r.safety_flags)})", file=sys.stderr)
    print(
        f"\ntotal: {len(reports)} files, {total_inserted} inserted, "
        f"{total_skipped} skipped (dedup), index now has {store.count()} chunks",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
