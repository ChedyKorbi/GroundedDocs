# GroundedDocs

Production-grade hybrid Retrieval-Augmented Generation (RAG) system for enterprise
internal documentation, with hybrid retrieval (dense + sparse), fusion, reranking,
grounded answers with verified citations, and full performance / cost / quality
observability.

> **Status:** Phases 0–8 complete, plus safety, access rights and an MCP server
> (December 2026, see [docs/SECURITY.md](docs/SECURITY.md)).

## What it does when things go wrong

- **No source, no sentence.** A second model checks each sentence against the passages
  it cites. Sentences without support are removed; if none is left, the answer is a refusal.
- **Uploads are checked before use.** Text that tries to steer the assistant, or that points
  to an outside address, waits for an administrator, who sees the exact words found.
- **Rights apply to the search itself.** A key searches only the documents its groups may
  read, so restricted text never reaches the model.
- **Agents get read-only access.** The MCP server can search, ask and list, nothing else.

How well each of these works, including what gets through, is measured in
[docs/SECURITY.md](docs/SECURITY.md).

## Quick start

```bash
cp .env.example .env          # set GROQ_API_KEY (required for generation)
docker compose up --build     # API + Qdrant, seeds the sample corpus on first boot
curl http://localhost:8000/health
```

Without Docker (Qdrant already running): `uv run uvicorn app.main:app --port 8000`.

**Dashboard (Next.js):**

```bash
cd frontend
npm install
npm run dev                   # http://localhost:3000
```

API docs (Swagger): http://localhost:8000/docs

**From an AI agent (MCP, over stdio):**

```bash
uv run python -m app.mcp_server   # tools: ask_documents, search_documents, list_documents
```

It acts with the rights of `GROUNDEDDOCS_MCP_API_KEY`.

## Layout

```
app/            FastAPI service (config, logging, middleware, API)
app/core/       pure-Python logic (ingestion, retrieval, generation, evaluation)
app/services/   LangChain 1.x orchestration wiring + service container
frontend/       Next.js dashboard (Ask / Documents / Performance)
scripts/        seed, evaluation and safety evaluation entrypoints
docs/           API contract, security notes, per-phase engineering documentation
tests/          unit + integration tests
data/           sample corpus + golden evaluation sets
```

## Reference

- `GroundedDocs_PRD_v2.1.docx` — authoritative product specification (Sections 1–11)
- `docs/README.md` — phase-by-phase build narrative
- `docs/API_CONTRACT.md` — frozen API contract v1

## License

MIT — see `LICENSE`.
