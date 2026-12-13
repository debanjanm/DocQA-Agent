# docker

Run the backend and UI in containers. Needs Docker with Compose, and a repo-root `.env`
with `OPENROUTER_API_KEY` (see `.env.example`).

```bash
docker compose -f docker/docker-compose.yml up --build
```

- UI: http://localhost:8501, API: http://localhost:8000 (`/docs` for the OpenAPI page)
- `data/` is mounted from the host, so KBs, indexes, chat history and memory survive
  restarts and are shared with the local scripts.
- The embedding model downloads on first use into a named volume (`hf-cache`).

Build a KB index inside the container:

```bash
docker compose -f docker/docker-compose.yml exec backend python -m etl.load.ingest --kb hr-policies
```

Both services share one image (CPU-only torch); Compose picks the command per service.
