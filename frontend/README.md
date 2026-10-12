# frontend

Streamlit UI — one file, `app.py`, two pages (via `st.navigation`):

- **Chat** — pick a knowledge base, choose **Instant** or **Deep**, ask. Answers
  stream in with numbered citations and a Sources list. Past conversations are
  listed per KB in the sidebar.
- **Knowledge Bases** — create a KB, upload documents, **Ingest now**, delete
  documents or the whole KB (confirm checkbox).

State lives in the backend, not Streamlit: history is fetched from it and the
active conversation is in the URL (`?conversation_id=`), so a refresh or backend
restart loses nothing. The UI never reads `data/` directly — everything goes over
HTTP to the backend (`DOCQA_BACKEND_URL`, default `http://localhost:8000`).

Look: Neobrutalist (flat yellow page, one white bordered panel, hard offset
shadows, pill buttons). Colors are tokens at the top of `neobrutalism.css`
(`--ink`, `--page`, `--accent`, `--support`, `--info`, `--good`, `--bad`); the
file is injected once by `app.py` and hot-reloads. `.streamlit/config.toml`
holds the base theme colors and needs a Streamlit restart to change. For the
louder variant, swap the four values noted in the CSS comment.

Run: `scripts/run_frontend.sh` (backend must be up on :8000). The Next.js UI in
`frontend-web/` talks to the same backend; use whichever you prefer.
