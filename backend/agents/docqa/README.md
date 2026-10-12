# docqa

Document Q&A agent. Source = a KB (`data/kbs/<slug>/`). Answers using only
`search_knowledge_base` tool results; every claim cites a numbered `[n]` passage.

- `agent.py` — `make_kb_agent(kb_slug, memory_context="", mode="instant",
  citations=None)`: builds the search tool (wraps `backend.knowledge.retrieval.search`,
  numbering results through the `CitationLog`) and `list_kb_documents_tool`
  (wraps `backend.knowledge.kb.list_kb_documents`), then the deepagent with a skill
  (see below) and the memory-context block appended to the system prompt.
  `mode` is the user's Instant/Deep toggle: **instant** = easy model, 6
  passages, search once; **deep** = hard model, 10 passages per search,
  prompt to decompose the question, search per sub-question and check every
  claim is cited. A future deep-research mode extends the two mode tables.
- `citations.py` — `CitationLog`: numbers each retrieved chunk `[n]` for the
  turn; `footer()` turns the numbers the answer actually used into a Sources
  list (file, page, source URL when the document has a sidecar) and flags any
  number that was never retrieved as unverified. `main.py` appends it to the
  streamed + stored answer.
- `skills/sec-filing-periods/` — deepagents Agent Skill (`SkillsMiddleware`,
  `FilesystemBackend` rooted at `skills/`): run separate period-scoped
  searches instead of one blended query when comparing two filing quarters.

Called from `backend/api/main.py`'s `/chat` when
`agent_type == "docqa"`.
