# DocQA Agent MVP Architecture

- **Agent**: `deepagents` (built on LangGraph) drives the conversation and
  decides when to call the knowledge-base search tool.
- **Retrieval**: hybrid search — a local FAISS vector index (dense/semantic)
  merged with BM25 (sparse/keyword) via Reciprocal Rank Fusion. Embeddings
  are generated locally with a `sentence-transformers` model, so no
  external API key is needed for retrieval.
- **Memory**: after each turn, an LLM extracts durable facts about the user
  into a local ChromaDB vector store, and future replies get relevant
  facts injected into the system prompt.
- **Generation**: chat responses are generated through OpenRouter, which
  exposes an OpenAI-compatible API in front of many model providers.
- **Backend**: FastAPI exposes `/kbs` to list and manage Knowledge Bases and
  `/chat` to stream a grounded answer for a message.
- **Frontend**: a Next.js app provides the Knowledge Base picker and chat
  interface, calling the FastAPI backend over HTTP.

Conversations and messages persist to a local SQLite database — a chat
survives a page refresh or a backend restart.
