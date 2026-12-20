# Agentic RAG for arXiv Papers

Ask questions about recent AI research and get answers with links to the papers they came from.

Every day, the project downloads new papers from arXiv, reads the PDFs and makes them searchable. You can then ask a question in two ways:

- **`/ask`** searches the papers and writes an answer.
- **`/ask-agentic`** uses an agent that checks its own work. It refuses off-topic questions, checks that the search results help, and rewrites the question and searches again when they don't.

## Architecture

```mermaid
flowchart TD
    subgraph ingestion["Every day (Airflow)"]
        arxiv[arXiv API] --> parse[Docling reads the PDFs] --> postgres[(PostgreSQL)]
        postgres --> chunks[Split into chunks, embed with Jina] --> opensearch[(OpenSearch)]
    end

    subgraph questions["Every question (FastAPI)"]
        user[User or Gradio page] --> api[FastAPI]
        api <--> redis[(Redis answer cache)]
        api --> search[Hybrid search] --> groq[Groq writes the answer]
    end

    search <--> opensearch
    api -.-> langsmith[LangSmith traces]
```

The agent is a LangGraph graph:

```mermaid
flowchart TD
    question([Question]) --> guardrail{On topic?}
    guardrail -- no --> refuse[Refuse politely]
    guardrail -- yes --> retrieve[Search the papers]
    retrieve --> grade{Do the chunks help?}
    grade -- yes --> answer[Write the answer]
    grade -- no --> attempts{Attempts left?}
    attempts -- yes --> rewrite[Rewrite the question] --> retrieve
    attempts -- no --> nothing[Say that nothing was found]
```

## Tech stack

| Tool | Used for | Why |
|---|---|---|
| FastAPI | API | Async, checks requests, and creates the `/docs` page |
| Airflow | Daily ingestion | Schedules, retries and logs every step |
| Docling | Reading PDFs | Keeps the sections of a paper, so it can be split at section borders |
| PostgreSQL | Storing papers | The complete record: the search indexes can be rebuilt from it |
| OpenSearch | Search | Keyword and vector search in one engine |
| Jina embeddings | Search by meaning | Hosted, so no local GPU, with separate modes for questions and passages |
| Groq | LLM | Fast hosted open models |
| LangGraph | Agent | Makes the steps, the branches and the retry loop explicit |
| Redis | Answer cache | Repeated questions are answered at once, and old answers expire by themselves |
| LangSmith | Tracing | Shows every step, prompt and token count of a request |
| Gradio | Web page | A simple page with streaming answers, in plain Python |

## How to run it

You need Docker, [uv](https://docs.astral.sh/uv/) and a [Groq API key](https://console.groq.com/keys). A [Jina API key](https://jina.ai/embeddings) is needed to index the papers for questions. LangSmith is optional.

**1. Get the code and create the settings file**

```bash
git clone https://github.com/vinayellulla/Agentic_RAG.git
cd Agentic_RAG
cp .env.example .env
```

In `.env`, set `JINA_API_KEY` and add a line `GROQ_API_KEY=your_key`. For tracing, also set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY`.

**2. Start everything**

```bash
docker compose up --build -d
```

**3. Load some papers**

Open Airflow at http://localhost:8080 (login `admin` / `admin`), switch on `arxiv_paper_ingestion` and trigger it. After that it runs every day at 06:00 UTC.

**4. Ask a question**

```bash
curl -X POST http://localhost:8000/api/v1/ask-agentic \
  -H "Content-Type: application/json" \
  -d '{"query": "How do LLM agents plan?"}'
```

You can also try the API at http://localhost:8000/docs, or start the web page, which uses `/stream`:

```bash
uv run python gradio_launcher.py
```

**Run the tests** (no Docker, network or API keys needed):

```bash
uv run pytest -q
```

## API endpoints

All paths start with `/api/v1`.

| Method | Path | What it does |
|---|---|---|
| POST | `/ask-agentic` | Answer with the agent, including its reasoning steps |
| POST | `/ask` | Answer a question |
| POST | `/stream` | Like `/ask`, but sends the text while it is being written |
| POST | `/hybrid-search/` | Search chunks of papers by keyword and meaning |
| GET, POST | `/search` | Search papers by keyword |
| GET | `/papers/` | List the stored papers |
| GET | `/papers/{arxiv_id}` | Get one paper |
| GET | `/health` | Check PostgreSQL and OpenSearch |

The three question endpoints take the same request. Only `query` is required:

```json
{
  "query": "How do LLM agents plan?",
  "top_k": 3,
  "use_hybrid": true,
  "model": "openai/gpt-oss-120b",
  "categories": ["cs.AI"]
}
```

A response from `/ask-agentic`, shortened:

```json
{
  "query": "How do LLM agents plan?",
  "answer": "LLM agents ... support task-tree creation and reasoning that guides a separate hierarchical planner ...",
  "sources": ["https://arxiv.org/pdf/2612.23458.pdf", "https://arxiv.org/pdf/2612.21234.pdf"],
  "chunks_used": 3,
  "search_mode": "hybrid",
  "reasoning_steps": [
    "Decided the question is in scope: ...",
    "Searched the papers for \"How do LLM agents plan?\" and found 3 chunk(s)",
    "Decided the chunks are relevant: ...",
    "Wrote the answer from 3 chunk(s)"
  ],
  "retrieval_attempts": 1,
  "trace_id": "01a29347-29e2-77ed-ae4a-3321c87f8903"
}
```

## Design decisions

**Groq over Ollama.** Ollama runs models on your own computer, which is private and free but needs strong hardware for a good model. Groq runs large open models quickly without a GPU. The cost is a network dependency and rate limits, so the agent uses a small model for its decisions and the large one only for the answer.

**LangSmith over Langfuse.** LangSmith records LangGraph steps without extra code and needs no additional containers. Langfuse can be self-hosted, which is better when traces must stay private. Tracing is off by default, and a tracing problem never breaks a request.

**Hybrid search with a fallback.** Keyword search finds exact names such as "BERT", and vector search finds the same idea in other words. Reciprocal rank fusion combines both by rank, because their scores can't be compared. If Jina is unavailable, search continues with keywords only, and `search_mode` in the response says which one was used.

**An agent that fails safely.** If the model cannot check a question or the chunks, the agent continues instead of refusing a good question. The number of searches is limited (2 by default), so it cannot loop forever. If nothing relevant is found, it says so and lists no sources.

**An optional cache.** Only exact repeats count, ignoring upper/lower case and extra spaces. Without Redis, questions are just answered the slow way. "Nothing found" answers are not saved, because the right paper may arrive the next day. Agent answers are not cached.


## Project structure

```
├── airflow/                  Airflow image and the daily ingestion DAG
│   └── dags/arxiv_ingestion/ Task functions called by the DAG
├── src/
│   ├── main.py               App startup: creates shared clients once (app.state)
│   ├── config.py             Settings from environment variables (pydantic-settings)
│   ├── dependencies.py       FastAPI dependencies for the shared clients
│   ├── db/                   Database interface and PostgreSQL implementation
│   ├── models/               SQLAlchemy models
│   ├── repositories/         Database access for papers
│   ├── routers/              API endpoints
│   ├── schemas/              Pydantic request and response models
│   └── services/
│       ├── arxiv/            arXiv API client (rate limiting, retries, PDF cache)
│       ├── pdf_parser/       Docling PDF parsing
│       ├── indexing/         Text chunker and hybrid indexer
│       ├── embeddings/       Jina embeddings client
│       ├── opensearch/       Index mappings, queries, hybrid search
│       ├── groq/             Groq client, prompts, streaming
│       ├── agents/           LangGraph agent: state, context, nodes, graph
│       ├── cache/            Redis answer cache
│       └── tracing/          LangSmith tracing
├── tests/                    pytest suite
├── compose.yml
└── Dockerfile
```