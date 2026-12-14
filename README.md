# Intelligent Document Q&A (RAG)

A production-oriented retrieval-augmented generation application that lets you
upload PDF, DOCX, TXT, and CSV documents, ask questions in natural language, and
receive answers grounded strictly in the uploaded material with page-level
citations.

**Stack:** FastAPI · LangChain text splitting · ChromaDB · SQLite · OpenAI and
Google Gemini · Streamlit

---

## Contents

- [Highlights](#highlights)
- [Architecture](#architecture)
- [Project layout](#project-layout)
- [Quick start](#quick-start)
- [Deployment](#deployment)
- [Configuration](#configuration)
- [API reference](#api-reference)
- [How grounding and citations work](#how-grounding-and-citations-work)
- [Testing](#testing)
- [Design decisions](#design-decisions)
- [Security](#security)
- [Production notes and limitations](#production-notes-and-limitations)
- [Troubleshooting](#troubleshooting)
- [Verified status](#verified-status)

---

## Highlights

- **Multi-document ingestion** — PDF (PyMuPDF with a PyPDF fallback), DOCX
  (Office Open XML), TXT, and CSV, with page-aware chunking, SHA-256
  deduplication, and safe failure cleanup.
- **Grounded answers only** — a strict prompt forbids outside knowledge. If
  retrieval does not support an answer, the API returns the exact fallback:
  `I could not find sufficient information in the uploaded documents to answer this question.`
  Rephrased "not found" responses are normalized back to that exact sentence.
- **Citations that point somewhere** — every answer carries `S1`-style source
  labels, filenames, page ranges, similarity scores, and snippets. If a model
  omits filenames, a deterministic attribution footer is appended.
- **Two providers** — OpenAI and Google Gemini for both chat and embeddings,
  selected by environment variables. A per-request chat-provider override is
  supported; embeddings stay on the configured provider so vectors remain
  comparable.
- **Embedding-space isolation** — each embedding provider/model/dimension
  combination gets its own Chroma collection, so switching models cannot mix
  incompatible vectors.
- **Streaming** — Server-Sent Events with `sources`, `token`, `done`, and
  `error` events.
- **Focused chat UI** — a ChatGPT-style Streamlit interface with a centered
  conversation, prompt suggestions, compact citation chips, pinned input, and
  chat settings in a sidebar popover.
- **Sidebar workspace** — 264px collapsible sidebar with an icon-only compact
  mode (persisted), grouped conversation history (Today / Yesterday / Previous
  7 Days / Older), live title search, per-conversation rename/pin/archive/delete,
  an upload-enabled document list, and real pages for history, documents,
  knowledge base, favorites, and archived chats. Pin and archive are stored in
  `storage/sidebar_state.json` because the backend has no such fields, and the
  UI labels them as local.
- **Light and dark themes** — a sidebar switch applies a full-app charcoal theme
  and persists the preference locally.
- **In-composer attachments** — click **+** in the chat bar to attach one or
  more PDF, DOCX, TXT, or CSV files (or drag them in). Files are previewed and
  validated, indexed through the same ingestion pipeline, and the question is
  scoped to just those documents. Follow-up questions keep that scope until you
  clear it.
- **Conversation history** — persisted in SQLite and used only to resolve
  references such as "it" or "that section", never as factual evidence.
  Conversations can be renamed, cleared, reopened, pinned, archived, and deleted.
- **Document preview and download** — every citation can open the exact stored
  page text with the cited snippet highlighted, and the original upload can be
  downloaded from inside the source card or sidebar.
- **Grounded summarization** — short, medium, and detailed summaries with
  whole-document, page-group, detected-section, and multi-document modes.
  Long documents use hierarchical map-reduce instead of silently truncating.
- **Multi-document comparison** — aspect-by-aspect retrieval produces structured
  similarities, per-document differences, explicit missing-information markers,
  and real `S1`-style citations.
- **RAG evaluation dashboard** — create your own question datasets, run them
  against the live pipeline, and persist per-case and aggregate retrieval,
  citation, keyword-recall, answer-F1, grounding, insufficient-answer, and
  latency metrics with historical run comparison.
- **Operational basics** — request IDs, structured logging, security headers,
  CORS, rate limiting, health checks, consistent JSON errors, and size/MIME
  validation.
- **Fully offline test suite** — 148 tests using deterministic fake providers;
  no network access or API keys required.

---

## Architecture

```text
                    ┌──────────────────────────────┐
  Browser ────────► │  Streamlit UI  (:8501)       │
                    │  chat · summaries · compare  │
                    │  preview · evaluation        │
                    └──────────────┬───────────────┘
                                   │ REST + SSE
                    ┌──────────────▼───────────────┐
                    │  FastAPI  (:8000)            │
                    │  /documents  /chat  /health  │
                    │  /summaries  /comparisons    │
                    │  /evaluations                │
                    └──────┬───────────────┬───────┘
                           │               │
              ┌────────────▼─────┐   ┌─────▼────────────────────┐
              │  Ingestion       │   │  RAG pipeline            │
              │  validate        │   │  embed query             │
              │  extract         │   │  search Chroma (top-k)   │
              │  chunk (LC)      │   │  build grounded prompt   │
              │  embed (batched) │   │  generate + cite         │
              │  cache pages     │   │  summarize / compare     │
              └───┬──────────┬───┘   └─────┬──────────────┬─────┘
                  │          │             │              │
          ┌───────▼───┐ ┌────▼─────┐ ┌─────▼─────┐ ┌──────▼─────┐
          │ SQLite    │ │ ChromaDB │ │ OpenAI /  │ │ Chat +     │
          │ metadata  │ │ vectors  │ │ Gemini    │ │ evaluation │
          │ pages     │ │ (local)  │ │ APIs      │ │ history    │
          └───────────┘ └──────────┘ └───────────┘ └────────────┘
```

### Ingestion pipeline

1. Validate extension (`.pdf`, `.docx`, `.txt`, `.csv`), MIME type, size, and
   magic bytes.
2. Sanitize the filename and stream the upload to `storage/uploads/` while
   computing SHA-256.
3. Reject duplicates by hash (within the batch and across the database).
4. Extract text document by document. PDFs use PyMuPDF first and PyPDF as a
   fallback; DOCX uses the Office Open XML package; CSV is flattened to
   `header: value` lines with the standard library. Password-protected,
   corrupt, empty, scanned-image-only, and malformed files fail with clear,
   non-leaking errors.
5. Clean text and split with LangChain's `RecursiveCharacterTextSplitter`
   (default 1000/200). Chunks never span pages, so page citations are exact.
6. Embed in configurable batches and upsert into Chroma with deterministic IDs
   (`{document_id}:{index:05d}`) for idempotency.
7. Persist metadata and mark the document `ready`; on failure, remove partial
   vectors, metadata, and the stored file.

### Query pipeline

1. Resolve the requested document scope and reject unknown IDs.
2. Skip documents that are not `ready` or were indexed with a different
   embedding signature, with an explanatory warning.
3. Embed the question, search the matching collection with optional document
   and similarity filters, and trim context to `MAX_CONTEXT_CHARS`.
4. Build numbered sources (`S1`, `S2`, …) and a strict prompt containing only
   those passages.
5. Generate with the selected provider, detect the not-found response, and add
   a filename footer if the model cited claims without naming a file.
6. Persist the exchange and return the answer, citations, latency, warnings,
   and optional retrieval diagnostics.

---

## Project layout

```text
.
├── backend/
│   ├── app/
│   │   ├── api/              # documents, chat, summaries, comparisons, evaluations, health
│   │   ├── core/             # container, errors, middleware
│   │   ├── database/         # SQLAlchemy models and session handling
│   │   ├── llm/              # provider interfaces, OpenAI/Gemini, retries
│   │   ├── prompts/          # grounding, summary, and comparison prompts
│   │   ├── schemas/          # Pydantic request/response models
│   │   ├── services/         # ingestion, chunking, embeddings, RAG, vectors,
│   │   │                     # pages, summaries, comparisons, evaluation
│   │   ├── utils/            # validation, logging, evaluation metrics
│   │   ├── config.py
│   │   └── main.py
│   ├── tests/                # 148 offline unit and integration tests
│   └── pytest.ini
├── frontend/
│   ├── streamlit_app.py      # sidebar workspace + chat/tool panels
│   └── .streamlit/config.toml
├── samples/
│   ├── *.txt                 # fictional knowledge base
│   ├── pdf/                  # generated PDF versions
│   ├── evaluation_dataset.json
│   └── generate_samples.py
├── storage/                  # runtime data (uploads, SQLite, Chroma, sidebar_state.json)
├── .env.example
├── requirements.txt
├── requirements-dev.txt
└── run.py                    # unified launcher
```

---

## Quick start

### Prerequisites

- Python **3.11+** (verified on Python 3.14 / Windows)
- An API key for **Gemini** or **OpenAI** (only needed for ingestion and chat;
  the app and `/health` start without one)

### 1. Create an environment and install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure a provider

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set **one** provider:

```dotenv
LLM_PROVIDER=gemini
EMBEDDING_PROVIDER=gemini
GEMINI_API_KEY=your-key-here
```

or:

```dotenv
LLM_PROVIDER=openai
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=sk-...
```

You can mix providers (for example Gemini chat with OpenAI embeddings), but
both must be configured if both are selected.

### 3. Run

```powershell
python run.py            # FastAPI only
python run.py --frontend # Streamlit only
python run.py --all      # both (Ctrl+C stops both)
```

Open:

- UI: <http://127.0.0.1:8501>
- API docs: <http://127.0.0.1:8000/docs>
- Health: <http://127.0.0.1:8000/health>

`--reload` enables backend auto-reload during development. To point the UI at a
different backend, set `BACKEND_URL` in the environment before starting
Streamlit.

### 4. Try the included samples

The `samples/` folder contains a fictional employee handbook, customer support
policy, and product specification. Attach them with the **+** button in the chat
bar, then ask:

- "How much paid parental leave is offered?"
- "What is the return window for most products?"
- "What is the resolution of the Aurora X1 display?"
- "What is the CEO's home address?" → should return the exact not-found response.

To create paginated PDF versions with footers (useful for checking page
citations):

```powershell
python samples/generate_samples.py
```

PDFs are written to `samples/pdf/`.

---

## Deployment

- **Streamlit Community Cloud** runs the UI only. Main file path:
  `frontend/streamlit_app.py`. The FastAPI backend must be hosted somewhere
  public and supplied through the `BACKEND_URL` secret. Full walkthrough:
  [`STREAMLIT_DEPLOYMENT_GUIDE.md`](STREAMLIT_DEPLOYMENT_GUIDE.md).
- **Single container** (FastAPI + Streamlit behind one URL, no separate
  backend): use the included `Dockerfile` + `start.sh`. See
  [`DOCKER_DEPLOY.md`](DOCKER_DEPLOY.md).

---

## Configuration

All settings are environment variables loaded from `.env` (see
`.env.example`). Relative storage paths are resolved against the project root.

### Application

| Variable | Default | Notes |
| --- | --- | --- |
| `APP_NAME` | `Intelligent Document Q&A` | Shown in docs/UI |
| `ENVIRONMENT` | `development` | `development`, `staging`, `production`, `test` |
| `DEBUG` | `false` | |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Used by `run.py` |
| `LOG_LEVEL` | `INFO` | |
| `LOG_JSON` | `false` | JSON logs for aggregators |

### Providers

| Variable | Default | Notes |
| --- | --- | --- |
| `LLM_PROVIDER` | `gemini` | `gemini` or `openai` |
| `EMBEDDING_PROVIDER` | `gemini` | `gemini` or `openai` |
| `GEMINI_API_KEY` / `OPENAI_API_KEY` | empty | At least one is needed for full functionality |
| `GEMINI_LLM_MODEL` / `OPENAI_LLM_MODEL` | `gemini-3.5-flash` / `gpt-4o-mini` | Chat and summarization models |
| `GEMINI_EMBEDDING_MODEL` / `OPENAI_EMBEDDING_MODEL` | `gemini-embedding-001` / `text-embedding-3-small` | Changing these requires re-upload |
| `GEMINI_EMBEDDING_DIMENSIONS` | empty | 128–3072; changing it creates a new collection |
| `LLM_TEMPERATURE` | `0.0` | |
| `LLM_MAX_OUTPUT_TOKENS` | `1200` | Plain-text completions |
| `LLM_JSON_MAX_OUTPUT_TOKENS` | `4096` | Structured comparison JSON, including reasoning headroom |
| `API_TIMEOUT_SECONDS` | `60` | Per provider request timeout |

### Retrieval

| Variable | Default | Notes |
| --- | --- | --- |
| `CHUNK_SIZE` | `1000` | 100–8000 characters |
| `CHUNK_OVERLAP` | `200` | Must be smaller than `CHUNK_SIZE` |
| `TOP_K` | `5` | 1–50 |
| `SIMILARITY_THRESHOLD` | empty | Optional 0.0–1.0 cosine floor |
| `MAX_CONTEXT_CHARS` | `16000` | Caps prompt size |
| `INCLUDE_CHAT_HISTORY` | `true` | Enabled for reference resolution |
| `CHAT_HISTORY_MAX_TURNS` | `4` | Turns sent to the model |

### Summaries, comparison, and evaluation

| Variable | Default | Notes |
| --- | --- | --- |
| `SUMMARY_CHUNK_CHARS` | `6000` | Map-reduce piece size for long text |
| `SUMMARY_MAX_INPUT_CHARS` | `12000` | Single-call threshold before map-reduce |
| `SUMMARY_PAGES_PER_GROUP` | `2` | Pages grouped for page-wise summaries |
| `COMPARISON_TOP_K` | `3` | Passages per document per aspect |
| `COMPARISON_MAX_ASPECTS` | `8` | Upper bound on comparison aspects |
| `EVALUATION_MAX_CASES` | `100` | Cases accepted per dataset |
| `EVALUATION_DEFAULT_TOP_K` | `5` | Retrieval depth for evaluation runs |

### Storage and ingestion

| Variable | Default |
| --- | --- |
| `VECTOR_DB` | `chroma` |
| `CHROMA_PERSIST_DIRECTORY` | `storage/chroma_db` |
| `CHROMA_COLLECTION_PREFIX` | `document_chunks` |
| `UPLOAD_DIRECTORY` | `storage/uploads` |
| `SQLITE_PATH` | `storage/app.db` |
| `MAX_FILE_SIZE_MB` | `20` |
| `MAX_FILES_PER_REQUEST` | `10` |
| `EMBEDDING_BATCH_SIZE` | `32` |
| `EMBEDDING_MAX_RETRIES` | `3` |
| `EMBEDDING_RETRY_BASE_DELAY_SECONDS` | `0.75` |

### Security

| Variable | Default | Notes |
| --- | --- | --- |
| `CORS_ORIGINS` | `*` | Comma list or JSON array; set explicit origins in production |
| `RATE_LIMIT_ENABLED` | `true` | Applies to `/documents` and `/chat` |
| `RATE_LIMIT_REQUESTS` | `120` | Per client IP per window |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | |
| `TRUST_PROXY_HEADERS` | `false` | Use `X-Forwarded-For` only behind a trusted proxy |
| `DOCS_ENABLED` | `true` | Disable `/docs`, `/redoc`, `/openapi.json` if desired |

---

## API reference

Base URL: `http://127.0.0.1:8000`. Interactive docs: `/docs`.

Errors use one envelope:

```json
{
  "detail": "Human-readable message",
  "code": "machine_readable_code",
  "request_id": "…",
  "details": {},
  "errors": []
}
```

### Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/documents/upload` | Upload and index one or more PDF, DOCX, TXT, or CSV files |
| `GET` | `/documents` | List documents, newest first |
| `GET` | `/documents/{document_id}` | Get one document's metadata |
| `GET` | `/documents/{document_id}/preview` | Stored page text with optional highlight |
| `GET` | `/documents/{document_id}/download` | Download the original uploaded file |
| `DELETE` | `/documents/{document_id}` | Delete metadata, vectors, and stored file |
| `POST` | `/chat/query` | Ask a question (JSON response) |
| `POST` | `/chat/stream` | Ask a question (SSE stream) |
| `POST` | `/chat/sessions` | Create a conversation |
| `GET` | `/chat/sessions` | List conversations |
| `GET` | `/chat/sessions/{session_id}` | Get a conversation with messages |
| `PATCH` | `/chat/sessions/{session_id}` | Rename a conversation |
| `GET` | `/chat/sessions/{session_id}/messages` | Get messages |
| `DELETE` | `/chat/sessions/{session_id}/messages` | Clear messages |
| `DELETE` | `/chat/sessions/{session_id}` | Delete a conversation |
| `POST` | `/summaries` | Grounded document, page, section, or multi summaries |
| `POST` | `/comparisons` | Aspect-by-aspect cited document comparison |
| `POST` | `/evaluations/datasets` | Create an evaluation dataset |
| `GET` | `/evaluations/datasets` | List datasets |
| `GET` | `/evaluations/datasets/{dataset_id}` | Dataset with its cases |
| `POST` | `/evaluations/datasets/{dataset_id}/cases` | Append cases |
| `DELETE` | `/evaluations/datasets/{dataset_id}` | Delete a dataset and its runs |
| `POST` | `/evaluations/datasets/{dataset_id}/runs` | Run a dataset through the live pipeline |
| `GET` | `/evaluations/runs` | Historical runs (optionally by dataset) |
| `GET` | `/evaluations/runs/{run_id}` | Full run with per-case metrics |
| `GET` | `/health` | Component status (`healthy` / `degraded` / `unhealthy`) |
| `GET` | `/providers` | Configured providers and models (no secrets) |
| `GET` | `/config` | Frontend-safe runtime defaults |

### Upload

```bash
curl -X POST http://127.0.0.1:8000/documents/upload \
  -F "files=@samples/customer_support_policy.txt" \
  -F "files=@samples/pdf/employee_handbook.pdf"
```

Success (`201`) returns one result per file:

```json
{
  "results": [
    {
      "filename": "customer_support_policy.txt",
      "status": "created",
      "message": "Indexed 5 chunks from 1 page(s).",
      "document": {
        "id": "9f2c…",
        "original_filename": "customer_support_policy.txt",
        "file_type": "txt",
        "status": "ready",
        "page_count": 1,
        "chunk_count": 5,
        "embedding_provider": "gemini",
        "embedding_signature": "gemini:gemini-embedding-001",
        "compatible_with_current_embedding": true
      },
      "existing_document_id": null
    }
  ],
  "total": 1,
  "succeeded": 1,
  "duplicates": 0,
  "failed": 0
}
```

Batch status codes:

| Code | Meaning |
| --- | --- |
| `201` | All files created |
| `207` | At least one created, others duplicate/failed |
| `409` | All files were duplicates |
| `422` | All files failed (empty, corrupt, unsupported content) |

Single-file errors are precise: `413` oversized, `415` bad extension/MIME,
`422` empty/corrupt/password-protected, `503` missing provider key.

Accepted types are `.pdf`, `.docx`, `.txt`, and `.csv`, at 20 MB per file and up
to 10 files per request. DOCX and CSV extraction use only the Python standard
library.

### Query

```bash
curl -X POST http://127.0.0.1:8000/chat/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How long is the mattress sleep trial?",
    "top_k": 5,
    "document_ids": null,
    "similarity_threshold": null,
    "debug": false
  }'
```

Response (abridged):

```json
{
  "answer": "The mattress sleep trial lasts 100 nights … [S1]",
  "sources": [
    {
      "label": "S1",
      "document_id": "…",
      "filename": "customer_support_policy.pdf",
      "page_number": 1,
      "page_end": 1,
      "chunk_id": "…:00002",
      "similarity": 0.81,
      "snippet": "4. MATTRESS SLEEP TRIAL …"
    }
  ],
  "session_id": "…",
  "message_id": "…",
  "provider": "gemini",
  "model": "gemini-3.5-flash",
  "insufficient_context": false,
  "warnings": [],
  "retrieval": null,
  "latency_ms": 812.4,
  "created_at": "2026-02-01T12:00:00Z"
}
```

Request fields:

- `question` (required, 2–4000 chars, whitespace-normalized)
- `document_ids` — optional allow-list; unknown IDs return `404`
- `top_k` — 1–20, overrides `TOP_K`
- `similarity_threshold` — 0.0–1.0, overrides the environment
- `llm_provider` — `openai` or `gemini`, overrides the configured chat model
- `session_id` — continue an existing conversation; omitted creates one
- `debug` — when `true`, `retrieval` contains full chunks, ranks, and scores

Documents not in the active embedding space are skipped and reported in
`warnings`.

### Streaming

```bash
curl -N -X POST http://127.0.0.1:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the return window?"}'
```

Events:

```text
event: sources
data: {"session_id":"…","sources":[…],"warnings":[],"provider":"gemini","model":"…","insufficient_context":false}

event: token
data: {"text":"Most products "}

event: token
data: {"text":"can be returned …"}

event: done
data: {"message_id":"…","session_id":"…","insufficient_context":false,"latency_ms":900.2,"sources":[…],"retrieval":null,"warnings":[]}
```

`error` (`{"message": "…"}`) may appear if generation fails mid-stream. If no
relevant chunks are found, the stream emits `sources`, one `token` containing
the exact not-found answer, then `done` — no LLM call is made.

### Summaries

```bash
curl -X POST http://127.0.0.1:8000/summaries \
  -H "Content-Type: application/json" \
  -d '{
    "document_ids": ["<id-1>", "<id-2>"],
    "style": "medium",
    "granularity": "multi"
  }'
```

- `style`: `short`, `medium`, `detailed`
- `granularity`: `document`, `page`, `section` (detected headings), `multi`
  (each document plus a combined summary)
- Optional `page_start` / `page_end` limit a single document to a page window.
- Oversized inputs are chunked and map-reduced with the configured character
  budget; the response reports `sections`, per-section page ranges, `provider`,
  `model`, `latency_ms`, and any `warnings`.

### Comparisons

```bash
curl -X POST http://127.0.0.1:8000/comparisons \
  -H "Content-Type: application/json" \
  -d '{
    "document_ids": ["<id-1>", "<id-2>"],
    "aspects": ["refund policy", "shipping times"],
    "top_k": 3
  }'
```

Each aspect returns retrieved evidence per document, structured similarities,
per-document differences with `S1`-style citation labels, missing information,
and the underlying sources. The model is asked in provider-side JSON mode; if
it still returns invalid JSON, the raw analysis is preserved in `raw_analysis`
and a warning is returned instead of fabricating structure.

### Evaluation

```bash
curl -X POST http://127.0.0.1:8000/evaluations/datasets \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Refund QA",
    "cases": [
      {
        "question": "What is the return window?",
        "expected_answer": "30 days",
        "expected_keywords": ["30 days"]
      }
    ]
  }'

curl -X POST http://127.0.0.1:8000/evaluations/datasets/<dataset_id>/runs \
  -H "Content-Type: application/json" \
  -d '{"top_k": 5}'
```

Evaluation runs call the live retrieval pipeline through
`RAGService.answer_for_evaluation`, so they exercise real embeddings,
retrieval, grounding, and citations **without** writing to chat history.
Metrics are computed with the standard library:

| Metric | Meaning |
| --- | --- |
| `retrieval_hit_rate` | Expected documents appear in retrieved sources |
| `citation_rate` | Answers include at least one real citation |
| `keyword_recall` | Expected keywords present in the answer |
| `answer_f1` | Token F1 against `expected_answer` when provided |
| `grounding_score` | Answer tokens supported by retrieved context |
| `insufficient_context_rate` | Share of cases answered as not-found |
| `avg_latency_ms` | End-to-end per-case latency |

Datasets, runs, and per-case results are persisted in SQLite and can be listed
and reopened from `/evaluations/runs`.

### Health and providers

`GET /health` returns `200` while the process is alive; `status` is `degraded`
when a provider key is missing and `unhealthy` (HTTP 503) when the database
cannot be reached. `GET /providers` lists both providers with `configured` and
`selected` flags and never exposes keys.

---

## How grounding and citations work

- Retrieved chunks are numbered `S1`, `S2`, … and inserted into a prompt that
  instructs the model to use **only** that context, never fabricate, surface
  conflicts, and cite filenames/pages.
- The backend independently detects the not-found phrase and guarantees
  `insufficient_context: true` with no sources when retrieval is empty.
- If an answer cites `[S1]` but omits the filename, a deterministic
  `Sources: filename (page N)` footer is appended. Citations therefore never
  depend solely on model compliance.
- Page ranges come from the extraction layer and are preserved through
  chunking, Chroma metadata, API schemas, and the UI.
- Conversation history is fenced off as **non-evidentiary**; only the retrieved
  context may support factual claims.

---

## Testing

The suite contains **148 tests** covering configuration, upload validation,
text extraction, page-aware chunking, embedding batching, Chroma search and
deletion, provider SDK request/response mapping, retries, prompts, grounding,
citations, streaming, conversations, previews and downloads, summaries,
comparisons, evaluation metrics and runs, health, security headers, and rate
limiting. All AI calls use deterministic in-process fakes — no API keys and no
network access.

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest
```

macOS/Linux:

```bash
cd backend
../.venv/bin/python -m pytest
```

Useful variants:

```powershell
..\.venv\Scripts\python.exe -m pytest -v
..\.venv\Scripts\python.exe -m pytest tests\test_api_chat.py
..\.venv\Scripts\python.exe -m pytest -k "stream or citation"
```

`backend/pytest.ini` sets `pythonpath = .`, so tests import `app.*` without
extra environment setup.

### Per-feature test coverage

| Feature | Test module | Verifies |
| --- | --- | --- |
| Multi-document Q&A | `test_api_chat.py`, `test_rag_service.py` | Document filters, per-document sources |
| Citations | `test_api_chat.py`, `test_prompts.py` | Real snippets, labels, page ranges |
| Conversation management | `test_api_conversations.py`, `test_chat_history.py` | Rename, delete, reopen, message counts |
| Document preview/download | `test_api_preview.py` | Stored page text, highlights, original bytes |
| Summarization | `test_api_summarization.py` | All granularities, page ranges, sections |
| Comparison | `test_api_comparison.py` | Structured JSON, citations, fallback |
| Evaluation | `test_api_evaluations.py`, `test_metrics.py` | Datasets, runs, metrics, history, no chat pollution |

### End-to-end manual check

1. Start the app (`python run.py`) and open `http://127.0.0.1:8501`.
2. Upload two or more files from `samples/`.
3. Ask a question; expand **View source passages**, then **Preview page** to see
   the highlighted citation and **Download original**.
4. Open **Recent chats** → `⋯` to rename or delete a conversation.
5. Sidebar → **Tools** → **Summarize documents**, then **Compare documents**.
6. Sidebar → **Tools** → **Evaluation dashboard**: create a dataset from
   `samples/evaluation_dataset.json`, run it, and inspect metrics and history.

---

## Design decisions

- **Provider SDKs directly, not LangChain wrappers.** LangChain is used for
  splitting and `Document` objects; OpenAI and Gemini calls go through small,
  testable interfaces using the official SDKs. This keeps retries, error
  mapping, and streaming explicit.
- **One Chroma collection per embedding signature.** Vectors from different
  models are not comparable. The signature (`provider:model[:dimensions]`) is
  part of the collection name and chunk metadata, so changing models cannot
  silently corrupt retrieval.
- **Deterministic chunk IDs + upsert.** Re-running ingestion for the same
  document is idempotent rather than duplicating vectors.
- **Lazy provider construction.** The app starts, serves `/health`, and reports
  configuration without keys. Operations that truly need a provider return
  `503 provider_not_configured`.
- **Chunks never span pages.** Slightly smaller chunks in exchange for accurate
  page citations.
- **Batch-level result reporting.** Multi-file uploads use `207` so one bad file
  does not hide successful ones; the UI displays per-file outcomes.
- **Single SQLite database for metadata and chat.** WAL mode, service-owned
  sessions, and no cross-request session sharing.
- **Synchronous embeddings/LLM calls on worker threads.** Upload work is
  offloaded with `anyio.to_thread`; sync chat routes run in FastAPI's thread
  pool, so the event loop stays responsive.
- **Page text is cached at ingestion.** Summaries, sections, and previews read
  exact stored page text from `DocumentPage`; documents indexed before this
  feature are lazily rebuilt from the retained original file.
- **Evaluation is read-only against chat history.** Runs call a dedicated
  `answer_for_evaluation` path so benchmarking never pollutes conversation
  history.
- **Deterministic metrics, no LLM judge.** Retrieval hit, citation rate,
  keyword recall, token F1, and grounding are computed with the standard
  library, so scores are reproducible and explainable.

---

## Security

- API keys use Pydantic `SecretStr` and are never logged or returned.
- Uploads are checked for extension, MIME, size, and file signature; filenames
  are sanitized and path traversal is blocked for reads, writes, and deletes.
- Corrupt, empty, password-protected, and malformed files produce safe errors;
  stack traces and upstream provider payloads are logged, not returned.
- Every response includes `X-Request-ID`, `X-Content-Type-Options: nosniff`,
  `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`.
- CORS is configurable; rate limiting is enabled by default for document and
  chat routes.
- The UI escapes document filenames and snippets before rendering.

---

## Production notes and limitations

- **No OCR.** Scanned image-only PDFs have no extractable text and are rejected
  as empty. Add an OCR step (for example Tesseract) if you need them.
- **In-memory rate limiting.** It is per process; use a Redis-backed limiter
  for multi-worker or multi-instance deployments.
- **Local Chroma persistence.** Chroma runs embedded in the API process. For
  horizontal scaling, move to a client/server vector database.
- **No authentication/authorization.** Put the app behind an authenticated
  gateway or add auth before exposing it publicly. Because there is no user
  model, document access control is not applicable yet; when auth is added,
  scope document, chat, summary, comparison, and evaluation queries by owner.
- **Evaluation cost scales with cases.** Each run makes one full retrieval and
  generation call per case; cap datasets with `EVALUATION_MAX_CASES` and run
  large benchmarks deliberately.
- **No reranking or hybrid search.** Retrieval is cosine similarity over dense
  embeddings; add a reranker or BM25 fusion for larger corpora.
- **Embedding changes require re-uploads.** Documents in other vector spaces
  are skipped with a warning rather than silently mixed.
- **History is reference-only.** It is deliberately not used as evidence.
- **Live provider behavior depends on credentials.** The adapters are covered
  by mocked-SDK tests, and a live Gemini ingestion/query was verified against
  `gemini-3.5-flash` plus `gemini-embedding-001`; re-validate with your own key
  before production rollout.

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `503 provider_not_configured` | Set `GEMINI_API_KEY` or `OPENAI_API_KEY` for the selected providers and restart |
| `/health` shows `degraded` | Missing key for a selected provider; ingestion/chat will fail until configured |
| `409` on upload | Identical file already exists; delete the old document or upload different content |
| `422 empty_document` | PDF has no text layer (scanned); OCR is not included |
| `422 password_protected_pdf` | Remove the password before uploading |
| Gemini returns `503 UNAVAILABLE` | Temporary provider demand spike; retry the question. The UI surfaces it as an interrupted stream instead of a partial answer |
| Answers ignore a document | Check its `embedding_signature` matches `/providers`; re-upload if the model changed |
| UI says backend unreachable | Start FastAPI, or set `BACKEND_URL` to the correct address |
| Port already in use | `python run.py --port 8001` and set `BACKEND_URL` accordingly; `--frontend-port` for Streamlit |
| Streamlit shows stale lists | Reload the page; document lists are re-fetched on every run |

---

## Verified status

Verified in this build environment (Windows, Python 3.14, pinned dependencies):

- `python -m pytest` → **148 passed**
- FastAPI app creation, lifespan startup, `/health`, `/providers`, `/config`,
  `/documents`, `/documents/{id}/preview`, `/documents/{id}/download`,
  `/chat/query`, `/chat/stream`, `/chat/sessions/{id}` (rename/delete),
  `/summaries`, `/comparisons`, and all evaluation endpoints exercised through
  `TestClient` with fake providers
- ChromaDB add/search/filter/threshold/upsert/delete exercised against a real
  local store
- PDF extraction tested with generated PDFs, including a password-protected
  file and a corrupt file
- DOCX (Office Open XML zip/XML) and CSV extraction tested with generated
  fixtures, including API upload and ingestion
- Sidebar flows exercised in a real browser: new chat, title search, grouped
  history, open, rename, pin, archive, delete, history/documents/knowledge/
  favorites/archived pages, theme switch, collapse persistence, and the
  settings, help, and profile popovers
- Evaluation runs confirmed to persist real metrics and to leave chat history
  untouched
- Sample PDFs generated and re-extracted with correct page counts

Live Gemini requests were also exercised with a locally supplied key: PDF
ingestion (embeddings via `gemini-embedding-001`), grounded chat, document
summary, structured comparison with citations, and a persisted evaluation run
all succeeded through the real HTTP API. Chat and summaries used
`gemini-3.5-flash`; structured comparison and evaluation were additionally
verified with `gemini-3.5-flash-lite` after the free-tier quota for the larger
model was exhausted. Live OpenAI requests were **not** run (no OpenAI key was
available). SDK call shapes remain covered by mocked tests; run a real ingestion
and query after adding your own key.

Free-tier Gemini quotas are low and can return `429` during rapid multi-call
workflows. The backend retries transient `429`/`5xx` failures and surfaces an
actionable message; wait for the quota window to reset or use a paid key.

---

Built as a complete, self-contained RAG reference implementation. The sample
documents are fictional and safe to modify or delete.

