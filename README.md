# Vozhi

Vozhi helps people discover Indian government schemes, inspect published requirements and understand uploaded documents. It preserves the existing Next.js interface, FastAPI API, LangGraph agents and Sarvam/Twilio integrations, with measured retrieval, bounded document processing and explicit evidence limitations.

The bundled dataset is a small scraped snapshot: 50 original records, 46 valid unique schemes after validation. It is not a comprehensive or current government-policy database. Source links and missing verification dates remain visible. Personal eligibility is never guaranteed.

## Capabilities and architecture

```mermaid
flowchart TD
    UI[Existing Next.js chat and voice UI] --> API[FastAPI JSON or multipart request]
    WA[Signed Twilio webhook] --> API
    API --> Normalize[Validate upload / transcribe / translate]
    Normalize --> Execute[Shared execution adapter and SQLite history]
    Execute --> Main[LangGraph MainAgent]
    Main -->|greeting / clarify / unsupported| End[Answer]
    Main -->|upload| Document[DocumentAgent: PDF / image / optional OCR]
    Document --> Main
    Main -->|document question| LLM[LLMAgent]
    Main -->|scheme discovery| Prepare[LLMAgent: preserve query meaning]
    Prepare --> RAG[RAGAgent: BM25 / BGE dense / RRF hybrid]
    RAG --> LLM
    LLM --> Guard[Citation / URL / numeric checks and extractive fallback]
    Guard --> End
    End --> Save[Atomic SQLite completed turn]
    Save --> Deliver[JSON or buffered NDJSON delivery]
```

- One graph and execution adapter serve `/chat`, `/chat/stream` and WhatsApp. Streaming delivers complete-answer chunks after workflow completion; it is not token streaming.
- Greetings, clarification, unsupported requests and document-only questions avoid irrelevant scheme context. Extraction failures terminate with an actionable error.
- PDF selectable text is extracted locally. Images and scanned PDF pages use optional EasyOCR and PDFium, after explicit model provisioning.
- BM25 works without ML weights or provider credentials. Dense retrieval keeps `BAAI/bge-small-en-v1.5`: 384 dimensions, normalized vectors, cosine Qdrant search. Hybrid uses reciprocal rank fusion.
- Retrieved/uploaded text is untrusted evidence. Generated answers undergo conservative citation, number and URL checks. Insufficient evidence triggers abstention; unavailable or rejected synthesis returns labeled source excerpts.
- Optional profiles contain validated voluntary self-reports. Persistence requires explicit opt-in and supports reset. Deterministic eligibility requires reviewed source-backed rules; the bundled unreviewed schemes correctly return `UNVERIFIED`.
- Sarvam supports English, Tamil, Hindi, Bengali, Telugu, Kannada, Malayalam, Marathi, Gujarati, Punjabi and Odia. Native-script queries translate to English before retrieval; answers translate once afterward. Actual translation/voice quality still requires live provider evaluation.

The active package is `govassist/`, with `agents/`, `api/`, `rag/`, `ingestion/`, `evaluation/` and `integrations/`. `beneficiary.py`, `documents.py`, `config.py` and `observability.py` separate independently testable responsibilities. Existing legacy pipeline/checkpointer/property-graph modules are retained for compatibility; no property-graph recommendation feature is advertised.

## Local installation

Use Python 3.12 or 3.13, Node 24, and [uv](https://docs.astral.sh/uv/). Dependencies are locked in `uv.lock` and `frontend/package-lock.json`. `requirements.txt` is a generated pinned core-runtime export for pip installations.

```bash
cp -n .env.example .env
uv sync --frozen
uv run python main.py
```

In another terminal:

```bash
cd frontend
npm ci
npm run dev -- --hostname 127.0.0.1
```

Open `http://localhost:3000`; backend documentation is at `http://127.0.0.1:8000/docs`. Startup initializes SQLite and seeds an empty scheme database from the validated bundled corpus. Existing records are retained.

Without `SARVAM_API_KEY`, greetings, local retrieval, PDF extraction, source excerpts, profiles and deterministic rule evaluation work. Generated synthesis, translation, STT and TTS explicitly report unavailable capabilities. Production code never fabricates a transcript, successful silent audio or a model answer.

Set frontend public settings in `frontend/.env.local` if needed. The default browser API URL is empty, using Next.js same-origin rewrites. `BACKEND_INTERNAL_URL` configures the server proxy and is captured at build time. Never expose API/provider secrets in a `NEXT_PUBLIC_*` variable.

## Configuration and persistence

`.env.example` lists model names, endpoint paths, service URLs, storage, retrieval, OCR, CORS, generation limits and processing settings. The local `.env` is ignored by Git and should use mode 0600. Process environment variables override `.env`; restart backend processes after edits.

Configure Sarvam through `SARVAM_CHAT_MODEL`, `SARVAM_STT_MODEL`, `SARVAM_TRANSLATION_MODEL`, `SARVAM_TTS_MODEL`, `SARVAM_BASE_URL` and the four `SARVAM_*_ENDPOINT` paths. The chat default is `sarvam-105b`; the older `sarvam-m` is retired ([current API reference](https://docs.sarvam.ai/api-reference/chat/chat-completions-v1)). `SARVAM_REASONING_EFFORT=none` sends JSON null to disable reasoning. Embedding and OCR models, generation settings, source URLs and scraper limits are also configurable. Never put provider credentials into `NEXT_PUBLIC_*` settings.

Next.js reads only explicitly allowed public values and `BACKEND_INTERNAL_URL` from the shared root `.env`; frontend `.env.local` and process settings take precedence. Docker forwards the private file to the backend, while frontend build arguments contain only public configuration. `DOCKER_BACKEND_INTERNAL_URL` and `DOCKER_QDRANT_URL` select container-network addresses. Frontend public settings and proxy URLs require a rebuild after changes. By default new SQLite stores live under `data/`; existing legacy databases under `govassist/api/` continue to be used unless paths are explicitly configured. Copy/backup existing databases before selecting a different path.

`DATA_DIR/.session_signing_key` signs HttpOnly anonymous browser cookies. Preserve the key with chat data across restarts. Each browser sees only its owned sessions. Cookies are browser identity, not verified personal identity; clearing browser cookies loses access to anonymous sessions. Existing legacy unowned histories remain on disk but are inaccessible through public APIs until an administrator assigns ownership offline. API bearer access uses a separate installation principal.

`API_TOKEN` authorizes administrative metrics/scraping and programmatic installation access; it is never required or sent by the normal browser UI. Configure HTTPS, trusted explicit `CORS_ALLOW_ORIGINS` and `COOKIE_SECURE=true` for hosted browser access. Run one backend worker: per-session workflow serialization and metrics are process-local. Horizontal scaling needs shared admission/locking, identity, durable job execution and distributed monitoring.

Chats persist typed messages and answers. Uploaded files are temporary and deleted after processing; extracted document objects and identity fields are not separately persisted. A document answer may quote document text into chat history. Clearing a profile stops its structured persistence but does not erase existing chat messages; delete the conversation to remove its stored messages/profile. No profile values, document contents, queries, API keys or phone numbers are intentionally logged.

## Dense retrieval and ingestion

```bash
uv sync --frozen --extra ml
uv run python -c "from govassist.rag.embeddings import EmbeddingService; print(EmbeddingService().vector_size)"
uv run python -m govassist.ingestion.index --seed-only
uv run python -m govassist.ingestion.index
```

Then select `RETRIEVER_TYPE=dense` or `hybrid`. Run indexing with the API stopped when `QDRANT_MODE=local`; a local directory has one process owner. For concurrent indexing use `QDRANT_MODE=server` and a running Qdrant server. Normal retrieval failures explicitly degrade to BM25 with warnings; evaluation disables fallback.

Scheme IDs derive from source URLs, chunk IDs from scheme/section/ordinal, and manifests from model/collection/chunk configuration/content hashes. Re-indexing unchanged content skips embeddings. Updates replace changed chunks and remove obsolete chunks for that scheme. Partial scrapes do not delete missing records. Changing model/chunk formats requires a separate collection or deliberate rebuild; `--rebuild` destroys the selected vector collection.

Scraping retains the original sources and requires the scraper extra and browser binaries:

```bash
uv sync --frozen --extra scrape
uv run playwright install chromium
uv run python scrape.py
```

The scraper checks robots rules, restricts official hosts/navigation, bounds retries and delays, validates records and atomically merges successful output. `AUTO_INGEST=false` is the default. Inspect source quality before indexing. Live source scraping was not treated as verified by offline parser tests.

For OCR:

```bash
uv sync --frozen --extra ml --extra ocr
uv run python -m govassist.documents --prepare-ocr --languages en
```

Prepare the relevant EasyOCR language combination, for example `--languages en ta`, before native-language scans. Runtime never downloads OCR weights implicitly. Processing limits default to 10 MiB per upload, 30 PDF pages, 20,000 extracted characters and 25 megapixels per image/rendered page. Optional OCR/model execution is limited by input size, not isolated behind a hard process deadline.

## API

| Route | Behavior |
| --- | --- |
| `GET /health`, `/health/ready` | Liveness and local storage readiness; readiness is not provider-quality verification. |
| `POST /chat` | JSON `{query, session_id?}` or multipart `query`/`text`, `file`, optional `audio_file`/`voice_file`. |
| `POST /chat/stream` | Same workflow; NDJSON `transcript`, `chunk`, `final`, `error` events. |
| `GET/POST /api/sessions` | Owned metadata list; compatibility snapshot writes cannot overwrite newer turns. |
| `GET/DELETE /api/sessions/{id}` | Owned history retrieval/deletion. |
| `GET/POST/DELETE /api/sessions/{id}/profile` | Profile status, explicit `{opt_in:true, profile:{...}}`, reset. |
| `POST /tts` | Bounded `{text, language_code?, speaker?}` to WAV; provider failures are explicit. |
| `POST /webhook/twilio` | Signature-validated webhook with receipt deduplication. |
| `GET /api/metrics` | Admin bearer token; bounded content-free process stage metrics. |
| `POST /scrape` | Admin bearer token; background ingestion, local-Qdrant indexing conflict rejected. |

Responses retain `answer`, `matches`, `citations`, `sources`, `confidence` and language fields, adding retrieval/degradation/eligibility metadata. `confidence` remains zero for unverified evidence; BM25/cosine/RRF scores are labeled ranking signals, not correctness probabilities. Error categories and request IDs do not expose exception strings. Session IDs omitted by callers are unique. Browser clients must retain cookies; command-line clients can use curl's cookie jar or explicit bearer access.

```bash
curl -c /tmp/vozhi-cookies -b /tmp/vozhi-cookies \
  http://127.0.0.1:8000/chat -H 'Content-Type: application/json' \
  -d '{"query":"Find farmer schemes"}'
```

WhatsApp needs Twilio credentials and the exact public `TWILIO_WEBHOOK_URL`. Media uses exact trusted HTTPS hosts, no redirects, byte/size checks and bounded downloads. CDN redirect compatibility and actual message delivery require live testing. Background processing is not a durable queue; deduplication prevents replay but does not guarantee delivery after process failure. No live outbound messages were sent during this upgrade.

## Evaluation and tests

```bash
uv run pytest -q
uv run ruff check govassist tests main.py scrape.py test_graph.py
cd frontend
npm test
npm run lint
npx tsc --noEmit
npm run build
```

Backend tests include real LangGraph, FastAPI, temporary SQLite, selectable PDFs and local Qdrant interactions. External provider transports are explicitly mocked. Optional live OCR checks are separate from the default suite. Frontend Node tests validate protocol framing, EOF/error behavior, source URLs and session recovery; eight real Chromium checks cover chat/profile/upload/isolation behavior; physical audio devices remain a manual verification area.

```bash
uv run --extra ml python -m govassist.evaluation.run_retrieval_eval \
  --modes keyword dense-baseline dense hybrid
```

The seed evaluation contains 58 snapshot-backed queries, including six negative/clarification cases and five native languages plus code mixing/transliteration. IDs and evidence anchors are validated against actual records. It reports Precision/Recall/Hit Rate@3/5/10, MRR@10, negative abstention and mean/P50/P95 retrieval latency. Initialization warmup is recorded separately. See [generated benchmark results](govassist/evaluation/results/summary.md), [JSON](govassist/evaluation/results/retrieval_results.json) and [methodology and failures](docs/RETRIEVAL_EVALUATION.md). Metrics are not handwritten. The source-derived seed set and incomplete single-positive labels need independent held-out review before production-quality claims.

## Docker deployment

```bash
docker compose config --quiet
docker compose up --build --wait
```

The frontend and backend bind to localhost ports 3000/8000; Qdrant stays on the internal network. Health dependencies wait for service readiness. SQLite, signing key, model weights and Qdrant data use named volumes; uploads use a temporary filesystem. Use `docker compose down` to stop without deleting data. Do not use `down -v` when retaining conversations/indexes.

The default `core` backend supports BM25 and selectable PDFs. For CPU dense retrieval, set `BACKEND_BUILD_TARGET=semantic`, build, index with `docker compose exec backend python -m govassist.ingestion.index`, then select dense/hybrid. `BACKEND_BUILD_TARGET=ocr` adds OCR libraries; prepare weights explicitly. The optional scraping browser can be installed locally; the compact API image does not include Chromium. Back up SQLite and vectors consistently before upgrades. Host path or port conflicts can be overridden in `.env`.

Check logs with `docker compose logs backend` and readiness with `/health/ready`. Missing provider credentials are capabilities unavailable, not a failed liveness check. Empty/incompatible vector collections need indexing. OCR failures need matching provisioned languages and readable scans. Native transliterated text without script/language metadata is not reliably language-detected. Use [the engineering roadmap](docs/VOZHI_ENGINEERING_ROADMAP.md) for actual build/test status and unverified boundaries.

## Engineering record

- [Detailed engineering report, measured validation and demo](docs/VOZHI_ENGINEERING_REPORT.md)
- [Original technical audit and final review](docs/VOZHI_TECHNICAL_AUDIT.md)
- [Roadmap, decisions and actual validation](docs/VOZHI_ENGINEERING_ROADMAP.md)
- [Stage changelog](docs/VOZHI_ENGINEERING_CHANGELOG.md)
- [Retrieval experiments, formulas and failure analysis](docs/RETRIEVAL_EVALUATION.md)
- [Interview questions, tradeoffs and debugging scenarios](docs/VOZHI_INTERVIEW_PREPARATION.md)

Next priorities are current official-source revalidation, independently reviewed multilingual/held-out relevance labels, reviewed eligibility rules, live Sarvam/Twilio verification, browser/device tests and a durable job/identity architecture if deploying to multiple workers or public users.
