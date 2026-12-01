# Vozhi technical audit

Audit date: 2026-12-01. Findings below describe the original source at the start of the engineering upgrade. Runtime claims in older documents are not treated as evidence.

## Original architecture and actual lifecycle

`main.py` runs `govassist.api.app:app`, re-exporting `api.py`. Next.js 15 / React 19 presents the existing chat UI. JSON or multipart requests enter `/chat` or `/chat/stream`; parsing translates every text request using Sarvam, transcribes audio, and stores uploaded files. Both endpoints already invoke the same LangGraph; streaming emits NDJSON chunks only after the entire graph finishes. The synchronous endpoint blocks the event loop while invoking the graph. The graph uses volatile MemorySaver keyed by caller session ID. SQLite chat histories are separately saved by the browser, so reloaded UI history and graph history can disagree.

MainAgent routes to DocumentAgent, direct response, or LLMAgent. LLMAgent first refines retrieval keywords; RAGAgent embeds using BAAI/bge-small-en-v1.5 (384 dimensions, normalized vectors, cosine Qdrant search, top 5). LLMAgent then synthesizes scheme answers. SQLite substring scoring is used only when vector search returns nothing. The graph's post-RAG termination flag is also reused for direct replies. Documents are extracted with pypdf or EasyOCR and passed to prompts, but all successful documents are forced through scheme retrieval rather than allowing document-only answers.

SQLite schemes use an integer ID, unique name, text columns and raw JSON. Indexing assigns vector IDs from JSON list position; SQLite autoincrement IDs need not match. Raw `scheme.json` and `schemes.json` each have 50 entries and 47 distinct official URLs; they diverge. There are no existing SQLite files or vector index in this checkout. Canonical `scheme.json` contains a blank record and duplicate names. State, language and verification timestamps are absent. Whole records become one vector, without section-aware chunking, benchmark or score threshold.

The Playwright scraper writes government scheme records and can trigger embedding ingestion. Twilio acknowledges a webhook and processes media/chat in a background task. Sarvam provides chat, translation, STT and TTS. The legacy `RAGPipeline`, graph-store helpers and FileCheckpointer are outside the active API execution path. No active property graph or synergy traversal was found. Existing docs claim measurements and capabilities that have no reproducible experiment artifacts.

## Findings

| Severity | Finding and failure condition | Required remediation |
| --- | --- | --- |
| CRITICAL | Empty, malformed or scanned PDF / failed OCR cycles Main→Document→Main until graph recursion limit. Extraction completion checks nonempty raw text instead of attempted extraction. | Explicit extraction state; bounded PDF/OCR; actionable failure; regression tests. |
| CRITICAL | Missing Sarvam credentials produce fake farmer transcription, echoed chat context and silent audio as successful results. | Explicit categorized unavailable-service errors; honest degradation; no synthetic production success. |
| CRITICAL | Unsigned Twilio webhook accepts arbitrary URLs; downloader sends Basic Auth to arbitrary hosts, follows redirects, lacks limits/timeouts. | Signature validation, exact media-host restrictions, no redirects, bounded downloads. |
| HIGH | Default session ID shares graph history among unrelated callers. Client makes new sessions on each mount and cannot restore active chat. | Unique IDs, restored selection, persisted server history and serialized turns. |
| HIGH | Session CRUD/list has no authentication or ownership isolation. Sensitive histories exposed on network deployment. | Explicit authenticated deployment configuration; bounded payloads; restrict public exposure. |
| HIGH | `_is_assistant_meta_query` matches broad substrings such as “help me”, diverting legitimate scheme questions; keywords also use substrings. | Deterministic routing order, whole terms, follow-up handling; test no retrieval on direct replies. |
| HIGH | All document queries retrieve schemes; PDF OCR fallback missing. | Separate document-answer route sharing the same graph and evidence handling. |
| HIGH | Embedding initialization is outside fallback try and eagerly imports ML; lexical fallback may never execute. | Lazy model/client initialization, modular retrievers, explicit degradation metadata. |
| HIGH | Upload names predictable, unbounded uploads, weak MIME checks, no query bounds; errors expose exception text. | Random temporary files, signature/type/size validation, safe public errors. |
| HIGH | Frontend permits Enter during loading; switching chat leaves old stream active. NDJSON drops final buffer and accepts interrupted streams. | Request cancellation/ownership guards, strict protocol parsing, regression tests. |
| HIGH | No reproducible retrieval/eligibility/grounding tests or evaluation dataset. Existing test_graph.py prints exceptions without failing. | Assertive offline tests, labeled corpus-backed benchmark and honest service limitations. |
| MEDIUM | Existing score is mislabeled as confidence; no relevance threshold or true hybrid fusion. | Separate retrieval score from verification confidence, BM25 and rank fusion with measured evaluation. |
| MEDIUM | Position-based vector IDs, source metadata discarded, repeated full rebuilds, duplicate-name deletion at initialization. | Stable provenance IDs, nondestructive updates and deterministic indexing. |
| MEDIUM | Retrieved and uploaded text lacks explicit untrusted-data boundary; parser asks for unnecessary identity numbers. | Prompt hardening, minimal optional profile extraction, grounded citations/abstention. |
| MEDIUM | Sync network/LLM/STT/translation calls block async request handling; sensitive queries and phone numbers logged. | Thread offload, timeouts, stage metrics and redacted structured logs. |
| MEDIUM | Env paths/model/collection/frontend URLs inconsistent; no Docker deployment. | Central settings, complete example configuration, pinned builds and persistent volumes. |
| MEDIUM | Audio conversion not robust; recorder lifecycle/TTS races, upload and recording bounds missing. | Preserve working integration, bound inputs, clean up streams and surface errors. |
| LOW | Frontend advertises inactive graph bundles; hardcoded WhatsApp number/code ignores configuration. | Correct claims and configure existing links. |

## Existing behavior to preserve

Preserve the frontend design and components, JSON/multipart chat contracts, NDJSON transcript/chunk/final/error events, source links, chat CRUD field names, PDF/image uploads, combined document/audio uploads, supported Indian languages, voice controls, Twilio integration and scraper sources. Preserve raw records and existing DB schema through additive migrations. Keep the embedding model unchanged until a measured baseline exists.

## Coverage and validation boundary

At audit start no usable automated backend or frontend suite, Docker files, installed project dependencies, credentials, SQLite DB or Qdrant data were present. `test_graph.py` is a smoke script, not an asserting test. External provider accuracy, OCR model availability and deployment must be separately exercised; mock tests cannot establish live integration success.

## Prioritized remediation

0. Record this architecture and roadmap before implementation.
1. Fix routing/termination, document flow, configuration, honest service errors, safe sessions/uploads and shared execution.
2. Normalize provenance, implement modular lexical/dense/hybrid retrieval and reproducible indexing.
3. Build validated evaluation queries and real metrics; record unavailable experiments explicitly.
4. Harden grounding, source attribution and abstention.
5–6. Optional validated profiles and independently testable evidence-backed eligibility rules.
7–10. Multilingual/voice regression coverage, integration tests, latency/error observability and ingestion quality.
11–13. Container deployment, consolidated documentation, measured final audit and interview material.

## Final review

The critical original code defects above were remediated and covered by the final tests: 140 backend tests and five subtests passed, including real English OCR and scanned PDFs; 10 frontend protocol tests and eight Chromium checks passed. Both application Docker images built, the three services became healthy, and storage survived recreation/restart. The original findings remain historical evidence.

Production review remains NEEDS REVIEW for live Sarvam/Twilio verification, native voice/OCR quality, current source revalidation, complete reviewed eligibility rules, live scraper compatibility, and optional semantic/OCR container variants. No current scheme is falsely labeled eligible merely because the engine exists. The heuristic grounding guard, buffered streaming, single-worker execution and non-durable background tasks are explicit limits. See VOZHI_ENGINEERING_REPORT.md and VOZHI_ENGINEERING_ROADMAP.md for the final architecture, exact measurements, deployment and outstanding work.
