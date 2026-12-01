# Vozhi engineering implementation report

Review date: 2026-12-01. The implementation and local verification are complete. Production sign-off remains subject to live provider checks and independently reviewed scheme/policy data. The roadmap marks those boundaries explicitly; no live service quality, guaranteed eligibility or fabricated benchmark improvement is claimed.

## 1. Original architecture

The existing Next.js 15/React 19 frontend called FastAPI JSON/multipart endpoints backed by MainAgent, DocumentAgent, LLMAgent and RAGAgent in LangGraph. Sarvam handled language/speech/model requests; BGE-small English vectors searched Qdrant with a SQLite substring fallback. Browser-saved SQLite chat history and volatile graph checkpoints were independent. Both chat endpoints already used the same graph, contrary to an older audit. Legacy property-graph and standalone RAG modules were inactive.

There were no SQLite/vector stores or usable automated suites in the fresh checkout. Both raw snapshots had 50 records and diverged. Canonical validation identified one blank record and three duplicates, producing 46 unique usable scheme records while preserving the original files.

## 2. Major problems discovered

- Failed extraction could loop until graph recursion failure. Successful uploads were always routed into scheme retrieval even for document-only questions.
- Missing Sarvam credentials fabricated farmer transcription, echoed prompts and returned silent audio as successful output.
- Unsigned Twilio ingress allowed arbitrary media downloads with credentials, no safe host boundary or download limits.
- A shared default session, lost selection on reload, duplicated history stores, browser snapshot races and concurrent Enter submissions threatened history correctness and privacy.
- Unbounded/spoofed uploads, predictable filenames, blocking async work, exposed exception strings and query/phone logging weakened reliability/security.
- Retrieval lacked an actual lexical ranker, fusion, stable indexing identity, thresholds, benchmarks or trustworthy confidence semantics. Startup could remove duplicate rows and indexing recomputed unchanged records.
- The original lock retained vulnerable dependencies; documentation advertised inactive architecture and unmeasured performance.

## 3. Changes grouped by stage

| Stages | Implementation and validation |
| --- | --- |
| 0 | Source audit and severity classification before changes; historical docs retained and marked superseded. |
| 1 | Shared execution adapter; bounded graph; terminal extraction state; document-only path; unique validated uploads; durable complete turns; signed-cookie ownership; safe errors and configuration. |
| 2 | Standard-library BM25, lazy dense adapter, RRF hybrid, explicit fallback metadata, source provenance and section-aware chunks. Original BGE model retained. Reranking deferred after baseline evidence did not justify another model. |
| 3 | 58 authored, ID/source-anchor-validated examples; metrics at K=3/5/10, failure analysis, warmup-aware runner, JSON/CSV/Markdown outputs; unavailable requested modes produce nonzero exit. |
| 4 | Untrusted evidence boundaries, source links, numeric/URL/citation checks, extractive fallback and abstention. These checks do not prove semantic entailment. |
| 5–6 | Optional validated self-reports, opt-in profile storage/reset and deterministic reviewed-rule evaluation. Profile/condition boundaries, conflicts and unknowns are independently tested. |
| 7 | Preserved Sarvam/voice integration; full translation input, transcribe-before-translate STT, single answer localization, citation preservation and explicit failure. Actual English image/scanned-PDF OCR passed. |
| 8 | Backend unit/integration/regression suites, lightweight Node protocol tests and real Chromium smoke. |
| 9 | Content-free request IDs, bounded process counters/duration samples, admin metrics endpoint and bounded provider timeouts. |
| 10 | Nondestructive seed/upsert/snapshot merge, source allowlists/robots/retries, stable IDs, hashes and incremental vector manifests. Partial updates preserve source fields; changed policy invalidates reviewed rules. |
| 11 | Locked dependency groups, core/CPU semantic/OCR Docker targets, non-root app processes, digest-pinned bases/Qdrant, named volumes and readiness-based Compose dependencies. |
| 12–13 | README, audit, roadmap, changelog, generated experiments, runnable six-scenario demo and grounded interview preparation; independent review and final verification. |

## 4. Architecture after improvement

The existing frontend sends JSON or validated multipart input. FastAPI normalizes language/audio, verifies session ownership and calls `_execute_chat`. One per-session lock covers bounded SQLite history loading, the graph and atomic turn persistence. Both JSON and NDJSON delivery use the same result. The graph is compiled without a second independent history/checkpointer.

DocumentAgent returns an explicit attempted extraction state. Selectable PDFs use pypdf; scanned pages use PDFium and optional provisioned EasyOCR. Document questions use only document evidence; explicit scheme discovery can use uploaded evidence. Direct replies never receive unrelated scheme matches. Retrieval uses stable scheme IDs, full lexical records and source-preserving dense sections. Eligibility remains separate from model prose. Generated text is checked and localized once; fallback is labeled. Stream chunks preserve Markdown exactly and remain buffered until graph completion.

Browser ownership is anonymous signed HttpOnly cookie identity, not a personal login. Administrative bearer access is separate and never shipped in frontend JavaScript. Existing chat/session columns remain; ownership, profiles, receipts and index manifests are additive tables. Existing unowned histories remain stored but require explicit offline ownership assignment before public access.

## 5. Actual retrieval experiments

| Method | Recall@3 | Recall@5 | Recall@10 | Precision@5 | MRR@10 | Mean ms | P50 ms | P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| keyword | 0.8846 | 0.8846 | 0.8846 | 0.1769 | 0.8558 | 7.6 | 2.8 | 16.9 |
| dense-baseline | 0.9038 | 0.9231 | 0.9231 | 0.1846 | 0.8990 | 134.8 | 117.5 | 247.2 |
| dense | 0.9231 | 0.9231 | 0.9231 | 0.1846 | 0.9135 | 151.9 | 137.6 | 212.2 |
| hybrid | 0.9231 | 0.9231 | 0.9231 | 0.1846 | 0.9135 | 198.6 | 167.5 | 458.0 |

These values are read from the generated final-lock CSV, not manually scored. All runs use the same 58 seed queries, 52 answerable labels, six negative/clarification cases, 46 schemes, BGE-small-en-v1.5 and two CPU threads. Scheme-level ranking collapses chunk duplicates. Hit Rate equals Recall here because each answerable query has one labeled positive; all Precision/Recall/Hit Rate@3/5/10 values are in the CSV/JSON.

Section dense moved one additional positive into the first three versus the original BGE format and improved reciprocal rank for two queries. Hybrid tied dense on this set and cost more latency. BM25 remains the default. The baseline/section comparison also changes text format, threshold and search implementation, so it is not an isolated causal chunk-size experiment.

Negative abstention was 4/6 for BM25 and 1/6 for the dense variants. Four native-language positives still failed dense retrieval. Independent held-out labels, broader data and real translation evaluation are needed. Single-positive labels are incomplete, so precision is a conservative proxy. No model/reranker change or broad production-quality improvement is inferred.

Artifacts: [generated summary](../govassist/evaluation/results/summary.md), [CSV](../govassist/evaluation/results/retrieval_metrics.csv), [per-query JSON and environment](../govassist/evaluation/results/retrieval_results.json), [methodology/failures](RETRIEVAL_EVALUATION.md).

## 6. AI and eligibility behavior

Prompts treat retrieved content, uploads, history and profiles as untrusted data. Only actual evidence supports the generated answer. Missing evidence triggers clarification/abstention; missing generation returns source excerpts. Deterministic guards reject unrecognized URLs, unsupported numbers and missing expected citations, while acknowledging that unsupported nonnumeric interpretations can evade them.

Profiles allow missing values and only explicit relevant self-reports; quoted/reported identity is not silently confirmed. The UI exposes per-conversation consent and reset. Rule conditions return PASS, FAIL, UNKNOWN or NOT_APPLICABLE. Aggregation returns LIKELY_ELIGIBLE, LIKELY_INELIGIBLE, NEEDS_MORE_INFORMATION or UNVERIFIED, with condition evidence and one targeted next question where possible. The bundled corpus has no reviewed machine-readable rule sets, so its actual assessments are UNVERIFIED. Tests use clearly identified synthetic reviewed rules to verify engine mechanics, never as production scheme facts.

## 7. Testing and security verification

The final locked-stack run passed **140 tests and five subtests in 59.78 seconds**, with seven upstream OCR/torch warnings. Both actual OCR cases were enabled. Final command details are recorded in the roadmap. The full suite includes real FastAPI/LangGraph/SQLite interactions, normal and streamed PDF handling, routing/termination, cancellation cleanup, ownership isolation, concurrency, provider failures, signed webhook deduplication, real local Qdrant incremental indexing, metrics and eligibility. External provider transports are explicitly mocked. Actual English image and scanned-PDF OCR are opt-in checks with real downloaded weights, and were executed successfully. The only reported warnings are upstream EasyOCR/torch quantization and CPU pin-memory warnings.

Frontend validation includes 10 Node tests, lint, TypeScript, full standalone production build, HTML/CSS/JS HTTP startup, and eight actual Chromium integration checks. Chromium exercised streamed chat, reload with the same owned history, duplicate-send prevention, opt-in profile extraction/reset, real PDF upload, invalid files and another browser's denied history access. It reported no page errors or unexpected console errors. A new unsaved profile GET returning404 is expected.

The locked core-runtime pip audit found no known vulnerabilities after updates; the frontend audit reported zero across 509 packages. These checks concern package advisories at verification time, not a security certification or a container OS audit. Existing raw data had no diff. Ruff, compileall, lock validation and diff whitespace checks passed. No live outbound WhatsApp message was sent.

## 8. Performance and resources

Retrieval timings above exclude recorded warmup/model initialization and use a shared WSL host, one run, no load isolation. They are not full LLM request times. The six-scenario HTTP demo used real container calls with blank provider credentials: source-excerpt responses took 271.2ms for a normal query, 121.5ms for a multi-condition query, 161.0ms for insufficient evidence and 230.8ms for eligibility; the real PDF extraction request took 1242.9ms. Tamil correctly returned 503 in 29.5ms because translation credentials were absent. These are individual functional measurements, not percentile/SLO estimates or live-generation timings.

Observed core-container image sizes were 532,628,289bytes backend and 415,274,577bytes frontend. One idle snapshot after functional requests showed 171.9MiB backend, 42.51MiB frontend and 100.7MiB Qdrant. These are measured snapshots, not minimum memory requirements; dense/OCR models and concurrency require additional resources. Frontend production output was 47 kB for the main route with 150 kB first-load JavaScript.

## 9. Deployment and reproducible demo

```bash
cp .env.example .env
docker compose up --build --wait
```

Open `http://localhost:3000`. The default core image runs BM25 and selectable PDFs; configure Sarvam for synthesis/translation/voice. CPU dense and OCR build targets and explicit index/weight provisioning are documented in README. One worker is supported. Preserve named volumes and the signing key. Stop with `docker compose down` without deleting volumes.

Both application images were actually built; Qdrant, backend and frontend all passed health checks on isolated test ports 18080/13000. SQLite history and cookie signing-key persistence were checked across backend recreation, and a synthetic vector point across Qdrant restart. The test collection was removed afterward; existing scheme data was not destroyed. Test containers/network were then stopped and removed, preserving named volumes. Optional semantic/OCR Docker targets were not separately built, although their Python/model paths were exercised locally.

Run the reproducible real-HTTP scenarios against a running backend:

```bash
uv run python -m govassist.evaluation.run_demo --base-url http://127.0.0.1:8000
```

Normal discovery, multiple conditions, PDF extraction, insufficient evidence, eligibility UNVERIFIED and profile consent/reset worked. Native Tamil translation was explicitly unavailable without credentials, not documented as a successful translated answer. See README for local setup, ingestion, indexing, monitoring and troubleshooting.

## 10. Remaining limitations and next actions

1. Live Sarvam synthesis/translation/STT/TTS and Twilio delivery need credentials and provider verification. Physical microphone/playback and Tamil/Hindi OCR accuracy remain unverified.
2. The source snapshot is small, lacks freshness metadata and includes a known apparent Madilu Kit extraction mismatch. Current official content and relevance labels need independent review. No eligibility rules are promoted automatically from prose.
3. Dense/hybrid negative-query behavior and native-language misses remain. No unmeasured reranker is shipped.
4. Grounding checks are conservative heuristics. They cannot establish semantic truth or perfect prompt-injection resistance.
5. NDJSON is buffered answer delivery. OCR/model calls have input bounds but no isolated hard wall-time kill. Generation prompt fit/live answer quality requires provider checks.
6. One API worker and anonymous browser ownership are supported. Distributed locking, authenticated cross-device identity, durable WhatsApp/scrape jobs, retention policy and fleet metrics are future architecture work.
7. Twilio media redirects are rejected. A real provider CDN flow needs separate validation. Live scraping/browser-source compatibility has not been established by offline ingestion tests.
8. Core Docker deployment was verified; optional semantic/OCR images, OS-level image scanning, sustained load tests and an independently curated larger evaluation set remain review work.

## 11. Resume-ready description

- Stabilized a multilingual FastAPI/LangGraph assistant around one bounded text/document workflow, durable SQLite conversations, signed session ownership and automated regression/browser checks, including real image and scanned-PDF OCR.
- Implemented BM25, BGE dense and RRF hybrid retrieval with a 58-query benchmark over 46 source-backed schemes; measured section-dense Recall@3 of 0.923 versus 0.904 for the original BGE format, while identifying hybrid latency and negative-query limitations.
- Built voluntary beneficiary profiles and a deterministic source-backed eligibility engine with explicit unknown/unverified states, plus reproducible non-root Docker deployment and content-free stage metrics.

## 12. Interview preparation

[VOZHI_INTERVIEW_PREPARATION.md](VOZHI_INTERVIEW_PREPARATION.md) contains 15 implementation-grounded technical questions and answers, five architectural trade-off questions and five debugging scenarios. Answers distinguish measured behavior, mocked provider tests and remaining production boundaries.
