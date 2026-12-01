# Vozhi engineering roadmap

Updated 2026-12-01. Objective: evolve the existing multilingual government-scheme assistant into a reliable, evaluated platform while preserving its UI, API contracts, integrations and raw data. The implementation and local engineering verification are complete. Live production sign-off remains **NEEDS REVIEW** for provider credentials, policy/source validation and the specific limitations below.

## Original architecture and discovered issues

Next.js → FastAPI JSON/multipart parser → LangGraph Main/Document/LLM/RAG nodes → Sarvam and BGE/Qdrant with SQLite fallback. Browser-saved chat SQLite and volatile graph MemorySaver were independent. Legacy standalone RAG and property-graph modules were inactive.

The original audit found an extraction retry loop, fake provider success, unsigned webhook/SSRF, shared default sessions, missing history ownership, browser stream/session races, unbounded uploads, weak retrieval/indexing identity and no reproducible evaluation. Both endpoints already used the graph; old documents claiming manual stream orchestration were stale. The full historical severity matrix remains in VOZHI_TECHNICAL_AUDIT.md.

## Planned stages and final status

| Stage | Scope | Status | Implementation / remaining boundary |
| --- | --- | --- | --- |
| 0 | Complete repository audit | COMPLETED | Actual API, graph, frontend, data, storage, integrations, env, dependencies and old audits inspected before edits. |
| 1 | Application stabilization | COMPLETED | Shared execution, bounded routing/extraction, upload validation, persistent complete turns, ownership, safe errors and regression coverage. |
| 2 | Retrieval engineering | COMPLETED | BM25, existing BGE dense, RRF, provenance/chunks, explicit degradation. Optional reranking deferred; enabling the unimplemented stage fails explicitly. |
| 3 | Retrieval evaluation | COMPLETED | 58 validated snapshot-backed queries and actual four-method CPU experiments; JSON/CSV/summary, failures, warmup, environment and hashes recorded. Independent held-out label review remains necessary. |
| 4 | Grounding and attribution | COMPLETED | Untrusted evidence prompts, numeric/URL/citation guard, source excerpts and abstention. These checks do not prove semantic truth. |
| 5 | Beneficiary profiles | COMPLETED | Optional validated self-reports, corrections, per-chat UI consent, ownership and reset. No identity document extraction into confirmed profiles. |
| 6 | Eligibility engine and policy coverage | NEEDS REVIEW | Deterministic engine and boundaries fully tested; bundled schemes have no reviewed structured rules and correctly remain UNVERIFIED. Policy-rule authoring requires official-source review. |
| 7 | Multilingual and voice | NEEDS REVIEW | Real English image/scanned-PDF OCR and mocked language/voice contracts pass. Live Sarvam/Twilio credentials, native OCR accuracy and audio hardware checks are unavailable. |
| 8 | Automated testing | COMPLETED | Final full run: 140 tests + 5 subtests passed with real OCR enabled; 10 Node tests and 8 real Chromium integration checks passed. |
| 9 | Performance and observability | COMPLETED | Real retrieval/API measurements, bounded content-free process metrics, stage timing, safe failures and request IDs. No load/SLO claim. |
| 10 | Data pipeline and source quality | NEEDS REVIEW | Nondestructive incremental pipeline and real SQLite/Qdrant regressions pass. Live scraper compatibility, source freshness and the apparent Madilu content mismatch require review. |
| 11 | Docker and deployment | COMPLETED | Core backend/frontend images built, all three services healthy, proxy/cookies and DB/vector persistence verified. Optional semantic/OCR image builds remain unverified; their local model paths passed. |
| 12 | Documentation and demo | COMPLETED | README, audit, roadmap, changelog, generated evaluation, six-scenario real HTTP demo and interview preparation delivered. Tamil demo explicitly reports missing translation service. |
| 13 | Final engineering / production review | NEEDS REVIEW | Code/local verification complete; production acceptance awaits the live-service and data-quality checks above. No unresolved critical code defect is silently treated as fixed. |

## Decisions

- Retain existing agent names, frontend layout, API fields, NDJSON events, source URLs, raw records and SQLite columns. Use additive tables for ownership/profiles/receipts/manifests.
- Load bounded graph history from SQLite and persist complete turns atomically. Remove the second volatile conversation store; use one worker and per-session locks. Do not claim distributed execution safety.
- Stream complete-answer NDJSON after the same graph invocation, preserving Markdown exactly. Token streaming remains future work.
- Use signed anonymous HttpOnly browser identity and owner checks. Admin tokens remain server-only; legacy unowned rows require offline assignment rather than automatic public adoption.
- Remove all fabricated provider fallbacks. Return labeled source excerpts or actionable unavailable-service errors.
- Preserve BGE-small-en-v1.5 and measure its original format before comparing section dense/RRF. BM25 remains the default because hybrid tied dense quality with additional latency and weak negative-query abstention.
- Keep eligibility separate from model interpretation. Only explicitly reviewed sourced rules can produce eligibility assessments; missing/invalid rules are UNVERIFIED.
- Move heavyweight ML/OCR/scraper and inactive legacy dependencies into optional groups. Pin CPU torch, lock transitive packages and fix known package advisories with tested compatible upgrades.
- User explicitly authorized subagents. Parallel source audits completed before implementation; independent review caught additional cancellation/localization/document-rendering bugs that received regression tests.

## Files modified

| Area | Files / directories |
| --- | --- |
| Graph and documents | govassist/agents/{state,graph,nodes}.py; govassist/documents.py |
| API, storage and profiles | govassist/api/{api,app,db,db_utils}.py; govassist/beneficiary.py |
| Configuration and integrations | govassist/config.py, errors.py, observability.py; govassist/integrations/{sarvam,twilio}.py |
| Retrieval and pipeline | govassist/rag/{corpus,retrieval,embeddings,vector_store}.py; govassist/ingestion/{scraper,quality,index}.py |
| Evaluation | govassist/evaluation/retrieval_v1.json; metrics.py, run_retrieval_eval.py, run_demo.py; generated results/. |
| Frontend | Existing app page/layout/styles, protocol helper, config/package/lock, README and Node/browser tests. Existing UI components preserved. |
| Validation and deployment | tests/; test_graph.py; main.py; pyproject.toml, uv.lock, requirements.txt, .env.example, .gitignore; Dockerfiles, dockerignores, compose.yaml. |
| Documentation | README, this roadmap, changelog, technical audit, engineering report, retrieval evaluation and interview preparation. Historical root docs marked superseded. |

No original raw scheme file was changed. No real credentials were added and no live outbound message was sent.

## Tests performed and actual results

- Final locked-stack command: `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VOZHI_RUN_OCR_TESTS=1 VOZHI_OCR_TEST_DATA_DIR=/tmp/vozhi-ocr-data .venv/bin/python -m pytest -q`: **140 passed, 5 subtests passed, 7 upstream OCR/torch warnings, 59.78s**. Default runs skip the two explicitly enabled actual-OCR cases; both were exercised successfully here.
- Real local interactions: FastAPI, LangGraph, SQLite ownership/concurrency/persistence, PDF parsing, Qdrant indexing/search/cross-thread use, chunk update/deduplication, cancellation cleanup and signed webhook deduplication. Provider HTTP transports mocked only for credential-dependent contracts.
- Actual image and scanned-PDF OCR recovered `Office opens Monday`. English detector/recognizer weights were explicitly provisioned; requests never download weights.
- Frontend: **10 Node tests passed**; lint/typecheck and full production standalone build passed; **8 Chromium integration checks passed**, no page errors or unexpected console errors. One expected new-chat profile404 is documented.
- Browser smoke uses real Uvicorn and Next.js with temporary data and blank provider keys: streamed reply, atomic history, reload, profile consent/extraction/clear, PDF upload, invalid file, rapid Enter and second-owner isolation.
- CLI graph greeting smoke, Ruff, compileall, diff whitespace and frozen lock checks passed.
- Dependency audits: **0 known vulnerabilities in the locked core-runtime export**; frontend **0 across 509 audited packages**. Optional extras/container OS packages were not covered by the core package-advisory result.
- Actual four-method BGE benchmark ran against 46 validated records and 58 queries, with final installed dependency versions and separate warmup measurements. Generated results report all K=3/5/10 metrics, mean/P50/P95, per-language outcomes and failures.
- Actual Docker builds passed for core backend and frontend; Qdrant/backend/frontend all became healthy. Frontend proxy emitted final NDJSON and retained owned cookie sessions. SQLite history/signing key survived backend recreation; one synthetic vector point survived Qdrant restart, then its isolated collection was removed. Named application volumes were preserved. The smoke-test containers and network were stopped/removed after validation.
- Real HTTP demo: normal/multiple-condition/PDF/no-evidence/eligibility/profile operations passed; Tamil returned503 because Sarvam was deliberately unconfigured. It is not counted as successful translation. No mock integration is presented as live success.

## Measured retrieval results

| Method | Recall@3 | Recall@5 / @10 | MRR@10 | P50 / P95 ms |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.8846 | 0.8846 | 0.8558 | 2.8 / 16.9 |
| Original BGE format | 0.9038 | 0.9231 | 0.8990 | 117.5 / 247.2 |
| Section dense | 0.9231 | 0.9231 | 0.9135 | 137.6 / 212.2 |
| RRF hybrid | 0.9231 | 0.9231 | 0.9135 | 167.5 / 458.0 |

Negative abstention was 4/6 for BM25 and 1/6 for dense methods. Four native-language positives still failed dense retrieval. Shared-host single-run timing and a small source-derived seed set do not establish production accuracy or SLOs. See generated results and RETRIEVAL_EVALUATION.md for exact precision/hit rates, hashes, environment, confounds and individual failures.

## Outstanding issues, limitations and next steps

1. Obtain live Sarvam/Twilio credentials and validate synthesis, translation, STT/TTS and delivery using representative non-sensitive fixtures. Test actual audio devices and native OCR languages. Twilio redirects remain intentionally rejected.
2. Independently revalidate official source content and freshness, correct the apparent Madilu extraction mismatch without inventing data, review topical labels and author complete reviewed eligibility rules. Existing snapshots have no verified dates.
3. Expand beyond the 58 source-derived examples into an independently authored held-out set. Address negative-query retrieval and native-language misses before promoting dense/hybrid or adding a reranker.
4. Verify live scraper DOM compatibility and optional semantic/OCR container variants. The basic three-service deployment and local optional model paths are already verified.
5. Keep one worker until shared session admission/locking and durable job execution exist. Anonymous cookie ownership is not a cross-device login system. Add retention controls and distributed metrics if deployment needs them.
6. Treat the grounding guard as a heuristic and NDJSON as buffered delivery. OCR/model inputs are bounded but worker processes do not impose a hard kill deadline. Live prompt fit and semantic answer quality remain provider-dependent checks.

See VOZHI_ENGINEERING_REPORT.md for the detailed twelve-part handoff, deployment commands, measured resources, demo outcomes and resume bullets; VOZHI_INTERVIEW_PREPARATION.md contains 15 technical Q&A, five trade-offs and five debugging scenarios.

## Environment follow-up on 2026-12-01

COMPLETED: created private ignored `.env`; runtime models, endpoint URLs, generation, OCR, retrieval, source/scraper and frontend settings are configurable. Compose forwards private settings only to the backend. Next.js copies only explicitly public/proxy settings from the root file. Frontend public values require rebuild; backend changes require restart.

A tiny live `sarvam-m` request returned 400. Sarvam's [current chat reference](https://docs.sarvam.ai/api-reference/chat/chat-completions-v1) confirms the old model is retired. The default is now `sarvam-105b`, with configurable reasoning disabled by default, and a tiny request through the actual adapter succeeded using the supplied key. The credential is stored only in `.env` and is never recorded in documentation or test fixtures.

The updated default backend regression run passed 154 tests and 5 subtests, with two opt-in actual-OCR tests skipped. Unit/model transport tests verify configured names/URLs reach actual adapters while mocking inference/network boundaries. The frontend production build, TypeScript and lint passed; 11 Node protocol tests passed. The current Next.js loader was checked for shared public settings, secret isolation and invalid-limit rejection. A scan of 2,039 frontend build files and all tracked files found no configured credential. Compose validation confirms private provider settings reach only the backend. All 10 document tests also passed with real English image/scanned-PDF OCR enabled (seven upstream warnings). Sarvam credentials are now configured and basic chat connectivity is verified; live STT/TTS/translation quality, Twilio credentials/delivery and broader production acceptance remain NEEDS REVIEW.
