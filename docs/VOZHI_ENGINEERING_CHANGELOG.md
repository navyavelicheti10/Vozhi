# Vozhi engineering changelog

## 2026-12-01 — Stage 0

- Audited actual runtime architecture, frontend, graph, retrieval/data, documents, integrations, storage, configuration and dependencies before modifying code.
- Recorded critical extraction loop, fabricated Sarvam fallbacks, unsigned webhook/SSRF risks, session divergence and misleading architecture/benchmark claims.
- Created stage roadmap with validation requirements and explicit external-service limitations.

## Stages 1–4 — Stability, retrieval and grounding

- Preserved API/UI/NDJSON contracts; unified normal, stream and WhatsApp execution around persisted complete turns. Fixed document retry loops, routing keywords, follow-up context, Markdown streaming and upload lifecycle.
- Removed fabricated Sarvam results, validated webhook signatures and bounded media downloads; added safe errors, signed session ownership, request limits and admin-only operations.
- Added source-preserving normalization, BM25, dense retrieval, RRF, explicit failure metadata, section chunks and incremental indexing. Preserved the original BGE model for baseline experiments.
- Added 58 labeled snapshot-backed queries, metric formulas/runner/JSON/CSV exports and actual experiments. Added evidence boundaries, citation/URL/number checks and honest extractive fallback.

## Stages 5–10 — Profiles, eligibility, quality and operations

- Added voluntary validated profiles with opt-in storage/reset, conservative self-report extraction, and deterministic reviewed evidence-backed eligibility. Missing information stays UNKNOWN; unreviewed actual schemes remain UNVERIFIED.
- Preserved Sarvam languages and voice controls; corrected STT transcription/translation handling and tested provider failure behavior.
- Added automated backend/Node regressions, content-free stage metrics, bounded service timeouts, nondestructive ingestion validation and source checks.

## Stages 11–13 — Deployment and review

- Split locked core/ML/OCR/scraper dependencies, selecting CPU torch for optional ML and preserving legacy dependencies as an extra.
- Added backend/frontend Dockerfiles and Compose with health dependencies, persistence and loopback ports; actual core backend/frontend builds and three-service readiness verified.
- Added grounded architecture/evaluation/interview material. Final results and outstanding credential-dependent checks are tracked in the roadmap.

Final validation: 140 backend tests and five subtests passed with real OCR enabled; 10 Node tests and eight real Chromium checks passed; Ruff/typecheck/lint/production builds passed. Core Python and full frontend package-advisory audits report zero known vulnerabilities. SQLite/signing-key and vector-volume persistence survived recreation/restart. Six real HTTP scenarios record missing Tamil translation credentials explicitly rather than claiming success.

## 2026-12-01 — Environment configuration follow-up

- Created a local ignored `.env` with mode 0600 and the user-supplied Sarvam credential; the committed example contains no key.
- Centralized chat/STT/translation/TTS model names and endpoints, reasoning/generation controls, BGE/OCR models and caches, retrieval settings, processing bounds, source URLs and scraper limits.
- Wired frontend public settings from the shared file through an explicit allowlist, removed the fixed TTS speaker, and passed backend settings through Compose without adding private frontend build arguments.
- A minimal live request found the old `sarvam-m` model unavailable. Updated the default to supported `sarvam-105b` and the documented request schema; one subsequent live chat request succeeded. No live voice or WhatsApp delivery claim follows from that check.
- Added configuration/payload/security regression tests and isolated real credentials from offline tests. Validation: 154 backend tests and five subtests passed (two opt-in OCR cases skipped in that run); all 10 document tests then passed with real OCR enabled. Eleven Node tests, TypeScript, lint, production build and Docker configuration validation passed. Scans found no credential in tracked files or frontend build output. Detailed results are recorded in the roadmap.
