# Vozhi implementation and interview preparation

This document describes implemented code, not a claim that external providers or deployment have been certified. Use the final verification and experiment outputs referenced by `VOZHI_ENGINEERING_ROADMAP.md` for test counts and measured retrieval results. A deterministic eligibility engine exists; the supplied corpus does not contain reviewed machine-readable eligibility rules, so its production assessments remain `UNVERIFIED`.

## Three defensible resume bullets

- Stabilized a multilingual government-scheme assistant around one bounded LangGraph workflow shared by FastAPI chat, NDJSON delivery and verified WhatsApp ingress, with real document extraction and durable SQLite conversation history.
- Implemented BM25 and dense retrieval interfaces with reciprocal rank fusion, stable scheme provenance and a reproducible scheme-level evaluation runner reporting Precision@K, Recall@K, Hit Rate@K, MRR and latency from executed experiments.
- Added voluntary beneficiary profiles, independently testable evidence-backed eligibility conditions, safe provider failure handling, session ownership controls and automated regression coverage across graph, API, retrieval and storage behavior.

Do not add a percentage improvement, dense/hybrid benchmark score, live-provider success, or deployment claim unless it appears in an actual recorded verification result.

## Fifteen technical questions and answers

1. **What was the most important orchestration change?**
   The application retains its MainAgent, DocumentAgent, LLMAgent and RAGAgent responsibilities. FastAPI delivery adapters call one execution function and one graph. The graph has explicit route validation and a recursion limit; streaming cannot bypass document extraction or retrieve through a separate workflow.

2. **How did you prevent failed document extraction from looping?**
   A document extraction attempt records `processed: true`, including failures. MainAgent checks whether extraction was attempted rather than repeatedly checking whether nonempty text exists. A failed extraction becomes a user-visible response and terminates.

3. **Is the streaming endpoint token streaming?**
   No. The current adapter executes the shared graph, slices the completed answer without changing Markdown or whitespace, and emits NDJSON chunk and final events. This preserves behavior across endpoints but does not reduce time to first generated token. Native model streaming is future work requiring the same shared orchestration boundary.

4. **Where does conversation state live?**
   SQLite stores complete turns and UI metadata. The execution adapter loads bounded recent history before graph invocation. The active graph does not maintain an independent process-local checkpoint history, which previously diverged from visible saved sessions after restart.

5. **How are simultaneous turns and different users isolated?**
   Atomic SQLite transactions protect append operations. A bounded set of process-local locks serializes reading, graph execution and commit for a session in the documented single-worker deployment. Signed HttpOnly visitor cookies identify anonymous browser owners, and ownership rows prevent another visitor from accessing a known session ID. An optional bearer token represents one trusted installation principal; it is not a multiuser identity system.

6. **Why centralize configuration?**
   `govassist/config.py` validates an environment snapshot without loading models or making network calls. It carries database paths, limits, provider configuration and retrieval settings. Existing environment variables take priority over dotenv values, secret fields are omitted from dataclass representations, and old database locations remain usable.

7. **What document formats are processed?**
   The API validates supported PDF/image suffixes against actual signatures or image decoding, enforces byte/pixel limits and uses generated temporary paths. Selectable PDFs use pypdf. Scanned PDFs render through pypdfium2 before EasyOCR; page, bitmap and image resources close explicitly. OCR uses optional CPU dependencies and model weights provisioned with `python -m govassist.documents --prepare-ocr --languages en` into `DATA_DIR/models/easyocr`; runtime requests never download weights. Missing models or packages are explicit errors. Extracted text reaches the active answer context as untrusted data and is not automatically converted into confirmed profile facts.

8. **What is the dense baseline?**
   The existing `BAAI/bge-small-en-v1.5` embedding model is retained. Qdrant performs vector retrieval. Model availability and index coverage must be recorded before reporting a dense baseline. A missing model, package, server or index is a blocked experiment, not a zero score or successful lexical fallback benchmark.

9. **How does keyword retrieval improve on substring matching?**
   `BM25Retriever` normalizes Unicode and case, applies limited documented aliases, removes stopwords and scores query terms with inverse document frequency and document-length normalization. It returns ranked scheme IDs and labels its scores as BM25 scores rather than probabilities of eligibility.

10. **Why use reciprocal rank fusion?**
    Dense cosine scores and BM25 scores have different scales. RRF combines positions using `sum(1 / (c + rank))` for each scheme and deduplicates scheme identities. Its constant and candidate counts are configurable. It avoids an unjustified sum of raw scores.

11. **How do you evaluate retrieval?**
    Examples reference scheme IDs validated against the actual corpus. The runner records ranked IDs and per-query elapsed time. Precision@K divides relevant retrieved schemes by K, Recall@K divides by the number of relevant labeled schemes, Hit Rate@K asks whether any label appears, and reciprocal rank uses the first relevant rank. No-answer examples have separate abstention reporting. K is evaluated at 3, 5 and 10.

12. **What does the grounding guard guarantee?**
    It checks for expected source markers, unsupported numbers and unsupported URLs against supplied evidence, and falls back to explicit source excerpts when generation fails checks. It also instructs the model to treat uploaded/retrieved content as untrusted data. These are useful defenses, not a proof of semantic entailment or immunity to prompt injection; independent claim-level review remains necessary.

13. **Why separate eligibility from the LLM?**
    A search match does not imply eligibility. `govassist/beneficiary.py` evaluates reviewed conditions deterministically, including inclusive numeric boundaries, text membership and unknown information. Conditions return PASS, FAIL, UNKNOWN or NOT_APPLICABLE; aggregate results distinguish likely eligibility, likely ineligibility, missing information and unverified rules. Evidence/source URLs and an explicit reviewed flag are required. No production rules are fabricated from scheme prose.

14. **How does multilingual voice processing avoid double translation?**
    STT uses spoken-language transcription, preserving detected language metadata. The workflow translates into the retrieval language as a separate step and keeps the requested response language. Answer synthesis produces English evidence-grounded text, followed by one localization step that protects source markers and URLs; failed localization discloses English fallback. Native text, transliteration and mixed speech are different cases and need separate evaluation. The client preserves full translation input through bounded chunks and raises explicit errors rather than returning untranslated text as successful translation. Live Sarvam accuracy remains dependent on provider access. The documented STT distinction is supported by [Sarvam's API reference](https://docs.sarvam.ai/api-reference/speech-to-text/transcribe), and chunk limits by [its translation reference](https://docs.sarvam.ai/api-reference/text/translate-text).

15. **What observability exists without a large monitoring stack?**
    Content-free measurements distinguish workflow, retrieval, embedding/vector search where instrumented, LLM, document/OCR, translation and speech stages. The protected metrics endpoint exposes bounded in-process samples and counters; logs include request identifiers and stage duration. Samples reset on restart and do not provide durable tracing or fleet-wide aggregation.

## Five architectural trade-off questions

1. **Why SQLite and one API worker instead of immediately adding PostgreSQL and Redis?**
   The repository already uses SQLite, so preserving its schema reduces migration risk and keeps deployment small. Transactions and session locks address the immediate correctness issues. The lock is process-local and does not coordinate multiple API replicas. Horizontal scaling should introduce shared per-session execution coordination and database ownership semantics before increasing worker count.

2. **Why default to a measured lexical path while keeping dense/hybrid selectable?**
   Lexical retrieval runs without model downloads and provides an honest reproducible baseline. Dense and hybrid are useful experiments, but enabling them by default without validating embeddings, collection contents and workload performance would trade observable behavior for an untested dependency. The experiment runner must distinguish a blocked strategy from degraded production retrieval.

3. **Why preserve scheme sections instead of arbitrary tiny chunks?**
   Eligibility and application instructions contain linked requirements. Section-aware normalization retains that context and provenance. Large sections can exceed an encoder's effective input length; smaller chunks can improve matching but scatter qualifications. Chunk choice needs scheme-level retrieval evaluation and a check that important conditions remain visible to answer generation.

4. **Why conservative profile extraction rather than asking the LLM to infer everything?**
   Explicit first-person self-reports are easier to validate and correct than inferred identity facts. Conservative extraction misses some wording and languages, which is preferable to silently assigning income, gender or age from an uploaded document. Structured opt-in updates remain available, and extraction coverage can be expanded with labeled examples.

5. **When should the application fail closed versus degrade?**
   Unverified webhooks, untrusted media hosts, invalid uploads and unreviewed eligibility rules must fail closed. Missing answer generation can still return retrieved source excerpts if the response clearly discloses that limitation. Missing dense retrieval may use an explicitly labeled lexical fallback in production; evaluations disable such fallback so experiments retain their meaning.

## Five debugging scenarios

1. **A blank scanned PDF causes repeated graph execution.**
   Inspect document state and route transitions. Confirm the extractor records an attempted result even when no text is returned, and that MainAgent handles the error. Check OCR dependency/model availability separately. Reproduce with one bad PDF and assert one extraction attempt and bounded graph termination.

2. **Normal chat works, but streamed chat ignores a document.**
   Compare parsing and execution adapters. Both must pass the same temporary document path to the shared workflow. Check that cleanup happens after the worker finishes, including disconnection. Assert actual extracted PDF text reaches the LLM input in both endpoint tests, with only the external generation call mocked.

3. **Hybrid scores look better, but logs show Qdrant is unavailable.**
   Inspect the returned retriever mode, degraded flag and warnings. A production lexical fallback cannot be reported as hybrid quality. Re-run evaluation with fallback disabled and record the real dependency/index failure. Validate model name, vector dimension, normalization, collection and corpus identity before comparing metrics.

4. **A user reopens an old chat but the model forgets context.**
   Verify the visitor cookie and ownership lookup first, then inspect whether completed turns reached SQLite. Check that the execution adapter reconstructs bounded history from that same session rather than a separate MemorySaver or a default shared ID. Review late browser saves for stale-snapshot rejection instead of lost updates.

5. **A Tamil voice question retrieves an unrelated English scheme.**
   Trace the audio signature, provider transcription mode, returned source language, full transcript, translation boundary and scheme-name preservation using a non-sensitive fixture. Avoid logging the user's recording or transcript. Compare retrieval on original and translated labeled queries; do not infer a translation benefit from one anecdote. If provider access is missing, report that limit and test transport/error contracts separately.
