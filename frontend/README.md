# GovAssist Frontend

This is the active GovAssist web UI built with Next.js.

## What it does

- Restores the active conversation, or the most recently saved conversation
- Reads completed turns persisted by the backend; never overwrites server history with partial browser snapshots
- Streams assistant responses from `POST /chat/stream`
- Supports:
  - text chat
  - document upload
  - in-browser microphone recording for speech-to-text chat
  - click-to-listen playback for assistant responses via `POST /tts`

## Development

```bash
npm ci
npm run dev
```

Open `http://localhost:3000`.

Use Node.js 22.18+ (the protocol tests use built-in TypeScript support). The default configuration proxies API calls through Next.js to `http://127.0.0.1:8000`, keeping the browser on one origin. Configure the server-side proxy destination when needed:

```bash
BACKEND_INTERNAL_URL=http://127.0.0.1:8000
```

The root `.env` supplies public frontend settings automatically. Process variables or `frontend/.env.local` override shared defaults before starting/building Next.js:

```bash
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
NEXT_PUBLIC_WHATSAPP_NUMBER=+14155238886
NEXT_PUBLIC_WHATSAPP_JOIN_CODE=join grandfather-held
```

If `NEXT_PUBLIC_API_BASE_URL` is omitted, the UI uses same-origin relative paths.
Cross-origin requests include cookies and require the backend to allow the frontend origin. Prefer the same-origin proxy for deployments. All `NEXT_PUBLIC_*` values are visible to browsers. Never expose the backend admin `API_TOKEN`, Sarvam keys, or Twilio secrets in frontend variables. The browser uses a signed ownership cookie and does not send an admin bearer token.
Production builds record the proxy rewrites and browser environment values at build time. Rebuild after changing them. `shadcn` supplies build-time CSS and is installed with the development dependencies during the image build.

## Important behavior

- Text requests are sent as JSON.
- Document and audio requests are sent as `multipart/form-data`.
- Audio recorded from the mic is uploaded to the backend, transcribed with Sarvam, and then passed into the Sarvam-backed RAG flow.
- Document uploads run through the same backend graph path as text and audio chat.
- Chat responses use NDJSON delivery after graph completion, rather than live LLM token streaming.
- Interrupted responses and malformed frames show an error. Chat switching and duplicate sends are blocked during a request or recording.
- The server saves successful turns. Failed attempts shown in the browser may disappear after reloading. Clearing browser cookies also changes the anonymous session owner.
- "Remember eligibility details" is optional per conversation. Enabling it calls the profile opt-in API; explicit details shared in later messages can be extracted by the server. Unchecking clears/disables the structured profile while keeping chat messages. You can correct remembered details in later messages.
- Attachments are limited in the browser to nonempty PDF/images of at most 10 MB. Server validation remains authoritative. Recordings stop automatically after two minutes.
- The WhatsApp button uses the configured number/code; no sandbox number or unrelated static QR is assumed.
- System fonts keep builds independent of Google Fonts downloads.

## Verification

```bash
npm test
npm run typecheck
npm run lint
npm run build
```

The dependency-free Node tests exercise actual NDJSON byte framing (including Tamil/Hindi), interruption/error handling, session selection, upload checks, and source URL validation.

The optional browser smoke uses the backend's existing Playwright extra, a real Chromium browser, and running frontend/backend services. Configure disposable backend databases, `SARVAM_API_KEY=''`, and the frontend origin in `CORS_ALLOW_ORIGINS`, then run from the repository root:

```bash
VOZHI_BROWSER_URL=http://127.0.0.1:3000 .venv/bin/python frontend/tests/browser_smoke.py
```

Set `PLAYWRIGHT_CHROMIUM_EXECUTABLE` to an existing Chromium binary if the browser installed for Playwright is unavailable. The smoke uses no network mocks: it checks actual streaming chat, reload, signed-cookie history ownership, duplicate-send prevention, profile consent/extraction/clear, PDF upload, and invalid-file handling. Its document assertion deliberately expects the disclosed extractive fallback with the provider key disabled. Live STT/TTS and physical microphone/playback still require hardware and provider credentials.

Verified on 2026-12-01: 10 Node tests passed; lint, typecheck, standalone production build, and local HTML/CSS/JS HTTP startup passed. The browser smoke passed 8 checks with no page errors or unexpected console errors (one documented profile GET 404 for a new unsaved conversation). The final npm install audited 509 packages and reported 0 vulnerabilities; the offline npm-ci dry run also passed.

The lockfile retains the Next.js 15 line with its 15.5.29 security patch ([maintainer advisory](https://github.com/vercel/next.js/security/advisories/GHSA-pc58-hwjq-p385)). Two narrow overrides keep Next's PostCSS on 8.5.34 ([patched from 8.5.23](https://github.com/postcss/postcss/security/advisories/GHSA-fxqj-rqcc-2cmp)) and the legacy brace-expansion 1.x branch on 1.1.21. These preserve their major versions and avoid an unrelated framework migration. Review overrides when upgrading the framework or lint tooling.

Configuration follow-up: public request/API/recording timeouts, upload/frame limits and the WhatsApp base URL are configurable. The browser omits a hardcoded TTS speaker so the backend uses `SARVAM_TTS_SPEAKER`. Only the public/proxy allowlist is copied from the shared `.env`; Sarvam/admin credentials remain server-side.
