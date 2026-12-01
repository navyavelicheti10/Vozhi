"""FastAPI delivery adapters over the shared LangGraph workflow."""
import asyncio
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import tempfile
import time
import uuid
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel, Field, ValidationError
from starlette.datastructures import UploadFile as StarletteUploadFile

from govassist.agents.graph import govassist_graph
from govassist.beneficiary import BeneficiaryProfile, extract_profile
from govassist.api import db
from govassist.api.db_utils import init_db as init_schemes_db
from govassist.config import get_settings
from govassist.errors import ServiceError
from govassist.integrations.sarvam import sarvam_client
from govassist.observability import measure, metrics_snapshot, request_id

logging.basicConfig(level=get_settings().log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)
DOCUMENT_SUFFIXES = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
AUDIO_SUFFIXES = {".mp3", ".wav", ".m4a", ".ogg", ".aac", ".flac", ".webm"}
SESSION_PATTERN = r"^[A-Za-z0-9_-]{1,128}$"
COOKIE_NAME = "vozhi_visitor"
_signing_key = None
_rate_buckets = OrderedDict()


class ChatJsonRequest(BaseModel):
    query: str = Field(max_length=get_settings().max_query_chars)
    session_id: str | None = Field(default=None, pattern=SESSION_PATTERN)


class SaveSessionRequest(BaseModel):
    session_id: str = Field(pattern=SESSION_PATTERN)
    title: str = Field(max_length=200)
    messages: list[dict[str, Any]] = Field(max_length=get_settings().session_max_messages)


class ProfileRequest(BaseModel):
    opt_in: Literal[True]
    profile: BeneficiaryProfile


class TTSRequest(BaseModel):
    text: str = Field(min_length=1, max_length=get_settings().max_tts_chars)
    language_code: str = Field(default="en-IN", max_length=16)
    speaker: str | None = Field(default=None, pattern=r"^[a-zA-Z_-]{1,40}$")


class ParsedChatRequest(BaseModel):
    session_id: str
    input_type: str
    query_text: str
    raw_query: str = ""
    transcribed_text: str = ""
    uploaded_document_path: Path | None = None
    uploaded_audio_path: Path | None = None
    uploaded_document_name: str = ""
    query_language_code: str = "en-IN"
    response_language_code: str = "en-IN"


def _cookie_key():
    global _signing_key
    if _signing_key is None:
        path = get_settings().data_dir / ".session_signing_key"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as target:
                target.write(secrets.token_bytes(32))
        except FileExistsError:
            pass
        _signing_key = path.read_bytes()
        if len(_signing_key) != 32:
            raise RuntimeError("Invalid session signing key")
    return _signing_key


def _sign_visitor(visitor):
    return visitor + "." + hmac.new(_cookie_key(), visitor.encode(), hashlib.sha256).hexdigest()


def _visitor_owner(request):
    signed = request.cookies.get(COOKIE_NAME, "")
    visitor, _, signature = signed.partition(".")
    if re.fullmatch(r"[a-f0-9]{32}", visitor) and hmac.compare_digest(_sign_visitor(visitor), signed):
        return visitor, False
    return uuid.uuid4().hex, True


def _safe_error(category, message, status=500):
    return JSONResponse(status_code=status, content={"detail": message, "error": {"category": category, "request_id": request_id.get()}})


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    init_schemes_db()
    get_settings().temp_dir.mkdir(parents=True, exist_ok=True)
    _cookie_key()
    yield


app = FastAPI(title="Vozhi API", version="3.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=list(get_settings().cors_allow_origins),
                   allow_credentials=True, allow_methods=["GET", "POST", "DELETE"],
                   allow_headers=["Content-Type", "Authorization", "X-Request-ID"])


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = uuid.uuid4().hex
    token = request_id.set(rid)
    cookie_needed = False
    try:
        settings = get_settings()
        origin = request.headers.get("origin")
        if request.method not in {"GET", "HEAD", "OPTIONS"} and origin and origin not in settings.cors_allow_origins:
            return _safe_error("origin", "Request origin is not allowed.", 403)
        protected = request.url.path.startswith(("/api/", "/chat", "/tts", "/scrape"))
        authorization = request.headers.get("authorization", "")
        if protected:
            if authorization:
                if not settings.api_token or not hmac.compare_digest(authorization, f"Bearer {settings.api_token}"):
                    return _safe_error("authentication", "The API bearer token is invalid.", 401)
                owner = "installation"
            else:
                owner, cookie_needed = _visitor_owner(request)
            request.state.owner_id = owner
            # Bound total resident limiter state; use peer address, not arbitrary forwarded headers/cookies.
            peer = request.client.host if request.client else "unknown"
            now = time.monotonic()
            bucket = _rate_buckets.setdefault(peer, deque())
            _rate_buckets.move_to_end(peer)
            while bucket and bucket[0] < now - 60:
                bucket.popleft()
            if len(bucket) >= settings.rate_limit_per_minute:
                return _safe_error("rate_limit", "Too many requests. Please try again shortly.", 429)
            bucket.append(now)
            while len(_rate_buckets) > 10000:
                _rate_buckets.popitem(last=False)
        # Enforce a streaming body limit before multipart parsing, including absent/chunked Content-Length.
        if request.method == "POST":
            limit = settings.max_upload_bytes * 2 + settings.max_query_chars * 4 + 65536
            if int(request.headers.get("content-length", "0")) > limit:
                return _safe_error("upload", "Request exceeds the upload size limit.", 413)
            original_receive = request._receive
            total = 0
            async def bounded_receive():
                nonlocal total
                message = await original_receive()
                total += len(message.get("body", b""))
                if total > limit:
                    raise ServiceError("upload", "Request exceeds the upload size limit.", 413)
                return message
            request._receive = bounded_receive
        with measure("http_response_headers"):
            response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        if cookie_needed:
            response.set_cookie(COOKIE_NAME, _sign_visitor(request.state.owner_id), httponly=True,
                                secure=settings.cookie_secure, samesite="lax", max_age=60*60*24*365)
        return response
    except ServiceError as exc:
        return _safe_error(exc.category, exc.message, exc.status_code)
    finally:
        request_id.reset(token)


@app.exception_handler(ServiceError)
async def service_error_handler(_: Request, exc: ServiceError):
    return _safe_error(exc.category, exc.message, exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError):
    # Pydantic's default error input may include personal details.
    return _safe_error("validation", "Invalid request fields or limits.", 422)


@app.exception_handler(Exception)
async def unexpected_error_handler(_: Request, exc: Exception):
    logger.error("request_failed category=%s", type(exc).__name__)
    return _safe_error("internal", "The request could not be completed. Please try again.", 500)


def _require_session(request, session_id, create=False):
    if not re.fullmatch(SESSION_PATTERN, session_id):
        raise HTTPException(422, "Invalid session ID.")
    owner = request.state.owner_id
    if create:
        if not db.claim_session(session_id, owner):
            raise HTTPException(404, "Session not found.")
    elif not db.owns_session(session_id, owner):
        raise HTTPException(404, "Session not found.")


def _require_admin(request):
    token = get_settings().api_token
    if not token or not hmac.compare_digest(request.headers.get("authorization", ""), f"Bearer {token}"):
        raise HTTPException(403, "Configure and provide the API bearer token for administrative operations.")


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/health/ready")
def readiness():
    try:
        db.get_all_sessions()
        return {"status": "ready", "chat_storage": "ok", "retriever": get_settings().retriever_type,
                "generation_configured": bool(get_settings().sarvam_api_key)}
    except Exception:
        raise HTTPException(503, "Storage is unavailable.") from None


@app.get("/api/metrics")
def metrics(request: Request):
    _require_admin(request)
    return metrics_snapshot()


@app.get("/", response_class=HTMLResponse)
def serve_root():
    return '<h1>Vozhi API</h1><p>Government scheme intelligence API. <a href="/docs">API documentation</a></p>'


@app.get("/api/sessions")
def api_get_sessions(request: Request):
    return db.get_owned_sessions(request.state.owner_id)


@app.get("/api/sessions/{session_id}")
def api_get_session(session_id: str, request: Request):
    _require_session(request, session_id)
    messages = db.get_session(session_id)
    if messages is None:
        raise HTTPException(404, "Session not found.")
    return {"messages": messages}


@app.post("/api/sessions")
def api_save_session(req: SaveSessionRequest, request: Request):
    _require_session(request, req.session_id, create=True)
    try:
        with db.session_lock(req.session_id):
            db.save_session(req.session_id, req.title, req.messages)
    except ValueError:
        raise HTTPException(409, "The session changed or the message payload is invalid. Reload before saving.") from None
    return {"status": "ok"}


@app.delete("/api/sessions/{session_id}")
def api_delete_session(session_id: str, request: Request):
    _require_session(request, session_id)
    with db.session_lock(session_id):
        if not db.delete_session(session_id):
            raise HTTPException(404, "Session not found.")
    return {"status": "ok"}


@app.get("/api/sessions/{session_id}/profile")
def api_get_profile(session_id: str, request: Request):
    _require_session(request, session_id)
    return {"enabled": db.profile_enabled(session_id), "profile": db.get_profile(session_id)}


@app.post("/api/sessions/{session_id}/profile")
def api_set_profile(session_id: str, req: ProfileRequest, request: Request):
    _require_session(request, session_id, create=True)
    with db.session_lock(session_id):
        db.save_profile(session_id, req.profile.model_dump(exclude_none=True))
    return {"enabled": True, "profile": db.get_profile(session_id), "notice": "Only explicit self-reports are retained. Delete this profile to stop profile persistence."}


@app.delete("/api/sessions/{session_id}/profile")
def api_clear_profile(session_id: str, request: Request):
    _require_session(request, session_id)
    with db.session_lock(session_id):
        db.clear_profile(session_id)
    return {"enabled": False, "profile": {}}


def _detect_input_type(file):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix in DOCUMENT_SUFFIXES:
        return "document"
    if suffix in AUDIO_SUFFIXES:
        return "audio"
    raise HTTPException(415, "Unsupported upload. Use a PDF, supported image or audio file.")


def _validate_signature(path, kind):
    with path.open("rb") as source:
        head = source.read(32)
    suffix = path.suffix.lower()
    if kind == "document":
        if suffix == ".pdf":
            if not head.startswith(b"%PDF-"):
                raise HTTPException(422, "The uploaded file is not a valid PDF.")
        else:
            from PIL import Image
            try:
                with Image.open(path) as image:
                    expected = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP", ".bmp": "BMP", ".tif": "TIFF", ".tiff": "TIFF"}
                    if image.format != expected[suffix] or image.width * image.height > get_settings().max_image_pixels:
                        raise ValueError("format or size")
                    image.verify()
            except Exception:
                raise HTTPException(422, "The upload is not a valid supported image or exceeds the pixel limit.") from None
    else:
        signatures = {".wav": lambda: head.startswith(b"RIFF") and head[8:12] == b"WAVE",
                      ".mp3": lambda: head.startswith(b"ID3") or head[:1] == b"\xff",
                      ".m4a": lambda: head[4:8] == b"ftyp", ".aac": lambda: head[:1] == b"\xff",
                      ".ogg": lambda: head.startswith(b"OggS"), ".flac": lambda: head.startswith(b"fLaC"),
                      ".webm": lambda: head.startswith(b"\x1a\x45\xdf\xa3")}
        if not signatures[suffix]():
            raise HTTPException(422, "Audio bytes do not match the selected format.")


async def _persist_upload(file, session_id=""):
    kind = _detect_input_type(file)
    settings = get_settings()
    settings.temp_dir.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="vozhi-", suffix=Path(file.filename or "").suffix.lower(), dir=settings.temp_dir)
    path = Path(name)
    try:
        size = 0
        with os.fdopen(fd, "wb") as target:
            while chunk := await file.read(65536):
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise HTTPException(413, "Upload exceeds the configured file size limit.")
                target.write(chunk)
        if size == 0:
            raise HTTPException(422, "The uploaded file is empty.")
        await asyncio.to_thread(_validate_signature, path, kind)
        return path
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()


def _cleanup(parsed):
    for path in (parsed.uploaded_document_path, parsed.uploaded_audio_path):
        if path:
            path.unlink(missing_ok=True)


def _detect_script(text):
    for start, end, code in ((0x0B80, 0x0BFF, "ta-IN"), (0x0900, 0x097F, "hi-IN"),
                              (0x0C00, 0x0C7F, "te-IN"), (0x0C80, 0x0CFF, "kn-IN"),
                              (0x0D00, 0x0D7F, "ml-IN"), (0x0980, 0x09FF, "bn-IN"),
                              (0x0A80, 0x0AFF, "gu-IN"), (0x0A00, 0x0A7F, "pa-IN"), (0x0B00, 0x0B7F, "od-IN")):
        if any(start <= ord(c) <= end for c in text):
            return code
    return "en-IN"


async def _normalize_query(parsed):
    if parsed.uploaded_audio_path:
        with measure("stt"):
            stt = await asyncio.to_thread(sarvam_client.speech_to_text_with_metadata, str(parsed.uploaded_audio_path))
        transcript = stt.get("transcript", "").strip()
        if not transcript:
            raise ServiceError("stt", "No speech could be transcribed. Please try a clearer recording.")
        parsed.transcribed_text = transcript
        parsed.raw_query = "\n".join(v for v in (parsed.raw_query, transcript) if v)
        parsed.query_text = parsed.raw_query
        parsed.query_language_code = stt.get("language_code", "en-IN")
    else:
        parsed.query_language_code = _detect_script(parsed.raw_query)
    script_language = _detect_script(parsed.raw_query)
    if script_language != "en-IN":
        parsed.query_language_code = script_language
    if len(parsed.raw_query) > get_settings().max_query_chars:
        raise HTTPException(422, "Transcribed query exceeds the configured text limit.")
    parsed.response_language_code = parsed.query_language_code
    if parsed.query_language_code != "en-IN" and parsed.query_text:
        # Native greetings can be handled deterministically without a network translation call.
        if parsed.query_text.strip(" !.?") in {"வணக்கம்", "नमस्ते"}:
            parsed.query_text = "hello"
        else:
            with measure("query_translation"):
                result = await asyncio.to_thread(sarvam_client.translate_text, parsed.query_text, "en-IN", parsed.query_language_code)
            parsed.query_text = result["translated_text"]
    if len(parsed.query_text) > get_settings().max_query_chars:
        raise HTTPException(422, "Translated query exceeds the configured text limit.")
    return parsed


async def _parse_chat_request(request):
    parsed = ParsedChatRequest(session_id=uuid.uuid4().hex, input_type="text", query_text="")
    try:
        content_type = request.headers.get("content-type", "").lower()
        if "application/json" in content_type:
            payload = ChatJsonRequest.model_validate(await request.json())
            parsed.session_id = payload.session_id or parsed.session_id
            parsed.raw_query = parsed.query_text = payload.query.strip()
        elif "multipart/form-data" in content_type:
            async with request.form(max_files=2, max_fields=5, max_part_size=get_settings().max_upload_bytes) as form:
                parsed.session_id = str(form.get("session_id") or parsed.session_id)
                parsed.raw_query = parsed.query_text = "\n".join(str(form.get(k) or "").strip() for k in ("query", "text") if form.get(k))
                files = [form.get("file"), form.get("audio_file") or form.get("voice_file")]
                for file in files:
                    if file is None:
                        continue
                    if not isinstance(file, StarletteUploadFile):
                        raise HTTPException(422, "Expected a file upload.")
                    kind = _detect_input_type(file)
                    if (kind == "document" and parsed.uploaded_document_path) or (kind == "audio" and parsed.uploaded_audio_path):
                        raise HTTPException(422, "Upload at most one document and one audio file.")
                    path = await _persist_upload(file)
                    if kind == "document":
                        parsed.uploaded_document_path = path
                        parsed.uploaded_document_name = Path(file.filename or "Document").name
                    else:
                        parsed.uploaded_audio_path = path
                parsed.input_type = "document" if parsed.uploaded_document_path else "audio" if parsed.uploaded_audio_path else "text"
        else:
            raise HTTPException(415, "Use application/json or multipart/form-data.")
        if len(parsed.raw_query) > get_settings().max_query_chars or not re.fullmatch(SESSION_PATTERN, parsed.session_id):
            raise HTTPException(422, "Invalid query length or session ID.")
        _require_session(request, parsed.session_id, create=True)
        return await _normalize_query(parsed)
    except (ValidationError, json.JSONDecodeError):
        _cleanup(parsed)
        raise HTTPException(422, "Invalid chat request.") from None
    except BaseException:
        _cleanup(parsed)
        raise


def _build_state(input_type, query_text, session_id, uploaded_file_path=None, transcribed_text="", raw_query="", query_language_code="en-IN", response_language_code="en-IN"):
    history = db.get_session(session_id) or []
    messages = []
    for message in history[-get_settings().history_max_messages:]:
        content = str(message.get("content", ""))[:4000]
        if message.get("role") == "user":
            messages.append(HumanMessage(content=content))
        elif message.get("role") == "assistant":
            messages.append(AIMessage(content=content))
    messages.append(HumanMessage(content=query_text or "Explain this uploaded document."))
    return {"messages": messages, "input_type": input_type, "raw_query": raw_query or query_text,
            "current_query": query_text, "transcribed_text": transcribed_text,
            "uploaded_file_path": str(uploaded_file_path) if uploaded_file_path else None,
            "query_language_code": query_language_code, "response_language_code": response_language_code,
            "documents_extracted": {}, "user_profile": db.get_profile(session_id) or {},
            "retrieved_schemes": [], "synergy_schemes": [], "rag_completed": False,
            "citations": [], "sources": [], "final_package": "", "confidence_score": 0.0,
            "warnings": [], "eligibility_results": []}


def _format_chat_response(session_id, state):
    return {"session_id": session_id, "input_type": state.get("input_type"), "query": state.get("current_query", ""),
            "raw_query": state.get("raw_query", ""), "transcribed_text": state.get("transcribed_text", ""),
            "query_language_code": state.get("query_language_code", "en-IN"), "response_language_code": state.get("response_language_code", "en-IN"),
            "answer": state.get("final_package", ""), "confidence": state.get("confidence_score", 0.0),
            "confidence_type": "unverified; retrieval scores are not eligibility probabilities",
            "matches": [{key: value for key, value in scheme.items() if key not in {"raw_json", "search_text"}} for scheme in state.get("retrieved_schemes", [])], "synergy_schemes": [],
            "documents_extracted": state.get("documents_extracted", {}), "citations": state.get("citations", []),
            "sources": state.get("sources", []), "warnings": state.get("warnings", []),
            "retrieval": state.get("retrieval_metadata", {}), "eligibility": state.get("eligibility_results", [])}


def _execute_chat(parsed):
    # One lock covers reading history, graph execution and commit; both endpoints use this exact adapter.
    with db.session_lock(parsed.session_id), measure("workflow"):
        state = _build_state(parsed.input_type, parsed.query_text, parsed.session_id, parsed.uploaded_document_path,
                             parsed.transcribed_text, parsed.raw_query, parsed.query_language_code, parsed.response_language_code)
        state["user_profile"] = extract_profile(parsed.query_text, state["user_profile"]).model_dump(exclude_none=True)
        state["profile_enabled"] = db.profile_enabled(parsed.session_id)
        result = govassist_graph.invoke(state, config={"recursion_limit": get_settings().graph_recursion_limit})
        payload = _format_chat_response(parsed.session_id, result)
        # Never persist extracted document contents, inferred identity fields or whole retrieved records.
        metadata = {key: payload[key] for key in ("citations", "sources", "confidence")}
        metadata["response_language_code"] = payload["response_language_code"]
        db.append_turn(parsed.session_id, parsed.raw_query or "Uploaded document", payload["answer"], metadata)
        if state.get("profile_enabled"):
            db.save_profile(parsed.session_id, state["user_profile"])
        return payload


@app.post("/chat")
async def chat(request: Request):
    parsed = await _parse_chat_request(request)
    task = asyncio.create_task(asyncio.to_thread(_execute_chat, parsed))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        task.add_done_callback(lambda done: (_cleanup(parsed), done.exception() if not done.cancelled() else None))
        raise
    finally:
        if task.done():
            _cleanup(parsed)


def _iter_answer_chunks(answer, chunk_size=None):
    chunk_size = chunk_size or get_settings().stream_chunk_chars
    # Slice actual text to preserve Markdown/newlines byte-for-byte when concatenated.
    return [answer[i:i+chunk_size] for i in range(0, len(answer), chunk_size)]


@app.post("/chat/stream")
async def chat_stream(request: Request):
    parsed = await _parse_chat_request(request)
    async def event_stream():
        task = asyncio.create_task(asyncio.to_thread(_execute_chat, parsed))
        try:
            if parsed.transcribed_text:
                yield json.dumps({"type": "transcript", "content": parsed.transcribed_text}) + "\n"
            # Shield the worker: cancellation must not delete its document during extraction.
            result = await asyncio.shield(task)
            for chunk in _iter_answer_chunks(result["answer"]):
                yield json.dumps({"type": "chunk", "content": chunk}) + "\n"
            yield json.dumps({"type": "final", "data": result}) + "\n"
        except ServiceError as exc:
            yield json.dumps({"type": "error", "detail": exc.message, "category": exc.category}) + "\n"
        except asyncio.CancelledError:
            task.add_done_callback(lambda done: (_cleanup(parsed), done.exception() if not done.cancelled() else None))
            raise
        except Exception as exc:
            logger.error("stream_failed category=%s", type(exc).__name__)
            yield json.dumps({"type": "error", "detail": "The chat request failed. Please try again.", "category": "internal"}) + "\n"
        finally:
            if task.done():
                _cleanup(parsed)
    return StreamingResponse(event_stream(), media_type="application/x-ndjson", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/tts")
async def text_to_speech(req: TTSRequest):
    if not req.text.strip():
        raise HTTPException(422, "Text is required.")
    if req.language_code not in {"en-IN", "hi-IN", "ta-IN", "te-IN", "bn-IN", "kn-IN", "ml-IN", "mr-IN", "gu-IN", "pa-IN", "od-IN"}:
        raise HTTPException(422, "Unsupported speech language.")
    with measure("tts"):
        audio = await asyncio.to_thread(sarvam_client.text_to_speech_bytes, req.text, req.language_code, req.speaker)
    return Response(audio, media_type="audio/wav")


@app.post("/scrape")
def scrape(request: Request, background_tasks: BackgroundTasks, ingest_after_scrape: bool = False):
    _require_admin(request)
    if ingest_after_scrape and get_settings().qdrant_mode == "local":
        raise HTTPException(409, "Stop the API before indexing local Qdrant, or use QDRANT_MODE=server.")
    def run():
        import subprocess
        import sys
        try:
            completed = subprocess.run([sys.executable, str(get_settings().project_root / "scrape.py")],
                cwd=get_settings().project_root, env={**os.environ, "AUTO_INGEST": str(ingest_after_scrape).lower()},
                timeout=get_settings().scrape_job_timeout_seconds, capture_output=True)
            logger.info("scrape_finished returncode=%s", completed.returncode)
        except Exception as exc:
            logger.error("scrape_failed category=%s", type(exc).__name__)
    background_tasks.add_task(run)
    return {"status": "accepted", "ingest_after_scrape": ingest_after_scrape}


async def _process_twilio_message_bg(msg_data):
    from govassist.integrations.twilio import twilio_client
    parsed = ParsedChatRequest(session_id="wa-" + hmac.new(_cookie_key(), str(msg_data.get("from", "")).encode(), hashlib.sha256).hexdigest(),
                               input_type="text", raw_query=str(msg_data.get("body", "")), query_text=str(msg_data.get("body", "")))
    try:
        if not db.claim_session(parsed.session_id, "twilio"):
            raise ServiceError("session", "WhatsApp session unavailable.")
        media_url = msg_data.get("media_url")
        if media_url:
            media_type = str(msg_data.get("media_type", "")).lower()
            suffix = {"application/pdf": ".pdf", "image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "audio/ogg": ".ogg", "audio/mpeg": ".mp3", "audio/wav": ".wav", "audio/mp4": ".m4a"}.get(media_type)
            if not suffix:
                raise ServiceError("upload", "Unsupported WhatsApp media.", 415)
            fd, name = tempfile.mkstemp(dir=get_settings().temp_dir, suffix=suffix, prefix="wa-")
            os.close(fd)
            path = Path(name)
            path.unlink()  # The exclusive downloader creates its own file.
            if media_type.startswith("audio/"):
                parsed.uploaded_audio_path, parsed.input_type = path, "audio"
            else:
                parsed.uploaded_document_path, parsed.input_type = path, "document"
            await asyncio.to_thread(twilio_client.download_media, media_url, str(path))
            await asyncio.to_thread(_validate_signature, path, parsed.input_type)
        await _normalize_query(parsed)
        result = await asyncio.to_thread(_execute_chat, parsed)
        await asyncio.to_thread(twilio_client.send_proactive_message, msg_data["from"], result["answer"])
    except Exception as exc:
        logger.error("whatsapp_failed category=%s", getattr(exc, "category", type(exc).__name__))
        # The signed inbound request authorizes a response; make a single honest failure attempt.
        try:
            await asyncio.to_thread(twilio_client.send_proactive_message, msg_data["from"],
                                    "Vozhi could not process this message. Please retry or send a text question.")
        except Exception:
            logger.error("whatsapp_error_delivery_failed")
    finally:
        _cleanup(parsed)


@app.post("/webhook/twilio")
async def twilio_webhook(request: Request, background_tasks: BackgroundTasks):
    from govassist.integrations.twilio import twilio_client
    form = dict(await request.form(max_files=0, max_fields=40))
    if not twilio_client.validate_webhook(str(request.url), form, request.headers.get("X-Twilio-Signature", "")):
        raise HTTPException(403, "Invalid webhook signature.")
    sid = str(form.get("MessageSid", ""))
    if not sid or not re.fullmatch(r"[A-Za-z0-9]{1,64}", sid):
        raise HTTPException(422, "Invalid webhook message ID.")
    if db.register_webhook_event(sid):
        background_tasks.add_task(_process_twilio_message_bg, twilio_client.parse_incoming_message(form))
    return Response('<?xml version="1.0" encoding="UTF-8"?><Response/>', media_type="application/xml")
