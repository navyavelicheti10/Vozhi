"""Environment configuration shared by runtime, ingestion and evaluation."""

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import shlex
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_env_file(file_path: str | Path = PROJECT_ROOT / ".env") -> None:
    """Load simple dotenv assignments without overriding process variables.

    Quoted values, optional ``export`` and comments are supported. Values are
    never interpolated or executed. Only the explicit file is consulted.
    """
    path = Path(file_path)
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as source:
        for raw in source:
            line = raw.strip()
            if line.startswith("export "):
                line = line[7:].lstrip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
                continue
            try:
                pieces = shlex.split(value, comments=True, posix=True)
            except ValueError:
                raise ValueError(f"Invalid quoted value for {key} in environment file") from None
            os.environ.setdefault(key, " ".join(pieces))


def _path(name: str, default: Path) -> Path:
    value = Path(os.getenv(name, "").strip() or str(default)).expanduser()
    return value if value.is_absolute() else PROJECT_ROOT / value


def _int(name: str, default: int, minimum: int = 1, maximum: int = 10**9) -> int:
    value = int(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def _bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name, str(default)).lower().strip()
    if value not in {"true", "false", "1", "0", "yes", "no"}:
        raise ValueError(f"{name} must be a boolean")
    return value in {"true", "1", "yes"}


def _float(name: str, default: float, minimum: float, maximum: float) -> float:
    value = float(os.getenv(name, str(default)))
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def _csv(name: str, default: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in os.getenv(name, default).split(",") if part.strip())


def _url(name: str, default: str) -> str:
    value = os.getenv(name, default).strip().rstrip("/")
    try:
        parsed = urlsplit(value)
        valid = parsed.scheme in {"https", "http"} and parsed.hostname and not parsed.username and not parsed.password
        valid = valid and parsed.port != 0 and not parsed.query and not parsed.fragment
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be an HTTP(S) URL without credentials, query or fragment")
    return value


def _endpoint(name: str, default: str) -> str:
    value = os.getenv(name, default).strip()
    if not value.startswith("/") or value.startswith("//") or any(char in value for char in (":", "?", "#", "\\")):
        raise ValueError(f"{name} must be an absolute API path on SARVAM_BASE_URL")
    return value


_DEFAULT_CATEGORY_URLS = (
    "https://www.myscheme.gov.in/search/category/Agriculture,Rural%20%26%20Environment",
    "https://www.myscheme.gov.in/search/category/Banking,Financial%20Services%20and%20Insurance",
    "https://www.myscheme.gov.in/search/category/Education%20%26%20Learning",
    "https://www.myscheme.gov.in/search/category/Health%20%26%20Wellness",
    "https://www.myscheme.gov.in/search/category/Women%20and%20Child",
)


def _category_urls() -> tuple[str, ...]:
    try:
        values = json.loads(os.getenv("SCRAPE_CATEGORY_URLS", json.dumps(_DEFAULT_CATEGORY_URLS)))
        if not isinstance(values, list) or not values or not all(isinstance(value, str) and value.strip() for value in values):
            raise ValueError
    except (ValueError, TypeError):
        raise ValueError("SCRAPE_CATEGORY_URLS must be a nonempty JSON array of URLs") from None
    return tuple(values)


@dataclass(frozen=True)
class Settings:
    project_root: Path
    data_dir: Path
    chat_db_path: Path
    schemes_db_path: Path
    temp_dir: Path
    schemes_file: Path
    qdrant_mode: str
    qdrant_local_path: Path
    qdrant_url: str
    qdrant_api_key: str = field(repr=False)
    qdrant_collection: str
    embedding_model: str
    retriever_type: str
    retrieval_top_k: int
    dense_top_k: int
    keyword_top_k: int
    rrf_k: int
    similarity_threshold: float
    reranking_enabled: bool
    reranker_model: str
    reranker_candidates: int
    cors_allow_origins: tuple[str, ...]
    max_upload_bytes: int
    max_query_chars: int
    max_document_chars: int
    max_pdf_pages: int
    external_timeout_seconds: int
    llm_timeout_seconds: int
    api_token: str = field(repr=False)
    session_max_messages: int
    session_max_bytes: int
    rate_limit_per_minute: int
    sarvam_api_key: str = field(repr=False)
    sarvam_base_url: str
    sarvam_chat_model: str
    twilio_account_sid: str = field(repr=False)
    twilio_auth_token: str = field(repr=False)
    twilio_whatsapp_number: str
    twilio_webhook_url: str
    twilio_media_hosts: tuple[str, ...]
    sarvam_reasoning_effort: str | None
    log_level: str
    max_tts_chars: int
    sarvam_stt_model: str
    sarvam_translation_model: str
    sarvam_tts_model: str
    sarvam_chat_endpoint: str
    sarvam_stt_endpoint: str
    sarvam_translation_endpoint: str
    sarvam_tts_endpoint: str
    sarvam_tts_speaker: str
    sarvam_tts_pace: float
    sarvam_tts_sample_rate: int
    sarvam_translation_mode: str
    llm_temperature: float
    llm_max_tokens: int
    document_max_tokens: int
    graph_recursion_limit: int
    stream_chunk_chars: int
    history_max_messages: int
    max_image_pixels: int
    embedding_local_files_only: bool
    embedding_cache_dir: Path | None
    ocr_model_dir: Path
    ocr_default_languages: tuple[str, ...]
    ocr_detector: str
    ocr_recognizer: str
    bm25_k1: float
    bm25_b: float
    chunk_max_chars: int
    seed_schemes: bool
    force_recreate_collection: bool
    auto_ingest: bool
    api_host: str
    api_port: int
    api_reload: bool
    api_base_url: str
    cookie_secure: bool
    scrape_category_urls: tuple[str, ...]
    scrape_allowed_hosts: tuple[str, ...]
    scrape_output_file: Path
    scrape_max_schemes_per_category: int
    scrape_request_delay: float
    scrape_max_retries: int
    scrape_navigation_timeout_ms: int
    scrape_dynamic_wait_ms: int
    scrape_scroll_passes: int
    scrape_scroll_wait_ms: int
    scrape_job_timeout_seconds: int
    scrape_user_agent: str



def get_settings() -> Settings:
    """Return validated configuration; no clients, models or data are initialized."""
    load_env_file()
    data_dir = _path("DATA_DIR", PROJECT_ROOT / "data")
    origins = tuple(part.strip() for part in os.getenv(
        "CORS_ALLOW_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000"
    ).split(",") if part.strip())
    if "*" in origins:
        raise ValueError("CORS_ALLOW_ORIGINS must contain explicit trusted origins")
    retriever_type = os.getenv("RETRIEVER_TYPE", "keyword").strip().lower()
    if retriever_type not in {"keyword", "dense", "hybrid"}:
        raise ValueError("RETRIEVER_TYPE must be keyword, dense or hybrid")
    threshold = _float("SIMILARITY_THRESHOLD", .35, 0, 1)
    qdrant_mode = os.getenv("QDRANT_MODE", "local").strip().lower()
    if qdrant_mode not in {"local", "server"}:
        raise ValueError("QDRANT_MODE must be local or server")
    reasoning = os.getenv("SARVAM_REASONING_EFFORT", "none").strip().lower()
    if reasoning not in {"", "none", "null", "off", "low", "medium", "high", "max"}:
        raise ValueError("SARVAM_REASONING_EFFORT must be none, low, medium, high or max")
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ValueError("LOG_LEVEL must be a standard logging level")
    return Settings(
        project_root=PROJECT_ROOT,
        data_dir=data_dir,
        # Preserve existing installations unless paths are explicitly configured.
        chat_db_path=_path("CHAT_DB_PATH", (PROJECT_ROOT / "govassist/api/chat_history.db") if (PROJECT_ROOT / "govassist/api/chat_history.db").exists() else data_dir / "chat_history.db"),
        schemes_db_path=_path("SCHEMES_DB_PATH", (PROJECT_ROOT / "govassist/api/schemes.db") if (PROJECT_ROOT / "govassist/api/schemes.db").exists() else data_dir / "schemes.db"),
        temp_dir=_path("TEMP_DIR", PROJECT_ROOT / "temp_uploads"),
        schemes_file=_path("SCHEMES_FILE", data_dir / "raw/scheme.json"),
        qdrant_mode=qdrant_mode,
        qdrant_local_path=_path("QDRANT_LOCAL_PATH", PROJECT_ROOT / "qdrant_data"),
        qdrant_url=_url("QDRANT_URL", "http://localhost:6333"),
        qdrant_api_key=os.getenv("QDRANT_API_KEY", ""),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "schemes"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        retriever_type=retriever_type,
        retrieval_top_k=_int("RETRIEVAL_TOP_K", 5, maximum=50),
        dense_top_k=_int("DENSE_TOP_K", 20, maximum=100),
        keyword_top_k=_int("KEYWORD_TOP_K", 20, maximum=100),
        rrf_k=_int("RRF_K", 60, maximum=1000),
        similarity_threshold=threshold,
        reranking_enabled=_bool("RERANKING_ENABLED"),
        reranker_model=os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        reranker_candidates=_int("RERANKER_CANDIDATES", 20, maximum=100),
        cors_allow_origins=origins,
        max_upload_bytes=_int("MAX_UPLOAD_BYTES", 10 * 1024 * 1024),
        max_query_chars=_int("MAX_QUERY_CHARS", 8000),
        max_document_chars=_int("MAX_DOCUMENT_CHARS", 20000),
        max_pdf_pages=_int("MAX_PDF_PAGES", 30, maximum=500),
        external_timeout_seconds=_int("EXTERNAL_TIMEOUT_SECONDS", 30, maximum=300),
        llm_timeout_seconds=_int("LLM_TIMEOUT_SECONDS", 90, maximum=600),
        api_token=os.getenv("API_TOKEN", ""),
        session_max_messages=_int("SESSION_MAX_MESSAGES", 500, minimum=2, maximum=10000),
        session_max_bytes=_int("SESSION_MAX_BYTES", 2 * 1024 * 1024),
        rate_limit_per_minute=_int("RATE_LIMIT_PER_MINUTE", 60, maximum=100000),
        sarvam_api_key=os.getenv("SARVAM_API_KEY", "").strip(),
        sarvam_base_url=_url("SARVAM_BASE_URL", "https://api.sarvam.ai"),
        sarvam_chat_model=os.getenv("SARVAM_CHAT_MODEL", "sarvam-105b").strip() or "sarvam-105b",
        twilio_account_sid=os.getenv("TWILIO_ACCOUNT_SID", ""),
        twilio_auth_token=os.getenv("TWILIO_AUTH_TOKEN", ""),
        twilio_whatsapp_number=os.getenv("TWILIO_WHATSAPP_NUMBER", "whatsapp:+14155238886"),
        twilio_webhook_url=os.getenv("TWILIO_WEBHOOK_URL", ""),
        twilio_media_hosts=tuple(host.strip().lower() for host in os.getenv(
            "TWILIO_MEDIA_HOSTS", "api.twilio.com"
        ).split(",") if host.strip()),
        sarvam_reasoning_effort=reasoning if reasoning in {"low", "medium", "high", "max"} else None,
        log_level=log_level,
        max_tts_chars=_int("MAX_TTS_CHARS", 8000, maximum=20000),
        sarvam_stt_model=os.getenv("SARVAM_STT_MODEL", "saaras:v3"),
        sarvam_translation_model=os.getenv("SARVAM_TRANSLATION_MODEL", "mayura:v1"),
        sarvam_tts_model=os.getenv("SARVAM_TTS_MODEL", "bulbul:v3"),
        sarvam_chat_endpoint=_endpoint("SARVAM_CHAT_ENDPOINT", "/v1/chat/completions"),
        sarvam_stt_endpoint=_endpoint("SARVAM_STT_ENDPOINT", "/speech-to-text"),
        sarvam_translation_endpoint=_endpoint("SARVAM_TRANSLATION_ENDPOINT", "/translate"),
        sarvam_tts_endpoint=_endpoint("SARVAM_TTS_ENDPOINT", "/text-to-speech"),
        sarvam_tts_speaker=os.getenv("SARVAM_TTS_SPEAKER", "shubh"),
        sarvam_tts_pace=_float("SARVAM_TTS_PACE", 1, .5, 2),
        sarvam_tts_sample_rate=_int("SARVAM_TTS_SAMPLE_RATE", 24000, minimum=8000, maximum=48000),
        sarvam_translation_mode=os.getenv("SARVAM_TRANSLATION_MODE", "modern-colloquial"),
        llm_temperature=_float("LLM_TEMPERATURE", .2, 0, 2),
        llm_max_tokens=_int("LLM_MAX_TOKENS", 1400, maximum=32000),
        document_max_tokens=_int("DOCUMENT_MAX_TOKENS", 1200, maximum=32000),
        graph_recursion_limit=_int("GRAPH_RECURSION_LIMIT", 12, minimum=8, maximum=100),
        stream_chunk_chars=_int("STREAM_CHUNK_CHARS", 120, maximum=10000),
        history_max_messages=_int("HISTORY_MAX_MESSAGES", 12, maximum=100),
        max_image_pixels=_int("MAX_IMAGE_PIXELS", 25000000, maximum=100000000),
        embedding_local_files_only=_bool("EMBEDDING_LOCAL_FILES_ONLY"),
        embedding_cache_dir=_path("EMBEDDING_CACHE_DIR", data_dir / "models/embeddings") if os.getenv("EMBEDDING_CACHE_DIR", "").strip() else None,
        ocr_model_dir=_path("OCR_MODEL_DIR", data_dir / "models/easyocr"),
        ocr_default_languages=_csv("OCR_DEFAULT_LANGUAGES", "en"),
        ocr_detector=os.getenv("OCR_DETECTOR", "craft"),
        ocr_recognizer=os.getenv("OCR_RECOGNIZER", "standard"),
        bm25_k1=_float("BM25_K1", 1.5, .01, 10),
        bm25_b=_float("BM25_B", .75, 0, 1),
        chunk_max_chars=_int("CHUNK_MAX_CHARS", 1600, minimum=200, maximum=20000),
        seed_schemes=_bool("SEED_SCHEMES", True),
        force_recreate_collection=_bool("FORCE_RECREATE_COLLECTION"),
        auto_ingest=_bool("AUTO_INGEST"),
        api_host=os.getenv("API_HOST", "127.0.0.1"),
        api_port=_int("API_PORT", 8000, maximum=65535),
        api_reload=_bool("API_RELOAD"),
        api_base_url=_url("API_BASE_URL", "http://127.0.0.1:8000"),
        cookie_secure=_bool("COOKIE_SECURE"),
        scrape_category_urls=_category_urls(),
        scrape_allowed_hosts=_csv("SCRAPE_ALLOWED_HOSTS", "www.myscheme.gov.in,myscheme.gov.in"),
        scrape_output_file=_path("SCRAPE_OUTPUT_FILE", data_dir / "raw/scheme.json"),
        scrape_max_schemes_per_category=_int("MAX_SCHEMES_PER_CATEGORY", 0, minimum=0),
        scrape_request_delay=_float("SCRAPE_REQUEST_DELAY", 1.5, 0, 60),
        scrape_max_retries=_int("SCRAPE_MAX_RETRIES", 2, minimum=0, maximum=10),
        scrape_navigation_timeout_ms=_int("SCRAPE_NAVIGATION_TIMEOUT_MS", 30000, maximum=300000),
        scrape_dynamic_wait_ms=_int("SCRAPE_DYNAMIC_WAIT_MS", 7000, minimum=0, maximum=60000),
        scrape_scroll_passes=_int("SCRAPE_SCROLL_PASSES", 10, minimum=0, maximum=100),
        scrape_scroll_wait_ms=_int("SCRAPE_SCROLL_WAIT_MS", 1500, minimum=0, maximum=10000),
        scrape_job_timeout_seconds=_int("SCRAPE_JOB_TIMEOUT_SECONDS", 3600, maximum=86400),
        scrape_user_agent=os.getenv("SCRAPE_USER_AGENT", "VozhiResearchBot/1.0 (government scheme research)"),
    )
