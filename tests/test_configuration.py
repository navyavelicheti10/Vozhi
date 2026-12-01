"""Environment wiring: real configuration with mocked inference/network boundaries."""
import base64
import io
import sys
import wave
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from govassist.config import get_settings
from govassist.integrations.sarvam import SarvamAIClient


def _wav():
    target = io.BytesIO()
    with wave.open(target, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(24000)
        audio.writeframes(b"\x01\x00" * 20)
    return target.getvalue()


def test_all_sarvam_models_endpoints_and_generation_settings_reach_provider(monkeypatch, tmp_path):
    overrides = {
        "SARVAM_API_KEY": "test-only-placeholder", "SARVAM_BASE_URL": "https://provider.example",
        "SARVAM_CHAT_MODEL": "configured-chat", "SARVAM_STT_MODEL": "configured-stt",
        "SARVAM_TRANSLATION_MODEL": "configured-translation", "SARVAM_TTS_MODEL": "configured-tts",
        "SARVAM_CHAT_ENDPOINT": "/chat", "SARVAM_STT_ENDPOINT": "/stt",
        "SARVAM_TRANSLATION_ENDPOINT": "/translation", "SARVAM_TTS_ENDPOINT": "/tts",
        "SARVAM_TTS_SPEAKER": "configured-speaker", "SARVAM_TTS_PACE": "1.2",
        "SARVAM_TTS_SAMPLE_RATE": "24000", "LLM_TEMPERATURE": "0.4", "LLM_MAX_TOKENS": "333",
    }
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)
    captured = []
    audio_bytes = _wav()
    def post(url, **kwargs):
        captured.append((url, kwargs))
        if url.endswith("/chat"):
            body = {"choices": [{"message": {"content": "Test output"}}]}
        elif url.endswith("/stt"):
            body = {"transcript": "Test speech", "language_code": "en-IN"}
        elif url.endswith("/translation"):
            body = {"translated_text": "Test translation", "source_language_code": "ta-IN"}
        else:
            body = {"audios": [base64.b64encode(audio_bytes).decode()]}
        return Mock(status_code=200, json=lambda: body)
    monkeypatch.setattr("govassist.integrations.sarvam.requests.post", post)
    provider = SarvamAIClient()
    assert provider.chat_completion([{"role": "user", "content": "Test question"}]) == "Test output"
    path = tmp_path / "speech.wav"
    path.write_bytes(audio_bytes)
    assert provider.speech_to_text_with_metadata(str(path))["transcript"] == "Test speech"
    assert provider.translate_text("வணக்கம்", "en-IN")["translated_text"] == "Test translation"
    assert provider.text_to_speech_bytes("Test speech").startswith(b"RIFF")
    assert [url for url, _ in captured] == ["https://provider.example" + path for path in ("/chat", "/stt", "/translation", "/tts")]
    assert [payload.get("json", payload.get("data"))["model"] for _, payload in captured] == ["configured-chat", "configured-stt", "configured-translation", "configured-tts"]
    assert captured[0][1]["json"]["temperature"] == .4
    assert captured[0][1]["json"]["max_tokens"] == 333
    assert captured[-1][1]["json"]["speaker"] == "configured-speaker"
    assert captured[-1][1]["json"]["pace"] == 1.2
    assert all(kwargs["allow_redirects"] is False for _, kwargs in captured)


def test_embedding_configuration_reaches_lazy_model_constructor(monkeypatch, tmp_path):
    from govassist.rag.embeddings import EmbeddingService
    constructor = Mock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=constructor))
    monkeypatch.setenv("EMBEDDING_MODEL", "configured-embedding")
    monkeypatch.setenv("EMBEDDING_LOCAL_FILES_ONLY", "true")
    monkeypatch.setenv("EMBEDDING_CACHE_DIR", str(tmp_path / "weights"))
    EmbeddingService()
    constructor.assert_called_once_with("configured-embedding", local_files_only=True, cache_folder=str(tmp_path / "weights"))


def test_ocr_configuration_reaches_reader_without_download(monkeypatch, tmp_path):
    from govassist.documents import _build_reader
    constructor = Mock()
    monkeypatch.setitem(sys.modules, "easyocr", SimpleNamespace(Reader=constructor))
    monkeypatch.setenv("OCR_MODEL_DIR", str(tmp_path / "ocr"))
    monkeypatch.setenv("OCR_DETECTOR", "dbnet18")
    monkeypatch.setenv("OCR_RECOGNIZER", "english_g2")
    _build_reader(["en"])
    kwargs = constructor.call_args.kwargs
    assert kwargs["model_storage_directory"] == str(tmp_path / "ocr")
    assert kwargs["detect_network"] == "dbnet18"
    assert kwargs["recog_network"] == "english_g2"
    assert kwargs["download_enabled"] is False


def test_configurable_sources_preserve_url_commas_and_bound_navigation(monkeypatch):
    from govassist.ingestion.quality import allowed_source_url, allowed_asset_url
    monkeypatch.setenv("SCRAPE_ALLOWED_HOSTS", "official.example")
    monkeypatch.setenv("SCRAPE_CATEGORY_URLS", '["https://official.example/category/a,b"]')
    assert get_settings().scrape_category_urls == ("https://official.example/category/a,b",)
    assert allowed_source_url("https://official.example/schemes/one")
    assert allowed_asset_url("https://assets.official.example/script.js")
    assert not allowed_source_url("https://official.example.evil.test/schemes/one")
    assert not allowed_asset_url("http://127.0.0.1/private")


@pytest.mark.parametrize(("name", "value"), [
    ("SARVAM_BASE_URL", "https://user:secret@example.com"),
    ("SARVAM_CHAT_ENDPOINT", "https://other.example/steal"),
    ("SARVAM_STT_ENDPOINT", "//other.example/steal"),
    ("SARVAM_TTS_ENDPOINT", "/speech?key=secret"),
    ("BM25_B", "2"), ("LLM_TEMPERATURE", "nan"), ("SCRAPE_MAX_RETRIES", "-1"),
    ("QDRANT_MODE", "unsupported"), ("GRAPH_RECURSION_LIMIT", "1"),
    ("SCRAPE_CATEGORY_URLS", "not-json"),
])
def test_invalid_configuration_fails_with_safe_message(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError) as error:
        get_settings()
    assert "secret" not in str(error.value)


def test_blank_storage_overrides_follow_data_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("OCR_MODEL_DIR", "")
    monkeypatch.setenv("EMBEDDING_CACHE_DIR", "")
    assert get_settings().ocr_model_dir == tmp_path / "models/easyocr"
    assert get_settings().embedding_cache_dir is None


def test_supported_chat_schema_disables_reasoning_without_legacy_options(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-only-placeholder")
    monkeypatch.setenv("SARVAM_CHAT_MODEL", "sarvam-105b")
    monkeypatch.setenv("SARVAM_REASONING_EFFORT", "none")
    post = Mock(return_value=Mock(status_code=200, json=lambda: {"choices": [{"message": {"content": "OK"}}]}))
    monkeypatch.setattr("govassist.integrations.sarvam.requests.post", post)
    SarvamAIClient().chat_completion([{"role": "user", "content": "Test"}])
    payload = post.call_args.kwargs["json"]
    assert payload["model"] == "sarvam-105b"
    assert payload["reasoning_effort"] is None
    assert "wiki_grounding" not in payload
    monkeypatch.setenv("SARVAM_REASONING_EFFORT", "low")
    SarvamAIClient().chat_completion([{"role": "user", "content": "Test"}])
    assert post.call_args.kwargs["json"]["reasoning_effort"] == "low"
