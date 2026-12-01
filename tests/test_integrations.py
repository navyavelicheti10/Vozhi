"""Provider adapters: mocked transports, no credentials or live service calls."""
import io
from unittest.mock import Mock, patch
import wave

import pytest
import requests

from govassist.config import get_settings, load_env_file
from govassist.errors import ServiceError
from govassist.integrations.sarvam import SarvamAIClient
from govassist.integrations.twilio import TwilioWhatsAppClient


@pytest.fixture(autouse=True)
def no_credentials(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "")
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "")


def test_dotenv_preserves_environment_and_quotes(tmp_path, monkeypatch):
    monkeypatch.setenv("VOZHI_TEST_EXISTING", "process")
    path = tmp_path / "config.env"
    path.write_text('export VOZHI_TEST_QUOTED="hello # world"\nVOZHI_TEST_COMMENT=plain # comment\nVOZHI_TEST_EXISTING=file\n')
    monkeypatch.delenv("VOZHI_TEST_QUOTED", raising=False)
    monkeypatch.delenv("VOZHI_TEST_COMMENT", raising=False)
    load_env_file(path)
    import os
    assert os.environ["VOZHI_TEST_QUOTED"] == "hello # world"
    assert os.environ["VOZHI_TEST_COMMENT"] == "plain"
    assert os.environ["VOZHI_TEST_EXISTING"] == "process"


def test_config_validation_and_secret_repr(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-secret-value")
    assert "test-secret-value" not in repr(get_settings())
    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "*")
    with pytest.raises(ValueError):
        get_settings()


@pytest.mark.parametrize("call", [
    lambda c: c.chat_completion([{"role": "user", "content": "secret query"}]),
    lambda c: c.speech_to_text_with_metadata("absent.wav"),
    lambda c: c.translate_text("வணக்கம்", "en-IN"),
    lambda c: c.text_to_speech_bytes("Hello"),
])
def test_missing_sarvam_key_never_fabricates_success(call):
    with patch("govassist.integrations.sarvam.requests.post") as post:
        with pytest.raises(ServiceError) as caught:
            call(SarvamAIClient())
        assert caught.value.status_code == 503
        post.assert_not_called()


def test_provider_failures_are_safe(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    response = Mock(status_code=401, text="secret-provider-payload")
    with patch("govassist.integrations.sarvam.requests.post", return_value=response):
        with pytest.raises(ServiceError) as caught:
            SarvamAIClient().chat_completion([{"role": "user", "content": "hi"}])
    assert "secret" not in str(caught.value)


def test_translation_preserves_all_text_and_documented_limit(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    captured = []
    def post(*args, **kwargs):
        captured.append(kwargs["json"])
        return Mock(status_code=200, json=lambda: {"translated_text": kwargs["json"]["input"], "source_language_code": "ta-IN"})
    text = "தமிழ் " * 650
    with patch("govassist.integrations.sarvam.requests.post", side_effect=post):
        translated = SarvamAIClient().translate_text(text, "en-IN")
    assert len(captured) > 1
    assert all(len(payload["input"]) <= 1000 for payload in captured)
    assert translated["translated_text"] == text.strip()
    assert translated["source_language_code"] == "ta-IN"


def test_translation_failure_is_not_original_text(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    with patch("govassist.integrations.sarvam.requests.post", side_effect=requests.Timeout("secret")):
        with pytest.raises(ServiceError) as caught:
            SarvamAIClient().translate_text("வணக்கம்", "en-IN")
    assert caught.value.category == "translation"
    assert "secret" not in str(caught.value)


def test_stt_transcribes_before_translation(monkeypatch, tmp_path):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    path = tmp_path / "recording.webm"
    path.write_bytes(b"fake audio fixture")
    response = Mock(status_code=200, json=lambda: {"transcript": "வணக்கம்", "language_code": "ta"})
    with patch("govassist.integrations.sarvam.requests.post", return_value=response) as post:
        result = SarvamAIClient().speech_to_text_with_metadata(str(path))
    assert result == {"transcript": "வணக்கம்", "language_code": "ta-IN"}
    assert post.call_args.kwargs["data"]["mode"] == "transcribe"
    assert post.call_args.kwargs["files"]["file"][2] == "audio/webm"


def _wav(rate=24000, frames=20):
    data = io.BytesIO()
    with wave.open(data, "wb") as source:
        source.setnchannels(1)
        source.setsampwidth(2)
        source.setframerate(rate)
        source.writeframes(b"\x00\x00" * frames)
    return data.getvalue()


def test_tts_merge_accepts_different_lengths_and_rejects_formats():
    client = SarvamAIClient()
    with wave.open(io.BytesIO(client._merge_wav_chunks([_wav(frames=20), _wav(frames=30)])), "rb") as output:
        assert output.getnframes() == 50
    with pytest.raises(ServiceError):
        client._merge_wav_chunks([_wav(24000), _wav(16000)])
    with pytest.raises(ServiceError):
        client._merge_wav_chunks([b"invalid"])


def test_tts_never_truncates_long_words():
    text = "x" * 1600
    chunks = SarvamAIClient()._split_tts_segments(text)
    assert "".join(chunks) == text
    assert max(map(len, chunks)) <= 500


def _configured_twilio(monkeypatch):
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "ACtest")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "test-token")
    return TwilioWhatsAppClient()


def test_twilio_signature_verifies_full_public_url(monkeypatch):
    from twilio.request_validator import RequestValidator
    client = _configured_twilio(monkeypatch)
    monkeypatch.setenv("TWILIO_WEBHOOK_URL", "https://public.example/webhook/twilio")
    form = {"From": "whatsapp:+10000000000", "Body": "hello"}
    signature = RequestValidator("test-token").compute_signature("https://public.example/webhook/twilio", form)
    assert client.validate_webhook("http://internal/webhook/twilio", form, signature)
    assert not client.validate_webhook("http://internal/webhook/twilio", {**form, "Body": "forged"}, signature)
    assert not client.validate_webhook("http://internal/webhook/twilio", form, "")


@pytest.mark.parametrize("url", ["http://api.twilio.com/Media", "https://127.0.0.1/", "https://api.twilio.com.evil.test/",
                                 "https://user@api.twilio.com/Media", "https://api.twilio.com:8443/Media", "https://[invalid"])
def test_twilio_rejects_ssrf_without_network(monkeypatch, tmp_path, url):
    client = _configured_twilio(monkeypatch)
    with patch("govassist.integrations.twilio.requests.get") as get:
        with pytest.raises(ServiceError):
            client.download_media(url, str(tmp_path / "file"))
        get.assert_not_called()


def test_twilio_download_is_bounded_and_removes_partial(monkeypatch, tmp_path):
    client = _configured_twilio(monkeypatch)
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "4")
    response = Mock(status_code=200, headers={}, iter_content=lambda size: iter([b"123", b"456"]))
    response.__enter__ = Mock(return_value=response)
    response.__exit__ = Mock(return_value=False)
    target = tmp_path / "file"
    with patch("govassist.integrations.twilio.requests.get", return_value=response) as get:
        with pytest.raises(ServiceError) as caught:
            client.download_media("https://api.twilio.com/Media", str(target))
    assert caught.value.status_code == 413
    assert not target.exists()
    assert get.call_args.kwargs["allow_redirects"] is False
    assert get.call_args.kwargs["timeout"]


def test_twilio_missing_credentials_does_not_fake_delivery():
    with pytest.raises(ServiceError):
        TwilioWhatsAppClient().send_proactive_message("whatsapp:+10000000000", "hello")
