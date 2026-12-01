"""Bounded Sarvam requests with explicit, safe failure semantics."""

import base64
import binascii
import io
import logging
import mimetypes
from pathlib import Path
import re
import time
import wave
from typing import Any

import requests

from govassist.config import get_settings
from govassist.errors import ServiceError

logger = logging.getLogger(__name__)
MIME_OVERRIDES = {".m4a": "audio/x-m4a", ".webm": "audio/webm", ".wav": "audio/wav",
                  ".mp3": "audio/mpeg", ".aac": "audio/aac", ".ogg": "audio/ogg", ".flac": "audio/flac"}
SUPPORTED_TTS_LANGUAGE_CODES = {"en-IN", "hi-IN", "bn-IN", "ta-IN", "te-IN", "kn-IN", "ml-IN",
                                "mr-IN", "gu-IN", "pa-IN", "od-IN"}
_LANGUAGE_CODE_ALIASES = dict(zip(
    ["en", "hi", "bn", "ta", "te", "kn", "ml", "mr", "gu", "pa", "od"],
    ["en-IN", "hi-IN", "bn-IN", "ta-IN", "te-IN", "kn-IN", "ml-IN", "mr-IN", "gu-IN", "pa-IN", "od-IN"],
))
_LANGUAGE_CODE_ALIASES.update({"or": "od-IN", "tam": "ta-IN", "tel": "te-IN", "kan": "kn-IN",
                              "mal": "ml-IN", "mar": "mr-IN", "guj": "gu-IN", "pan": "pa-IN",
                              "ori": "od-IN", "hin": "hi-IN", "ben": "bn-IN", "eng": "en-IN"})


class SarvamAIClient:
    def __init__(self):
        settings = get_settings()
        self.api_key = settings.sarvam_api_key
        self.base_url = settings.sarvam_base_url
        self.chat_model = settings.sarvam_chat_model

    def _refresh_api_key(self) -> str:
        settings = get_settings()
        self.api_key = settings.sarvam_api_key
        self.base_url = settings.sarvam_base_url
        self.chat_model = settings.sarvam_chat_model
        if not self.api_key:
            raise ServiceError("service_unconfigured", "Speech, translation or AI generation is not configured.", 503)
        return self.api_key

    def _auth_headers(self, content_type: str = "application/json") -> dict[str, str]:
        return {"api-subscription-key": self.api_key, "Content-Type": content_type}

    def _post_json(self, endpoint: str, payload: dict[str, Any], timeout: int | None = None) -> requests.Response:
        self._refresh_api_key()
        return requests.post(f"{self.base_url}{endpoint}", headers=self._auth_headers(), json=payload,
                             timeout=(5, timeout or get_settings().external_timeout_seconds), allow_redirects=False)

    def _json_request(self, stage: str, endpoint: str, payload: dict, timeout: int | None = None) -> dict:
        start = time.perf_counter()
        try:
            response = self._post_json(endpoint, payload, timeout)
            if response.status_code != 200:
                raise ServiceError(stage, f"The {stage} service could not complete the request.")
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError("Expected JSON object")
            return body
        except ServiceError:
            raise
        except (requests.RequestException, ValueError, TypeError):
            raise ServiceError(stage, f"The {stage} service returned no usable response.") from None
        finally:
            logger.info("provider_stage", extra={"stage": stage, "duration_ms": round((time.perf_counter()-start)*1000, 2)})

    def normalize_language_code(self, language_code: str | None) -> str:
        code = (language_code or "").strip()
        if code in SUPPORTED_TTS_LANGUAGE_CODES:
            return code
        return _LANGUAGE_CODE_ALIASES.get(code.lower(), _LANGUAGE_CODE_ALIASES.get(code.split("-")[0].lower(), "en-IN"))

    def _split_tts_segments(self, text: str, max_chars: int = 500) -> list[str]:
        # Prefer sentence/word boundaries and preserve even long unbroken tokens.
        remaining = re.sub(r"\s+", " ", text or "").strip()
        segments = []
        while len(remaining) > max_chars:
            boundary = remaining.rfind(" ", 0, max_chars + 1)
            if boundary < max_chars // 2:
                boundary = max_chars
            segments.append(remaining[:boundary])
            remaining = remaining[boundary:].lstrip()
        if remaining:
            segments.append(remaining)
        return segments

    def _chunk_batches(self, items: list[str], batch_size: int = 3) -> list[list[str]]:
        return [items[index:index + batch_size] for index in range(0, len(items), batch_size)]

    def _merge_wav_chunks(self, wav_chunks: list[bytes]) -> bytes:
        if not wav_chunks:
            raise ServiceError("tts", "The speech service returned no audio.")
        output_buffer = io.BytesIO()
        try:
            with wave.open(output_buffer, "wb") as output_wave:
                params = None
                for chunk in wav_chunks:
                    with wave.open(io.BytesIO(chunk), "rb") as source:
                        current = source.getparams()
                        # Frame counts differ across segments; format must match.
                        signature = (current.nchannels, current.sampwidth, current.framerate, current.comptype)
                        if params is None:
                            params = signature
                            output_wave.setparams(current)
                        elif params != signature:
                            raise ValueError("Inconsistent audio format")
                        output_wave.writeframes(source.readframes(source.getnframes()))
        except (wave.Error, EOFError, ValueError):
            raise ServiceError("tts", "The speech service returned invalid audio.") from None
        return output_buffer.getvalue()

    def speech_to_text(self, audio_file_path: str, language_code: str = "unknown") -> str:
        return self.speech_to_text_with_metadata(audio_file_path, language_code)["transcript"]

    def chat_completion(self, messages: list[dict[str, str]], model: str | None = None,
                        temperature: float | None = None, max_tokens: int | None = None,
                        reasoning_effort: str | None = None, wiki_grounding: bool = False) -> str:
        normalized = [{"role": (message.get("role") or "user").strip(),
                       "content": (message.get("content") or "").strip()}
                      for message in messages if (message.get("content") or "").strip()]
        if not normalized:
            raise ServiceError("llm", "No question was provided for AI generation.", 400)
        settings = get_settings()
        if wiki_grounding:
            raise ServiceError("llm", "External wiki grounding is unsupported by this evidence-only chat workflow.", 400)
        payload = {"messages": normalized, "model": model or settings.sarvam_chat_model,
                   "temperature": settings.llm_temperature if temperature is None else temperature,
                   "max_tokens": settings.llm_max_tokens if max_tokens is None else max_tokens, "stream": False,
                   "reasoning_effort": reasoning_effort if reasoning_effort is not None else settings.sarvam_reasoning_effort}
        body = self._json_request("llm", settings.sarvam_chat_endpoint, payload, settings.llm_timeout_seconds)
        try:
            content = body["choices"][0]["message"]["content"].strip()
            if not content:
                raise ValueError("Empty content")
            return content
        except (KeyError, IndexError, TypeError, AttributeError, ValueError):
            raise ServiceError("llm", "The AI service returned an empty response.") from None

    def speech_to_text_with_metadata(self, audio_file_path: str, language_code: str = "unknown") -> dict[str, str]:
        api_key = self._refresh_api_key()
        file_path = Path(audio_file_path)
        mime = MIME_OVERRIDES.get(file_path.suffix.lower()) or mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
        start = time.perf_counter()
        try:
            with file_path.open("rb") as source:
                settings = get_settings()
                response = requests.post(f"{self.base_url}{settings.sarvam_stt_endpoint}",
                    headers={"api-subscription-key": api_key},
                    files={"file": (file_path.name, source, mime)},
                    # Keep spoken-language text, then translate once in orchestration.
                    data={"model": settings.sarvam_stt_model, "mode": "transcribe", "language_code": language_code},
                    timeout=(5, settings.external_timeout_seconds), allow_redirects=False)
            if response.status_code != 200:
                raise ServiceError("stt", "Audio transcription failed. Please try text or a shorter recording.")
            body = response.json()
            transcript = (body.get("transcript") or "").strip()
            if not transcript:
                raise ServiceError("stt", "No speech could be transcribed from this recording.")
            detected = body.get("language_code")
            if not detected:
                raise ServiceError("stt", "The transcription service did not identify the spoken language.")
            return {"transcript": transcript, "language_code": self.normalize_language_code(detected)}
        except ServiceError:
            raise
        except (requests.RequestException, OSError, ValueError, TypeError, AttributeError):
            raise ServiceError("stt", "The transcription service could not process this recording.") from None
        finally:
            logger.info("provider_stage", extra={"stage": "stt", "duration_ms": round((time.perf_counter()-start)*1000, 2)})

    def translate_text(self, text: str, target_language_code: str, source_language_code: str = "auto",
                       mode: str | None = None) -> dict[str, str]:
        text = (text or "").strip()
        if not text:
            return {"translated_text": "", "source_language_code": self.normalize_language_code(source_language_code)}
        if source_language_code == target_language_code:
            return {"translated_text": text, "source_language_code": self.normalize_language_code(source_language_code)}
        settings = get_settings()
        pieces = self._split_tts_segments(text, max_chars=1000)
        translated = []
        detected = source_language_code
        for piece in pieces:
            body = self._json_request("translation", settings.sarvam_translation_endpoint, {
                "input": piece, "source_language_code": source_language_code,
                "target_language_code": target_language_code, "mode": mode or settings.sarvam_translation_mode, "model": settings.sarvam_translation_model})
            value = (body.get("translated_text") or "").strip()
            if not value:
                raise ServiceError("translation", "Translation returned no usable text.")
            if source_language_code == "auto":
                language = body.get("source_language_code")
                if not language:
                    raise ServiceError("translation", "Translation did not identify the input language.")
                detected = language
            translated.append(value)
        return {"translated_text": " ".join(translated), "source_language_code": self.normalize_language_code(detected)}

    def text_to_speech_bytes(self, text: str, language_code: str = "en-IN", speaker: str | None = None) -> bytes:
        self._refresh_api_key()
        settings = get_settings()
        language_code = self.normalize_language_code(language_code)
        if len(text) > settings.max_tts_chars:
            raise ServiceError("tts", "Text is too long for audio playback.", 413)
        segments = self._split_tts_segments(text)
        if not segments:
            raise ServiceError("tts", "Text is required for speech generation.", 400)
        audio = []
        for batch in self._chunk_batches(segments):
            body = self._json_request("tts", settings.sarvam_tts_endpoint, {
                "inputs": batch, "target_language_code": language_code, "speaker": speaker or settings.sarvam_tts_speaker,
                "pace": settings.sarvam_tts_pace, "speech_sample_rate": settings.sarvam_tts_sample_rate,
                "enable_preprocessing": True, "model": settings.sarvam_tts_model})
            chunks = body.get("audios")
            if not isinstance(chunks, list) or len(chunks) != len(batch):
                raise ServiceError("tts", "The speech service returned incomplete audio.")
            try:
                audio.extend(base64.b64decode(chunk, validate=True) for chunk in chunks)
            except (binascii.Error, TypeError, ValueError):
                raise ServiceError("tts", "The speech service returned invalid audio.") from None
        return self._merge_wav_chunks(audio)

    def text_to_speech(self, text: str, output_file_path: str, language_code: str = "en-IN", speaker: str | None = None):
        audio = self.text_to_speech_bytes(text, language_code, speaker)
        Path(output_file_path).write_bytes(audio)
        return output_file_path


sarvam_client = SarvamAIClient()
