"""Twilio adapter: verified inbound messages and bounded media downloads."""

import logging
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests
from twilio.http.http_client import TwilioHttpClient
from twilio.request_validator import RequestValidator
from twilio.rest import Client
from twilio.twiml.messaging_response import MessagingResponse

from govassist.config import get_settings
from govassist.errors import ServiceError

logger = logging.getLogger(__name__)


class TwilioWhatsAppClient:
    def __init__(self):
        settings = get_settings()
        self.account_sid = settings.twilio_account_sid
        self.auth_token = settings.twilio_auth_token
        self.whatsapp_number = settings.twilio_whatsapp_number
        self.client = Client(self.account_sid, self.auth_token,
            http_client=TwilioHttpClient(timeout=settings.external_timeout_seconds, max_retries=0)
        ) if self.account_sid and self.auth_token else None

    def validate_webhook(self, url: str, form_data: Any, signature: str) -> bool:
        """Validate the externally configured URL; never trust forwarded headers."""
        if not self.auth_token or not signature:
            return False
        public_url = get_settings().twilio_webhook_url or url
        return RequestValidator(self.auth_token).validate(public_url, form_data, signature)

    def parse_incoming_message(self, form_data: dict[str, Any]) -> dict[str, Any]:
        return {"from": form_data.get("From", ""), "body": form_data.get("Body", ""),
                "media_url": form_data.get("MediaUrl0", ""),
                "media_type": form_data.get("MediaContentType0", ""),
                "message_sid": form_data.get("MessageSid", "")}

    def download_media(self, media_url: str, save_path: str) -> str | None:
        if not media_url:
            return None
        if not self.account_sid or not self.auth_token:
            raise ServiceError("whatsapp_unconfigured", "WhatsApp is not configured.", 503)
        try:
            parsed = urlsplit(media_url)
        except ValueError:
            raise ServiceError("invalid_media_url", "WhatsApp media URL is not trusted.", 400) from None
        settings = get_settings()
        try:
            valid_port = parsed.port in {None, 443}
        except ValueError:
            valid_port = False
        if (parsed.scheme != "https" or parsed.hostname not in settings.twilio_media_hosts
                or parsed.username or parsed.password or not valid_port):
            raise ServiceError("invalid_media_url", "WhatsApp media URL is not trusted.", 400)
        target = Path(save_path)
        created = False
        try:
            # Credentials go only to an explicitly trusted HTTPS host; no redirects.
            with requests.get(media_url, auth=(self.account_sid, self.auth_token),
                              timeout=(5, settings.external_timeout_seconds), stream=True,
                              allow_redirects=False) as response:
                if response.status_code != 200:
                    raise ServiceError("whatsapp_media", "WhatsApp media could not be downloaded.")
                declared = int(response.headers.get("Content-Length", "0"))
                if declared > settings.max_upload_bytes:
                    raise ServiceError("upload_too_large", "WhatsApp media exceeds the upload limit.", 413)
                size = 0
                with target.open("xb") as destination:
                    created = True
                    for chunk in response.iter_content(64 * 1024):
                        size += len(chunk)
                        if size > settings.max_upload_bytes:
                            raise ServiceError("upload_too_large", "WhatsApp media exceeds the upload limit.", 413)
                        destination.write(chunk)
                if not size:
                    raise ServiceError("whatsapp_media", "WhatsApp media was empty.")
            return str(target)
        except ServiceError:
            if created:
                target.unlink(missing_ok=True)
            raise
        except (requests.RequestException, OSError, ValueError):
            if created:
                target.unlink(missing_ok=True)
            raise ServiceError("whatsapp_media", "WhatsApp media could not be downloaded.") from None

    def generate_twiml_response(self, text_message: str, media_url: str | None = None) -> str:
        response = MessagingResponse()
        if text_message or media_url:
            message = response.message()
            if text_message:
                message.body(text_message)
            if media_url:
                message.media(media_url)
        return str(response)

    def send_proactive_message(self, to_number: str, message: str, media_url: str | None = None):
        if not self.client:
            raise ServiceError("whatsapp_unconfigured", "WhatsApp delivery is not configured.", 503)
        chunks = [message[index:index + 1550] for index in range(0, len(message), 1550)]
        if not chunks:
            raise ServiceError("whatsapp_delivery", "The WhatsApp response was empty.")
        try:
            for index, chunk in enumerate(chunks):
                kwargs = {"body": chunk, "from_": self.whatsapp_number, "to": to_number}
                if media_url and index == len(chunks) - 1:
                    kwargs["media_url"] = [media_url]
                self.client.messages.create(**kwargs)
            logger.info("whatsapp_delivery", extra={"chunks": len(chunks)})
        except Exception:
            # Sending is non-idempotent: never retry automatically.
            raise ServiceError("whatsapp_delivery", "The WhatsApp response could not be delivered.") from None


twilio_client = TwilioWhatsAppClient()
