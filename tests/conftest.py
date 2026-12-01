"""Offline tests use temporary SQLite stores; no credentials or production data."""
import pytest


@pytest.fixture(autouse=True)
def isolate_real_credentials(monkeypatch):
    """A developer's local .env must never turn offline tests into provider calls."""
    for name in ("SARVAM_API_KEY", "TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "API_TOKEN"):
        monkeypatch.setenv(name, "")


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from govassist.api import api, db, db_utils
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TEMP_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("SCHEMES_DB_PATH", str(tmp_path / "schemes.db"))
    monkeypatch.setenv("CHAT_DB_PATH", str(tmp_path / "chat.db"))
    monkeypatch.setenv("SCHEMES_FILE", str(api.get_settings().project_root / "data/raw/scheme.json"))
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1000")
    monkeypatch.setenv("API_TOKEN", "")
    monkeypatch.setenv("SARVAM_API_KEY", "")
    monkeypatch.setenv("RETRIEVER_TYPE", "keyword")
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "chat.db")
    monkeypatch.setattr(db_utils, "DB_PATH", tmp_path / "schemes.db")
    monkeypatch.setattr(api, "_signing_key", None)
    api._rate_buckets.clear()
    with TestClient(api.app) as test_client:
        yield test_client
