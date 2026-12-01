"""SQLite integration tests with temporary databases and real transactions."""
from concurrent.futures import ThreadPoolExecutor
import pytest

from govassist.api import db
from govassist.errors import ServiceError


@pytest.fixture
def storage(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "chat.db")
    db.init_db()
    return db


def test_owner_claim_is_atomic_and_legacy_sessions_are_private(storage):
    assert storage.claim_session("new", "owner1")
    assert storage.claim_session("new", "owner1")
    assert not storage.claim_session("new", "owner2")
    storage.save_session("legacy", "Old chat", [])
    assert not storage.claim_session("legacy", "owner1")
    assert [row["id"] for row in storage.get_owned_sessions("owner1")] == ["new"]
    assert storage.get_owned_sessions("owner2") == []


def test_concurrent_owner_claim_has_single_winner(storage):
    with ThreadPoolExecutor(max_workers=8) as executor:
        owners = list(executor.map(lambda i: storage.claim_session("shared", f"owner{i}"), range(8)))
    assert sum(owners) == 1


def test_append_turns_are_atomic_and_survive_reinitialization(storage):
    storage.claim_session("chat", "owner")
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(lambda i: storage.append_turn("chat", f"q{i}", f"a{i}"), range(12)))
    storage.init_db()
    messages = storage.get_session("chat")
    assert len(messages) == 24
    assert len({message["id"] for message in messages}) == 24
    for i in range(0, 24, 2):
        assert messages[i]["role"] == "user"
        assert messages[i+1]["content"] == messages[i]["content"].replace("q", "a")


def test_stale_ui_save_cannot_drop_completed_turn(storage):
    storage.append_turn("chat", "first", "answer")
    old = storage.get_session("chat")
    storage.append_turn("chat", "second", "another answer")
    storage.save_session("chat", "First", old)
    assert len(storage.get_session("chat")) == 4
    with pytest.raises(ServiceError) as caught:
        storage.save_session("chat", "Conflict", [{"role": "user", "content": "divergent history"}])
    assert caught.value.status_code == 409


def test_initial_welcome_can_precede_server_turn(storage):
    storage.append_turn("chat", "first", "answer")
    messages = [{"id": "welcome", "role": "assistant", "content": "Welcome"}] + storage.get_session("chat")
    storage.save_session("chat", "First", messages)
    assert storage.get_session("chat") == messages


def test_session_limit_rolls_back_instead_of_losing_data(storage, monkeypatch):
    monkeypatch.setenv("SESSION_MAX_MESSAGES", "2")
    storage.append_turn("chat", "first", "answer")
    with pytest.raises(ServiceError):
        storage.append_turn("chat", "second", "answer")
    assert len(storage.get_session("chat")) == 2


def test_delete_cascades_owner_and_profile(storage):
    storage.claim_session("chat", "owner")
    assert storage.delete_session("chat")
    assert not storage.owns_session("chat", "owner")
    assert storage.get_session("chat") is None
    assert storage.get_profile("chat") == {}


def test_webhook_receipts_deduplicate_retries(storage):
    assert storage.register_webhook_event("SMtest")
    assert not storage.register_webhook_event("SMtest")
    assert not storage.register_webhook_event("")
