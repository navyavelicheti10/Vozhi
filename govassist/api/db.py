"""SQLite chat persistence with atomic turns and explicit session ownership."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sqlite3
from threading import RLock
import time
from uuid import uuid4

from govassist.config import get_settings
from govassist.errors import ServiceError

DB_PATH = get_settings().chat_db_path
_LOCKS = [RLock() for _ in range(128)]


@contextmanager
def session_lock(session_id: str):
    """Bounded process-local serialization; deployment uses one API worker."""
    digest = hashlib.sha256(session_id.encode()).digest()
    with _LOCKS[int.from_bytes(digest[:2], "big") % len(_LOCKS)]:
        yield


@contextmanager
def _connect():
    path = Path(DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=10000")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db():
    with _connect() as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("""CREATE TABLE IF NOT EXISTS chat_sessions (
            id TEXT PRIMARY KEY, title TEXT, messages TEXT, updated_at REAL
        )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS chat_session_owners (
            session_id TEXT PRIMARY KEY REFERENCES chat_sessions(id) ON DELETE CASCADE,
            owner_id TEXT NOT NULL
        )""")
        connection.execute("CREATE INDEX IF NOT EXISTS idx_chat_owner ON chat_session_owners(owner_id)")
        connection.execute("""CREATE TABLE IF NOT EXISTS beneficiary_profiles (
            session_id TEXT PRIMARY KEY REFERENCES chat_sessions(id) ON DELETE CASCADE,
            profile TEXT NOT NULL, updated_at REAL NOT NULL
        )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS webhook_receipts (
            event_id TEXT PRIMARY KEY, received_at REAL NOT NULL
        )""")


def _validate_id(value: str):
    if not isinstance(value, str) or not value.strip() or len(value) > 200:
        raise ServiceError("invalid_session", "Session identifier is invalid.", 422)


def claim_session(session_id: str, owner_id: str) -> bool:
    """Claim a newly created id, or verify an existing owner.

    Legacy unowned rows are deliberately inaccessible through this operation;
    an administrator must explicitly migrate their ownership offline.
    """
    _validate_id(session_id)
    _validate_id(owner_id)
    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        owner = connection.execute("SELECT owner_id FROM chat_session_owners WHERE session_id=?", (session_id,)).fetchone()
        if owner:
            return owner[0] == owner_id
        if connection.execute("SELECT 1 FROM chat_sessions WHERE id=?", (session_id,)).fetchone():
            return False
        connection.execute("INSERT INTO chat_sessions VALUES (?, ?, ?, ?)", (session_id, "New Chat", "[]", time.time()*1000))
        connection.execute("INSERT INTO chat_session_owners VALUES (?, ?)", (session_id, owner_id))
        return True


def owns_session(session_id: str, owner_id: str) -> bool:
    with _connect() as connection:
        row = connection.execute("SELECT 1 FROM chat_session_owners WHERE session_id=? AND owner_id=?", (session_id, owner_id)).fetchone()
    return row is not None


def _session_rows(connection, owner_id=None):
    if owner_id is None:
        return connection.execute("SELECT id, title, updated_at FROM chat_sessions ORDER BY updated_at DESC").fetchall()
    return connection.execute("""SELECT s.id, s.title, s.updated_at FROM chat_sessions s
        JOIN chat_session_owners o ON o.session_id=s.id WHERE o.owner_id=? ORDER BY s.updated_at DESC""", (owner_id,)).fetchall()


def get_all_sessions():
    """Internal administrative accessor; public APIs must use get_owned_sessions."""
    with _connect() as connection:
        rows = _session_rows(connection)
    return [{"id": row[0], "title": row[1], "updatedAt": row[2]} for row in rows]


def get_owned_sessions(owner_id: str):
    with _connect() as connection:
        rows = _session_rows(connection, owner_id)
    return [{"id": row[0], "title": row[1], "updatedAt": row[2]} for row in rows]


def get_session(session_id: str):
    with _connect() as connection:
        row = connection.execute("SELECT messages FROM chat_sessions WHERE id=?", (session_id,)).fetchone()
    return json.loads(row[0]) if row else None


def _encode_messages(messages: list) -> str:
    settings = get_settings()
    if not isinstance(messages, list) or len(messages) > settings.session_max_messages:
        raise ServiceError("session_limit", "This conversation is full. Please start a new chat.", 413)
    for message in messages:
        if (not isinstance(message, dict) or message.get("role") not in {"user", "assistant"}
                or not isinstance(message.get("content"), str)):
            raise ServiceError("invalid_message", "Conversation messages must have a role and text content.", 422)
    encoded = json.dumps(messages, ensure_ascii=False, allow_nan=False)
    if len(encoded.encode("utf-8")) > settings.session_max_bytes:
        raise ServiceError("session_limit", "This conversation exceeds the storage limit. Please start a new chat.", 413)
    return encoded


def _keys(messages):
    return [(message.get("role"), message.get("content")) for message in messages]


def save_session(session_id: str, title: str, messages: list):
    """Save an extending UI snapshot; stale snapshots cannot delete server turns."""
    _validate_id(session_id)
    encoded = _encode_messages(messages)
    with session_lock(session_id), _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT messages FROM chat_sessions WHERE id=?", (session_id,)).fetchone()
        if row:
            existing = json.loads(row[0])
            old, new = _keys(existing), _keys(messages)
            if old and new[:len(old)] != old:
                if old[:len(new)] == new:
                    # A delayed browser save must not remove newer server turns.
                    return
                # Initial UI welcome messages may precede server-persisted turns.
                if not any(new[offset:offset+len(old)] == old for offset in range(len(new)-len(old)+1)):
                    raise ServiceError("session_conflict", "Conversation changed. Reload this session before saving.", 409)
        connection.execute("""INSERT INTO chat_sessions VALUES (?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET title=excluded.title, messages=excluded.messages,
            updated_at=excluded.updated_at""", (session_id, str(title)[:200], encoded, time.time()*1000))


def append_turn(session_id: str, user_query: str, assistant_answer: str, metadata: dict | None = None) -> list:
    """Atomically append a completed turn; does not persist document contents."""
    _validate_id(session_id)
    with session_lock(session_id), _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT title, messages FROM chat_sessions WHERE id=?", (session_id,)).fetchone()
        messages = json.loads(row[1]) if row else []
        user_message = {"id": str(uuid4()), "role": "user", "content": user_query}
        assistant_message = {"id": str(uuid4()), "role": "assistant", "content": assistant_answer}
        metadata = metadata or {}
        for source, target in (("matches", "matches"), ("citations", "citations"), ("sources", "sources"),
                               ("confidence", "confidence"), ("response_language_code", "responseLanguageCode")):
            if source in metadata:
                assistant_message[target] = metadata[source]
        messages.extend([user_message, assistant_message])
        encoded = _encode_messages(messages)
        title = row[0] if row and row[0] not in {"", "New Chat"} else user_query[:100] or "Document question"
        connection.execute("""INSERT INTO chat_sessions VALUES (?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET title=excluded.title, messages=excluded.messages,
            updated_at=excluded.updated_at""", (session_id, title, encoded, time.time()*1000))
    return messages


def delete_session(session_id: str) -> bool:
    with session_lock(session_id), _connect() as connection:
        return connection.execute("DELETE FROM chat_sessions WHERE id=?", (session_id,)).rowcount > 0


def get_profile(session_id: str) -> dict:
    with _connect() as connection:
        row = connection.execute("SELECT profile FROM beneficiary_profiles WHERE session_id=?", (session_id,)).fetchone()
    return json.loads(row[0]) if row else {}


def profile_enabled(session_id: str) -> bool:
    """An explicitly saved empty profile still records opt-in."""
    with _connect() as connection:
        row = connection.execute("SELECT 1 FROM beneficiary_profiles WHERE session_id=?", (session_id,)).fetchone()
    return row is not None


def save_profile(session_id: str, profile: dict):
    """Persist only after explicit opt-in at the API boundary."""
    from govassist.beneficiary import BeneficiaryProfile
    validated = BeneficiaryProfile.model_validate(profile).model_dump(exclude_none=True)
    encoded = json.dumps(validated, ensure_ascii=False)
    with _connect() as connection:
        connection.execute("""INSERT INTO beneficiary_profiles VALUES (?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET profile=excluded.profile, updated_at=excluded.updated_at""",
            (session_id, encoded, time.time()*1000))


def clear_profile(session_id: str):
    with _connect() as connection:
        connection.execute("DELETE FROM beneficiary_profiles WHERE session_id=?", (session_id,))


def register_webhook_event(event_id: str) -> bool:
    """Deduplicate provider retries; retain receipt IDs for seven days."""
    if not event_id or len(event_id) > 100:
        return False
    with _connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("DELETE FROM webhook_receipts WHERE received_at < ?", (time.time()-7*86400,))
        inserted = connection.execute("INSERT OR IGNORE INTO webhook_receipts VALUES (?, ?)", (event_id, time.time()))
        return inserted.rowcount > 0
