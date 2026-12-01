"""SQLite scheme persistence and repeatable vector indexing; source records are never deleted."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from typing import Any, Iterable

from govassist.rag.corpus import PROJECT_ROOT, load_corpus, normalize_record, restore_record, section_chunks
from govassist.config import get_settings

logger = logging.getLogger(__name__)
DB_PATH = get_settings().schemes_db_path
_init_lock = threading.RLock()
_initialized_path = None


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout=15000")
    return connection


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "\n".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()


def _write_record(connection: sqlite3.Connection, scheme: dict) -> None:
    incoming = restore_record(scheme)
    columns = (
        "scheme_name",
        "category",
        "description",
        "eligibility",
        "benefits",
        "documents_required",
        "application_process",
        "official_link",
    )
    # Official URL is the primary identity; names can legitimately repeat across states.
    source_url = _stringify(incoming.get("official_link") or incoming.get("source"))
    row = connection.execute(
        "SELECT * FROM schemes WHERE official_link=? ORDER BY id LIMIT 1", (source_url,)
    ).fetchone()
    previous = restore_record(dict(row)) if row else {}
    merged = {**previous, **incoming}
    if row:
        # An absent/empty scrape section is unknown, not evidence that a policy field vanished.
        for key in columns:
            if not _stringify(incoming.get(key)):
                merged[key] = previous.get(key)
    record = normalize_record(merged)
    if "eligibility_rules" in incoming and "eligibility_rules_reviewed" not in incoming:
        record["eligibility_rules_reviewed"] = False
    elif previous.get("eligibility_rules") and "eligibility_rules" not in incoming:
        try:
            old_normalized = normalize_record(previous)
            policy_changed = any(record.get(key) != old_normalized.get(key) for key in (*columns, "state"))
        except ValueError:
            policy_changed = True
        # Preserve rule evidence, but a changed policy requires a fresh independent review.
        record["eligibility_rules_reviewed"] = (
            False
            if policy_changed
            else incoming.get("eligibility_rules_reviewed", previous.get("eligibility_rules_reviewed", False))
        )
    if "eligibility_rules" in record and not record["eligibility_rules"]:
        record["eligibility_rules_reviewed"] = False
    record = normalize_record(record)
    values = [_stringify(record.get(key)) for key in columns]
    values.append(json.dumps(record, ensure_ascii=False))
    if row:
        assignments = ", ".join(f"{key}=?" for key in (*columns, "raw_json"))
        connection.execute(f"UPDATE schemes SET {assignments} WHERE id=?", (*values, row["id"]))
    else:
        connection.execute(
            "INSERT INTO schemes (scheme_name, category, description, eligibility, benefits, documents_required, application_process, official_link, raw_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            values,
        )


def init_db() -> None:
    global _initialized_path
    resolved = Path(DB_PATH).resolve()
    if _initialized_path == resolved and resolved.exists():
        return
    with _init_lock:
        Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
        with closing(_connect()) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS schemes (id INTEGER PRIMARY KEY, scheme_name TEXT, category TEXT, description TEXT, eligibility TEXT, benefits TEXT, documents_required TEXT, application_process TEXT, official_link TEXT, raw_json TEXT)"
            )
            # Previous versions created a unique name index; remove only that constraint,
            # preserving all records and numeric primary keys.
            connection.execute("DROP INDEX IF EXISTS idx_schemes_scheme_name")
            connection.execute("CREATE INDEX IF NOT EXISTS idx_schemes_source ON schemes (official_link)")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS vector_manifest (index_key TEXT NOT NULL, scheme_id TEXT NOT NULL, content_hash TEXT NOT NULL, point_ids TEXT NOT NULL, PRIMARY KEY (index_key, scheme_id))"
            )
            if (
                not connection.execute("SELECT 1 FROM schemes LIMIT 1").fetchone()
                and get_settings().seed_schemes
            ):
                corpus_path = get_settings().schemes_file
                if not corpus_path.is_absolute():
                    corpus_path = PROJECT_ROOT / corpus_path
                records, findings = load_corpus(corpus_path)
                for record in records:
                    _write_record(connection, record)
                logger.info("Seeded schemes: valid=%d findings=%d", len(records), len(findings))
            connection.commit()
        _initialized_path = resolved


def upsert_scheme(scheme: dict) -> None:
    init_db()
    with closing(_connect()) as connection:
        _write_record(connection, scheme)
        connection.commit()


def insert_scheme(scheme: dict) -> None:
    upsert_scheme(scheme)


def insert_schemes(schemes: Iterable[dict]) -> int:
    init_db()
    count = 0
    with closing(_connect()) as connection:
        for scheme in schemes:
            _write_record(connection, scheme)
            count += 1
        connection.commit()
    return count


def fetch_schemes_from_db() -> list[dict]:
    init_db()
    with closing(_connect()) as connection:
        rows = connection.execute("SELECT * FROM schemes ORDER BY id ASC").fetchall()
    return [dict(row) for row in rows]


def search_schemes_in_db(query: str, top_k: int = 5) -> list[dict]:
    from govassist.rag.retrieval import get_retriever

    return get_retriever().keyword.search(query, top_k)


def ingest_schemes_to_qdrant(force_recreate: bool | None = None) -> int:
    """Re-embed changed schemes only. Legacy whole-record index stays a separate baseline."""
    from govassist.rag.embeddings import EmbeddingService
    from govassist.rag.vector_store import QdrantManager

    schemes = [normalize_record(record) for record in fetch_schemes_from_db()]
    if not schemes:
        return 0
    settings = get_settings()
    model = settings.embedding_model
    chunk_size = settings.chunk_max_chars
    qdrant = QdrantManager(collection_name=settings.qdrant_collection)
    embedding_service = EmbeddingService(model_name=model)
    if force_recreate is None:
        force_recreate = settings.force_recreate_collection
    if force_recreate:
        qdrant.recreate_collection(embedding_service.vector_size)
    else:
        qdrant.ensure_collection(embedding_service.vector_size)
    index_key = json.dumps(
        [
            settings.qdrant_mode,
            settings.qdrant_url if settings.qdrant_mode != "local" else str(settings.qdrant_local_path),
            qdrant.collection_name,
            model,
            chunk_size,
            "section-v1",
        ],
        separators=(",", ":"),
    )
    total = 0
    collection_empty = qdrant.count() == 0
    with closing(_connect()) as connection:
        changed = []
        for scheme in schemes:
            previous = connection.execute(
                "SELECT content_hash, point_ids FROM vector_manifest WHERE index_key=? AND scheme_id=?",
                (index_key, scheme["scheme_id"]),
            ).fetchone()
            if (
                previous
                and previous["content_hash"] == scheme["content_hash"]
                and not force_recreate
                and not collection_empty
            ):
                continue
            changed.append((scheme, previous, section_chunks(scheme, max_chars=chunk_size)))
        # Pool text across schemes so the model can fill its own embedding batches.
        # Bound each pool to avoid materializing embeddings for a whole large corpus.
        for start in range(0, len(changed), 16):
            batch = changed[start : start + 16]
            texts = [chunk["chunk_text"] for _, _, chunks in batch for chunk in chunks]
            vectors = embedding_service.embed_texts(texts)
            offset = 0
            for scheme, previous, chunks in batch:
                qdrant.upsert_schemes(chunks, vectors[offset : offset + len(chunks)])
                offset += len(chunks)
                new_ids = [chunk["id"] for chunk in chunks]
                if previous:
                    stale = set(json.loads(previous["point_ids"])) - set(new_ids)
                    if stale:
                        qdrant.delete_points(sorted(stale))
                connection.execute(
                    "INSERT INTO vector_manifest (index_key, scheme_id, content_hash, point_ids) VALUES (?, ?, ?, ?) ON CONFLICT(index_key, scheme_id) DO UPDATE SET content_hash=excluded.content_hash, point_ids=excluded.point_ids",
                    (index_key, scheme["scheme_id"], scheme["content_hash"], json.dumps(new_ids)),
                )
                connection.commit()
                total += 1
    logger.info("Indexed changed schemes=%d total_schemes=%d", total, len(schemes))
    return len(schemes)


def rebuild_graph_store_from_db(force_rebuild: bool = True) -> int:
    """Compatibility function: the property graph was decommissioned before this upgrade."""
    return 0


def refresh_indexes_from_db(
    force_recreate_collection: bool | None = None, force_rebuild_graph: bool = True
) -> dict[str, int]:
    return {"qdrant_count": ingest_schemes_to_qdrant(force_recreate_collection), "graph_count": 0}
