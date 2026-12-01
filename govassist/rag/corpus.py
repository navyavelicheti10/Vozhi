"""Lossless scheme normalization and deterministic section documents (no ML imports)."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

TEXT_FIELDS = ("description", "eligibility", "benefits", "documents_required", "application_process")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "\n".join(text(item) for item in value if item)
    return re.sub(r"[ \t]+", " ", unicodedata.normalize("NFKC", str(value))).strip()


def stable_scheme_id(record: dict) -> str:
    existing = record.get("scheme_id")
    if existing:
        return str(existing)
    url = str(record.get("official_link") or record.get("source") or "").strip().rstrip("/")
    if url:
        parsed = urlsplit(url)
        if parsed.hostname in {"www.myscheme.gov.in", "myscheme.gov.in"} and parsed.path.startswith("/schemes/"):
            return parsed.path.rsplit("/", 1)[-1]
        return "url-" + hashlib.sha256(url.encode()).hexdigest()[:20]
    identity = text(record.get("scheme_name")).casefold() + "|" + text(record.get("state")).casefold()
    return "name-" + hashlib.sha256(identity.encode()).hexdigest()[:20]


def restore_record(raw: dict) -> dict:
    """Restore serialized metadata once, with database columns taking precedence."""
    if not isinstance(raw, dict):
        raise ValueError("Scheme record must be an object")
    record = dict(raw)
    serialized = record.pop("raw_json", None)
    if serialized:
        try:
            original = json.loads(serialized)
            if isinstance(original, dict):
                record = {**original, **record}
        except (ValueError, TypeError):
            pass
    record.pop("raw_json", None)
    return record


def normalize_record(raw: dict) -> dict:
    record = restore_record(raw)
    record["scheme_id"] = stable_scheme_id(record)
    record["scheme_name"] = text(record.get("scheme_name"))
    record["category"] = unquote(text(record.get("category")))
    for field in TEXT_FIELDS:
        record[field] = text(record.get(field))
    record["official_link"] = text(record.get("official_link") or record.get("source"))
    parsed = urlsplit(record["official_link"])
    if not record["scheme_name"]:
        raise ValueError("Scheme name is required")
    if not record["description"]:
        raise ValueError("Scheme description is required")
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Scheme source must be an HTTPS URL without credentials")
    record["source"] = record["official_link"]
    record["provenance"] = {
        "source_url": record["official_link"],
        "last_verified": record.get("last_verified") or record.get("last_verified_date"),
        "source_kind": "scraped_snapshot",
        "scraped_at": record.get("scraped_at"),
    }
    record["search_text"] = "\n".join([record["scheme_name"], record["category"]] + [record[f] for f in TEXT_FIELDS])
    canonical = {key: record.get(key) for key in ("scheme_name", "category", *TEXT_FIELDS, "official_link", "state")}
    # Eligibility review/filter metadata must invalidate caches even when prose is unchanged.
    for key in ("eligibility_rules", "eligibility_rules_reviewed", "tags", "occupation", "education"):
        if record.get(key) not in (None, [], {}):
            canonical[key] = record[key]
    record["content_hash"] = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    return record


def load_corpus(path: str | Path | None = None) -> tuple[list[dict], list[dict]]:
    """Return valid deduplicated records and explicit validation findings; never modify source."""
    path = Path(path) if path else PROJECT_ROOT / "data/raw/scheme.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Scheme corpus must contain a JSON array")
    records: dict[str, dict] = {}
    findings = []
    for index, item in enumerate(raw):
        try:
            record = normalize_record(item)
        except ValueError as exc:
            findings.append({"index": index, "type": "invalid", "reason": str(exc)})
            continue
        key = record["scheme_id"]
        if key in records:
            findings.append({"index": index, "scheme_id": key, "type": "duplicate"})
            # Keep the most complete representation, preserving original raw file.
            if len(record["search_text"]) <= len(records[key]["search_text"]):
                continue
        records[key] = record
    return list(records.values()), findings


def section_chunks(record: dict, max_chars: int = 1600) -> list[dict]:
    """Keep sections intact; split oversized sections at sentences/clauses with identity and provenance."""
    if max_chars < 200:
        raise ValueError("max_chars must be at least 200")
    chunks = []
    for field in TEXT_FIELDS:
        value = text(record.get(field))
        if not value:
            continue
        units = re.split(r"(?<=[.!?;])\s+|\n+", value)
        blocks, current = [], ""
        for unit in units:
            if current and len(current) + len(unit) + 1 > max_chars:
                blocks.append(current)
                current = ""
            # Preserve indivisible conditions even if they exceed target size.
            current = f"{current} {unit}".strip()
        if current:
            blocks.append(current)
        for ordinal, block in enumerate(blocks):
            identity = f"{record['scheme_id']}:{field}:{ordinal}"
            chunks.append(
                {
                    **{
                        k: record[k]
                        for k in ("scheme_id", "scheme_name", "official_link", "source", "content_hash", "provenance")
                    },
                    "id": str(uuid.uuid5(uuid.NAMESPACE_URL, identity)),
                    "section": field,
                    "chunk_index": ordinal,
                    "chunk_text": f"Scheme: {record['scheme_name']}\nSection: {field}\n{block}",
                    "state": record.get("state"),
                    "category": record.get("category"),
                }
            )
    return chunks
