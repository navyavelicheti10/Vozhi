"""Ingestion validation and atomic, non-destructive snapshot updates."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from govassist.rag.corpus import normalize_record
from govassist.config import get_settings


def allowed_source_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and parsed.hostname in get_settings().scrape_allowed_hosts
        and not parsed.username
        and not parsed.password
        and port in (None, 443)
    )


def allowed_asset_url(url: str) -> bool:
    """Allow official same-site scripts/API assets, excluding local/internal/external targets."""
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        return False
    host = parsed.hostname or ""
    return (
        parsed.scheme == "https"
        and any(host == allowed or host.endswith("." + allowed) for allowed in get_settings().scrape_allowed_hosts)
        and not parsed.username
        and not parsed.password
        and port in (None, 443)
    )


def validate_scraped_record(record: dict) -> dict:
    if not allowed_source_url(str(record.get("official_link", ""))):
        raise ValueError("Scheme URL must belong to the allowed official source")
    return normalize_record(record)


def merge_snapshot(existing: list[dict], incoming: list[dict]) -> list[dict]:
    """Update known URLs in place; preserve records absent from this scrape and useful old fields."""
    merged = [dict(record) for record in existing]
    positions = {record.get("official_link"): index for index, record in enumerate(merged)}
    for raw in incoming:
        record = validate_scraped_record(raw)
        url = record["official_link"]
        if url in positions:
            index = positions[url]
            merged[index] = {
                **merged[index],
                **{key: value for key, value in record.items() if value not in (None, "", [], {})},
            }
        else:
            positions[url] = len(merged)
            merged.append(record)
    return merged


def persist_snapshot(path: str | Path, incoming: list[dict]) -> int:
    if not incoming:
        raise ValueError("No valid scraped records; existing snapshot preserved")
    path = Path(path)
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if not isinstance(existing, list):
        raise ValueError("Existing snapshot is not a scheme array")
    merged = merge_snapshot(existing, incoming)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".schemes-", suffix=".json", delete=False
        ) as output:
            temporary = output.name
            json.dump(merged, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    return len(merged)
