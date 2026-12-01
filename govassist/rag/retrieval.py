"""BM25, dense retrieval and reciprocal rank fusion with explicit degradation."""

from __future__ import annotations

import collections
import logging
import math
import re
import threading
import time
import unicodedata
from typing import Callable

from govassist.rag.corpus import normalize_record, stable_scheme_id
from govassist.config import get_settings
from govassist.observability import measure

logger = logging.getLogger(__name__)
STOPWORDS = frozenset(
    "a an and are as at be by can do for from get how i in is it me my of on or please scheme schemes tell that the to what which with you about government find".split()
)
ALIASES = {
    "students": "student",
    "farmers": "farmer",
    "women": "woman",
    "girls": "girl",
    "loans": "loan",
    "scholarships": "scholarship",
    "pensions": "pension",
}


def tokenize(value: str) -> list[str]:
    value = unicodedata.normalize("NFKC", value).casefold()
    tokens = re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", value, re.UNICODE)
    return [ALIASES.get(token, token) for token in tokens if token not in STOPWORDS and len(token) > 1]


def _profile_allows(record: dict, profile: dict | None) -> bool:
    if not profile:
        return True
    requested = profile.get("state")
    if isinstance(requested, dict):
        requested = requested.get("value") if requested.get("confirmed", True) else None
    known = record.get("state")
    return (
        not requested
        or not known
        or str(known).casefold() in {str(requested).casefold(), "all india", "national", "india"}
    )


class BM25Retriever:
    def __init__(self, records: list[dict], k1: float = 1.5, b: float = 0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Invalid BM25 parameters")
        self.records = list({str(item["scheme_id"]): item for item in records}.values())
        self.k1, self.b = k1, b
        self.tokens = [collections.Counter(tokenize(record.get("search_text", ""))) for record in self.records]
        self.lengths = [sum(tokens.values()) for tokens in self.tokens]
        self.average_length = sum(self.lengths) / max(len(self.lengths), 1)
        self.frequency = collections.Counter(token for tokens in self.tokens for token in tokens)

    def search(self, query: str, top_k: int = 5, profile: dict | None = None) -> list[dict]:
        terms = set(tokenize(query))
        # Bounded prefix expansion supports partial scheme names without substring matching.
        for term in tuple(terms):
            if term not in self.frequency and len(term) >= 4:
                terms.update(sorted(token for token in self.frequency if token.startswith(term))[:8])
        if not terms or top_k <= 0:
            return []
        ranked = []
        count = len(self.records)
        for record, tokens, length in zip(self.records, self.tokens, self.lengths):
            if not _profile_allows(record, profile):
                continue
            score = 0.0
            for term in terms:
                tf = tokens.get(term, 0)
                if not tf:
                    continue
                df = self.frequency[term]
                idf = math.log(1 + (count - df + 0.5) / (df + 0.5))
                denominator = tf + self.k1 * (1 - self.b + self.b * length / max(self.average_length, 1))
                score += idf * tf * (self.k1 + 1) / denominator
            if score > 0:
                ranked.append({**record, "score": score, "retrieval_score_type": "bm25"})
        ranked.sort(key=lambda record: (-record["score"], str(record["scheme_id"])))
        return ranked[:top_k]


def reciprocal_rank_fusion(rankings: list[list[dict]], top_k: int = 5, constant: int = 60) -> list[dict]:
    if constant <= 0:
        raise ValueError("RRF constant must be positive")
    merged: dict[str, dict] = {}
    for ranking in rankings:
        seen = set()
        for rank, record in enumerate(ranking, 1):
            key = str(record["scheme_id"])
            if key in seen:
                continue
            seen.add(key)
            if key not in merged:
                merged[key] = {**record, "score": 0.0, "retrieval_score_type": "rrf"}
            merged[key]["score"] += 1 / (constant + rank)
    return sorted(merged.values(), key=lambda record: (-record["score"], str(record["scheme_id"])))[:top_k]


class SchemeRetriever:
    def __init__(self, records: list[dict], dense_search: Callable | None = None, dense_threshold: float | None = None):
        self.records = records
        self.by_id = {record["scheme_id"]: record for record in records}
        settings = get_settings()
        self.keyword = BM25Retriever(records, settings.bm25_k1, settings.bm25_b)
        self.dense_search = dense_search
        self.dense_threshold = dense_threshold
        self._embedding = None
        self._qdrant = None
        self._dense_lock = threading.Lock()

    def _dense(self, query: str, top_k: int) -> list[dict]:
        if self.dense_search:
            raw_results = self.dense_search(query, top_k)
        else:
            with self._dense_lock:
                if self._embedding is None:
                    from govassist.rag.embeddings import EmbeddingService

                    self._embedding = EmbeddingService(get_settings().embedding_model)
                if self._qdrant is None:
                    from govassist.rag.vector_store import QdrantManager

                    self._qdrant = QdrantManager(collection_name=get_settings().qdrant_collection)
            vector = self._embedding.embed_query(query)
            with measure("vector_search"):
                raw_results = self._qdrant.search(vector, top_k=min(top_k * 5, 500))
        threshold = self.dense_threshold if self.dense_threshold is not None else get_settings().similarity_threshold
        ranked, seen = [], set()
        for result in raw_results:
            if float(result.get("score", 0)) < threshold:
                continue
            record = self.by_id.get(result.get("scheme_id") or stable_scheme_id(result))
            # Never surface orphaned or stale vectors as current source evidence.
            if record is None or (result.get("content_hash") and result["content_hash"] != record["content_hash"]):
                continue
            if record["scheme_id"] in seen:
                continue
            seen.add(record["scheme_id"])
            ranked.append(
                {
                    **record,
                    "score": float(result["score"]),
                    "retrieval_score_type": "cosine",
                    "matched_section": result.get("section"),
                    "matched_text": result.get("chunk_text"),
                }
            )
        return ranked[:top_k]

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "keyword",
        top_k: int = 5,
        profile: dict | None = None,
        allow_fallback: bool = True,
    ) -> dict:
        settings = get_settings()
        if settings.reranking_enabled:
            raise ValueError(
                "Reranking is not implemented: disable RERANKING_ENABLED until a measured reranker is added"
            )
        if mode not in {"keyword", "dense", "hybrid"}:
            raise ValueError("Retriever must be keyword, dense or hybrid")
        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")
        started = time.perf_counter()
        warnings = []
        if not query.strip() or not tokenize(query):
            results = []
        elif mode == "keyword":
            results = self.keyword.search(query, top_k, profile)
        else:
            try:
                candidates = max(top_k, settings.dense_top_k)
                dense = [item for item in self._dense(query, candidates) if _profile_allows(item, profile)]
                if mode == "hybrid":
                    results = reciprocal_rank_fusion(
                        [dense, self.keyword.search(query, max(top_k, settings.keyword_top_k), profile)],
                        top_k,
                        settings.rrf_k,
                    )
                else:
                    results = dense[:top_k]
            except Exception as exc:
                if not allow_fallback:
                    raise
                logger.warning("Dense retrieval unavailable: %s", type(exc).__name__)
                warnings.append("Dense retrieval unavailable; keyword retrieval was used.")
                results = self.keyword.search(query, top_k, profile)
        return {
            "results": results,
            "retriever": "keyword" if warnings else mode,
            "degraded": bool(warnings),
            "warnings": warnings,
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        }


_cached_retriever: SchemeRetriever | None = None
_cached_signature = None
_cache_lock = threading.Lock()


def get_retriever() -> SchemeRetriever:
    from govassist.api.db_utils import fetch_schemes_from_db

    global _cached_retriever, _cached_signature
    records = []
    for raw in fetch_schemes_from_db():
        try:
            records.append(normalize_record(raw))
        except ValueError:
            logger.warning("Invalid stored scheme excluded from retrieval")
    signature = tuple((record["scheme_id"], record["content_hash"]) for record in records)
    with _cache_lock:
        if _cached_retriever is None or signature != _cached_signature:
            _cached_retriever = SchemeRetriever(records)
            _cached_signature = signature
    return _cached_retriever


def retrieve_schemes(
    query: str, profile: dict | None = None, *, mode: str | None = None, top_k: int | None = None
) -> dict:
    settings = get_settings()
    return get_retriever().retrieve(
        query,
        mode=mode or settings.retriever_type,
        top_k=top_k if top_k is not None else settings.retrieval_top_k,
        profile=profile,
    )
