import atexit
from contextlib import nullcontext
from functools import wraps
import logging
import threading
from typing import Any, Dict, List, Optional

from govassist.config import get_settings
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    PointStruct,
    PointIdsList,
    VectorParams,
)

logger = logging.getLogger(__name__)


_local_clients = {}
_local_locks = {}
_client_lock = threading.Lock()


def close_local_clients():
    with _client_lock:
        for client in _local_clients.values():
            client.close()
        _local_clients.clear()
        _local_locks.clear()


atexit.register(close_local_clients)


def _serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._operation_lock:
            return method(self, *args, **kwargs)

    return call


class QdrantManager:
    """Small wrapper around Qdrant for this project."""

    def __init__(
        self,
        collection_name: str | None = None,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        settings = get_settings()
        self.collection_name = collection_name or settings.qdrant_collection
        qdrant_mode = settings.qdrant_mode
        local_path = str(settings.qdrant_local_path)
        qdrant_url = url or settings.qdrant_url
        qdrant_api_key = api_key or settings.qdrant_api_key

        if qdrant_mode == "local":
            with _client_lock:
                if local_path not in _local_clients:
                    logger.info("Using local Qdrant storage at: %s", local_path)
                    _local_clients[local_path] = QdrantClient(path=local_path, force_disable_check_same_thread=True)
                    _local_locks[local_path] = threading.RLock()
                self.client = _local_clients[local_path]
                self._operation_lock = _local_locks[local_path]
        else:
            self._operation_lock = nullcontext()
            logger.info("Connecting to Qdrant server: %s", qdrant_url)
            self.client = QdrantClient(
                url=qdrant_url, api_key=qdrant_api_key, timeout=settings.external_timeout_seconds
            )

    @_serialized
    def ensure_collection(self, vector_size: int) -> None:
        collections = self.client.get_collections().collections
        existing = {collection.name for collection in collections}

        if self.collection_name in existing:
            config = self.client.get_collection(self.collection_name).config.params.vectors
            if getattr(config, "size", None) != vector_size or getattr(config, "distance", None) != Distance.COSINE:
                raise ValueError(
                    "Existing vector collection has an incompatible size or distance; use a new collection or explicitly rebuild it"
                )
            logger.info("Qdrant collection '%s' already exists", self.collection_name)
            return

        logger.info("Creating Qdrant collection '%s'", self.collection_name)
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    @_serialized
    def recreate_collection(self, vector_size: int) -> None:
        logger.info("Recreating Qdrant collection '%s'", self.collection_name)
        self.client.recreate_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    @_serialized
    def count(self) -> int:
        response = self.client.count(collection_name=self.collection_name, exact=True)
        return response.count

    @_serialized
    def upsert_schemes(
        self,
        schemes: List[Dict[str, Any]],
        embeddings: List[List[float]],
        batch_size: int = 64,
    ) -> None:
        if len(schemes) != len(embeddings):
            raise ValueError("Number of schemes and embeddings must match.")

        for start in range(0, len(schemes), batch_size):
            end = start + batch_size
            batch_schemes = schemes[start:end]
            batch_vectors = embeddings[start:end]

            points = [
                PointStruct(
                    id=scheme["id"],
                    vector=vector,
                    payload=scheme,
                )
                for scheme, vector in zip(batch_schemes, batch_vectors)
            ]
            self.client.upsert(collection_name=self.collection_name, points=points)

        logger.info("Inserted %s schemes into Qdrant", len(schemes))

    @_serialized
    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        tag: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query_filter = None
        if tag:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="tags",
                        match=MatchAny(any=[tag.strip().lower()]),
                    )
                ]
            )

        try:
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=top_k,
                query_filter=query_filter,
                with_payload=True,
            )

            formatted = []
            for item in response.points:
                payload = dict(item.payload or {})
                payload["score"] = item.score
                formatted.append(payload)
            return formatted
        except Exception as e:
            logger.warning("Qdrant search failed: %s", type(e).__name__)
            raise

    @_serialized
    def delete_points(self, point_ids: list[str]) -> None:
        if point_ids:
            self.client.delete(
                collection_name=self.collection_name, points_selector=PointIdsList(points=point_ids), wait=True
            )
