"""Qdrant client + small helpers shared by ingest / retrieve / api."""
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient

from src import config


@lru_cache(maxsize=1)
def get_qdrant() -> QdrantClient:
    """Use Qdrant Cloud if QDRANT_URL is set, otherwise a local on-disk Qdrant."""
    if config.QDRANT_URL:
        return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)
    Path(config.QDRANT_PATH).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=config.QDRANT_PATH)


def collection_exists() -> bool:
    return get_qdrant().collection_exists(config.COLLECTION)


def scroll_all(batch: int = 256) -> list:
    """Return every point with payload (used to build the BM25 index)."""
    client = get_qdrant()
    points, offset = [], None
    while True:
        batch_points, offset = client.scroll(
            collection_name=config.COLLECTION,
            limit=batch,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(batch_points)
        if offset is None:
            break
    return points
