"""Retrieval: dense (Qdrant) + BM25 fused with RRF, then cross-encoder rerank.

Modes:
    dense          - vector search only
    hybrid         - dense + BM25 fused with Reciprocal Rank Fusion
    hybrid_rerank  - hybrid, then cross-encoder rerank (default, best)

CLI:
    python -m src.retrieve "who is eligible for the sample scheme"
"""
import argparse
import re
from functools import lru_cache

from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import models
from rank_bm25 import BM25Okapi

from src import config
from src.vector_store import get_qdrant, scroll_all


TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall((text or "").lower()) if len(t) > 1]


@lru_cache(maxsize=1)
def get_embedder() -> TextEmbedding:
    return TextEmbedding(model_name=config.EMBED_MODEL)


@lru_cache(maxsize=1)
def get_reranker() -> TextCrossEncoder:
    return TextCrossEncoder(model_name=config.RERANK_MODEL)


@lru_cache(maxsize=1)
def _bm25_index() -> tuple[BM25Okapi | None, list]:
    points = scroll_all()
    if not points:
        return None, []
    corpus = [tokenize(p.payload.get("text", "")) for p in points]
    if not any(corpus):
        return None, []
    return BM25Okapi(corpus), points


def embed_query(query: str) -> list[float]:
    return [float(v) for v in next(iter(get_embedder().embed([query])))]


def _payload_to_hit(point_id, payload: dict, score: float) -> dict:
    return {
        "id": str(point_id),
        "score": float(score),
        "text": payload.get("text", ""),
        "doc_id": payload.get("doc_id"),
        "title": payload.get("title"),
        "source": payload.get("source"),
        "page": payload.get("page"),
        "year": payload.get("year"),
        "chunk_index": payload.get("chunk_index"),
    }


def dense_search(query: str, limit: int) -> list[dict]:
    client = get_qdrant()
    if not client.collection_exists(config.COLLECTION):
        return []
    response = client.query_points(
        collection_name=config.COLLECTION,
        query=embed_query(query),
        limit=limit,
        with_payload=True,
    )
    return [
        _payload_to_hit(p.id, p.payload or {}, p.score)
        for p in getattr(response, "points", response)
    ]


def bm25_search(query: str, limit: int) -> list[dict]:
    bm25, points = _bm25_index()
    if bm25 is None or not points:
        return []
    tokens = tokenize(query)
    if not tokens:
        return []
    scores = bm25.get_scores(tokens)
    ranked = sorted(range(len(points)), key=lambda i: scores[i], reverse=True)[:limit]
    out = []
    for i in ranked:
        if scores[i] <= 0:
            continue
        point = points[i]
        out.append(_payload_to_hit(point.id, point.payload or {}, scores[i]))
    return out


def rrf_fuse(ranked_lists: list[list[dict]], k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion over multiple ranked hit lists."""
    fused: dict[str, dict] = {}
    for hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            key = hit["id"]
            if key not in fused:
                fused[key] = {**hit, "score": 0.0, "ranks": {}}
            fused[key]["score"] += 1.0 / (k + rank)
    return sorted(fused.values(), key=lambda h: h["score"], reverse=True)


def rerank(query: str, hits: list[dict], top_k: int) -> list[dict]:
    if not hits:
        return []
    texts = [h["text"] for h in hits]
    scores = [float(s) for s in get_reranker().rerank(query, texts)]
    for hit, score in zip(hits, scores):
        hit["rerank_score"] = score
    return sorted(hits, key=lambda h: h["rerank_score"], reverse=True)[:top_k]


def search(
    query: str,
    top_k: int | None = None,
    mode: str = "hybrid_rerank",
    candidate_k: int | None = None,
) -> list[dict]:
    top_k = top_k or config.TOP_K
    candidate_k = candidate_k or config.CANDIDATE_K
    if not query.strip():
        return []

    dense_hits = dense_search(query, candidate_k)
    if mode == "dense":
        return dense_hits[:top_k]

    bm25_hits = bm25_search(query, candidate_k)
    fused = rrf_fuse([dense_hits, bm25_hits])[:candidate_k]
    if mode == "hybrid":
        return fused[:top_k]
    if mode == "hybrid_rerank":
        return rerank(query, fused, top_k)
    raise ValueError(f"Unknown mode: {mode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the retriever.")
    parser.add_argument("query")
    parser.add_argument("--mode", default="hybrid_rerank", choices=["dense", "hybrid", "hybrid_rerank"])
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    args = parser.parse_args()

    hits = search(args.query, top_k=args.top_k, mode=args.mode)
    for i, hit in enumerate(hits, start=1):
        score = hit.get("rerank_score", hit.get("score"))
        print(f"[{i}] {hit['title']} | page {hit['page']} | year {hit['year']} | score {score:.4f}")
        print(hit["text"][:300].replace("\n", " "))
        print()
    get_qdrant().close()


if __name__ == "__main__":
    main()
