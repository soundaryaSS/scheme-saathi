"""FastAPI service: /ask, /stats, /health and the web UI at /."""
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from src import config
from src.generate import answer_question, estimate_cost_usd, smalltalk_reply
from src.retrieve import search
from src.store import get_cached, get_stats, init_db, log_request, set_cached

app = FastAPI(title="Scheme Saathi", version="0.1.0")
STATIC_DIR = Path(__file__).parent / "static"
_rate_buckets: dict[str, deque] = defaultdict(deque)

DISCLAIMER = "Informational only — verify on the official portal."


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=config.TOP_K, ge=1, le=10)


def _check_rate_limit(request: Request) -> None:
    ip = request.client.host if request.client else "unknown"
    now = time.time()
    bucket = _rate_buckets[ip]
    while bucket and now - bucket[0] > 60:
        bucket.popleft()
    if len(bucket) >= config.RATE_LIMIT_PER_MIN:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again in a minute.")
    bucket.append(now)


@app.on_event("startup")
def startup() -> None:
    init_db()


@app.on_event("shutdown")
def shutdown() -> None:
    from src import vector_store

    try:
        vector_store.get_qdrant().close()
    except Exception:
        pass
    vector_store.get_qdrant.cache_clear()


@app.get("/")
def index():
    file = STATIC_DIR / "index.html"
    if file.exists():
        return FileResponse(file)
    return {"service": "scheme-saathi", "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "collection": config.COLLECTION}


@app.get("/stats")
def stats():
    return get_stats()


@app.post("/ask")
def ask(payload: AskRequest, request: Request):
    _check_rate_limit(request)
    question = payload.question.strip()
    started = time.perf_counter()

    reply = smalltalk_reply(question)
    if reply is not None:
        latency_ms = (time.perf_counter() - started) * 1000
        log_request(question, latency_ms, error=None)
        return {
            "question": question,
            "answer": reply,
            "refused": False,
            "greeting": True,
            "citations": [],
            "invalid_citations": [],
            "uncited": False,
            "disclaimer": DISCLAIMER,
            "model": "smalltalk",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "model": "smalltalk"},
            "cost_usd": 0.0,
            "latency_ms": round(latency_ms, 1),
            "cached": False,
        }

    cached_payload = get_cached(question)
    if cached_payload is not None:
        latency_ms = (time.perf_counter() - started) * 1000
        log_request(question, latency_ms, cached=True, refused=cached_payload.get("refused", False))
        return {**cached_payload, "cached": True, "latency_ms": round(latency_ms, 1)}

    try:
        hits = search(question, top_k=payload.top_k, mode="hybrid_rerank")
        answer = answer_question(question, hits)
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        log_request(question, latency_ms, error=str(exc)[:300])
        raise HTTPException(status_code=503, detail=f"Service error: {exc}") from exc

    latency_ms = (time.perf_counter() - started) * 1000
    cost = estimate_cost_usd(answer.prompt_tokens, answer.completion_tokens)
    response = {
        "question": question,
        "answer": answer.answer,
        "refused": answer.refused,
        "citations": answer.citations,
        "invalid_citations": answer.invalid_citations,
        "uncited": answer.uncited,
        "disclaimer": DISCLAIMER,
        "model": answer.model,
        "usage": answer.usage(),
        "cost_usd": round(cost, 6),
        "latency_ms": round(latency_ms, 1),
        "cached": False,
    }
    set_cached(question, response)
    log_request(
        question,
        latency_ms,
        prompt_tokens=answer.prompt_tokens,
        completion_tokens=answer.completion_tokens,
        refused=answer.refused,
        cost_usd=cost,
    )
    return response
