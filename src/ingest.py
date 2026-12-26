"""Ingest documents from data/raw into Qdrant.

Usage:
    python -m src.ingest              # add new docs (skips already-ingested files)
    python -m src.ingest --recreate   # wipe the collection and rebuild
"""
import argparse
import hashlib
import re
import uuid
from pathlib import Path

import pymupdf
from bs4 import BeautifulSoup
from fastembed import TextEmbedding
from qdrant_client import models

from src import config
from src.chunking import chunk_text, extract_year
from src.vector_store import collection_exists, get_qdrant

NAMESPACE = uuid.UUID("6f0e9a1e-2f5b-4a4e-9f39-1d6b6f2a8d10")
SUPPORTED = {".pdf", ".html", ".htm", ".md", ".txt"}


def _doc_id(source: str) -> str:
    return str(uuid.uuid5(NAMESPACE, source))


def extract_pdf(path: Path) -> list[tuple[int, str]]:
    pages = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            pages.append((i, page.get_text("text")))
    return pages


def extract_html(path: Path) -> list[tuple[int, str]]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text("\n")
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return [(1, text)]


def extract_plain(path: Path) -> list[tuple[int, str]]:
    return [(1, path.read_text(encoding="utf-8", errors="ignore"))]


def extract_pages(path: Path) -> list[tuple[int, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path)
    if suffix in {".html", ".htm"}:
        return extract_html(path)
    return extract_plain(path)


def discover_files(raw_dir: Path) -> list[Path]:
    return sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED
    )


def _existing_doc_ids(client, doc_ids: set[str]) -> set[str]:
    if not doc_ids or not collection_exists():
        return set()
    found: set[str] = set()
    for doc_id in doc_ids:
        points, _ = client.scroll(
            collection_name=config.COLLECTION,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_id",
                        match=models.MatchValue(value=doc_id),
                    )
                ]
            ),
            limit=1,
            with_payload=False,
            with_vectors=False,
        )
        if points:
            found.add(doc_id)
    return found


def _ensure_collection(client, recreate: bool) -> None:
    if recreate and client.collection_exists(config.COLLECTION):
        client.delete_collection(config.COLLECTION)
    if not client.collection_exists(config.COLLECTION):
        client.create_collection(
            collection_name=config.COLLECTION,
            vectors_config=models.VectorParams(
                size=config.EMBED_DIM,
                distance=models.Distance.COSINE,
            ),
        )


def build_chunk_records(path: Path) -> list[dict]:
    source = path.relative_to(config.RAW_DIR).as_posix() if path.is_relative_to(config.RAW_DIR) else path.name
    title = path.stem.replace("_", " ").replace("-", " ").strip()
    pages = extract_pages(path)
    year = extract_year(path.name, title, *(text[:500] for _, text in pages))
    doc_id = _doc_id(source)

    records: list[dict] = []
    for page, text in pages:
        chunks = chunk_text(text, config.CHUNK_CHARS, config.CHUNK_OVERLAP_CHARS)
        for idx, chunk in enumerate(chunks):
            records.append(
                {
                    "doc_id": doc_id,
                    "title": title,
                    "source": source,
                    "page": page,
                    "year": year,
                    "chunk_index": len(records),
                    "text": chunk,
                }
            )
    return records


def embed_texts(texts: list[str]) -> list[list[float]]:
    embedder = TextEmbedding(model_name=config.EMBED_MODEL)
    return [list(map(float, v)) for v in embedder.embed(texts)]


def ingest(raw_dir: Path | None = None, recreate: bool = False) -> dict:
    raw_dir = Path(raw_dir or config.RAW_DIR)
    files = discover_files(raw_dir)
    if not files:
        return {"files": 0, "chunks": 0, "skipped_docs": 0, "message": f"No docs in {raw_dir}"}

    client = get_qdrant()
    _ensure_collection(client, recreate)

    doc_ids = {_doc_id(p.relative_to(raw_dir).as_posix()) for p in files}
    skip = set() if recreate else _existing_doc_ids(client, doc_ids)

    total_files, total_chunks, skipped_docs, failures = 0, 0, 0, []
    for path in files:
        source = path.relative_to(raw_dir).as_posix()
        if _doc_id(source) in skip:
            skipped_docs += 1
            continue
        try:
            records = build_chunk_records(path)
            if not records:
                failures.append({"file": source, "error": "no extractable text (scanned PDF? run OCR)"})
                continue
            vectors = embed_texts([r["text"] for r in records])
            points = []
            for record, vector in zip(records, vectors):
                point_id = str(uuid.uuid5(NAMESPACE, f"{record['doc_id']}:{record['chunk_index']}"))
                points.append(
                    models.PointStruct(
                        id=point_id,
                        vector=vector,
                        payload=record,
                    )
                )
            client.upsert(collection_name=config.COLLECTION, points=points, wait=True)
            total_files += 1
            total_chunks += len(records)
            print(f"OK  {source} -> {len(records)} chunks")
        except Exception as exc:  # keep ingesting other files
            failures.append({"file": source, "error": str(exc)})
            print(f"ERR {source}: {exc}")

    return {
        "files": total_files,
        "chunks": total_chunks,
        "skipped_docs": skipped_docs,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into Qdrant.")
    parser.add_argument("--raw-dir", default=str(config.RAW_DIR))
    parser.add_argument("--recreate", action="store_true", help="drop and rebuild collection")
    args = parser.parse_args()
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)

    summary = ingest(Path(args.raw_dir), recreate=args.recreate)
    print(summary)
    # Release the local Qdrant file lock before the process exits.
    get_qdrant().close()


if __name__ == "__main__":
    main()
