# Scheme Saathi

RAG assistant that answers questions about government scheme documents with citations, refuses when the documents don't say, and is measured with a real eval harness.

> Informational only — verify on the official portal.

## Architecture

```
data/raw (PDF/HTML/MD)
   -> src/ingest.py      extract -> chunk -> embed (bge-small) -> Qdrant
query
   -> src/retrieve.py    dense (Qdrant) + BM25 -> RRF -> cross-encoder rerank
   -> src/generate.py    LLM answer with [n] citations, refusal, injection filter
   -> api/main.py        FastAPI /ask + /stats + web UI, sqlite cache & logs
evals/questions.jsonl
   -> src/eval.py        recall@k (dense vs hybrid vs rerank) + faithfulness/citation/refusal
```

## Step 1 — Collect documents

`src/collect.py` pulls structured scheme documents from MyScheme (myscheme.gov.in, the government's official scheme platform) and optionally downloads the guideline PDFs linked from each scheme page.

```powershell
# Fetch specific schemes by slug (slugs are in the MyScheme URL: /schemes/<slug>)
.\.venv\Scripts\python.exe -m src.collect --slugs pm-kisan,kcc,pmjay

# Search and filter, e.g. 10 central agriculture schemes
.\.venv\Scripts\python.exe -m src.collect --keyword "" --level Central --categories "Agriculture" --limit 10

# No guideline PDFs (faster, smaller)
.\.venv\Scripts\python.exe -m src.collect --slugs pm-kisan --no-pdfs
```

It needs `MYSCHEME_API_KEY` in `.env` (the website's public frontend key: open myscheme.gov.in, DevTools > Network, copy the `x-api-key` header value). Requests are rate-limited and resumable through `data/processed/collection_manifest.csv`.

Output:
- `data/raw/myscheme/<slug>.md` — one document per scheme: description, eligibility, benefits, exclusions, application process, documents required, FAQs, references (with source URLs).
- `data/raw/myscheme_pdfs/<slug>__<n>_<title>.pdf` — guideline PDFs when a valid one is linked (gitignored; some official links are login pages or broken and are recorded in the manifest).
- `data/processed/collection_manifest.csv` — what was collected, with failures, for your README/notes.

You can also drop any other PDFs/HTML you find (ministry guidelines, state portals) straight into `data/raw/` — the ingest step handles both.

**Starter corpus already collected**: 58 central schemes (~510 KB of structured Markdown) + 27 guideline PDFs across agriculture, health, housing, women & child, social welfare, education, business, banking, skills and rural development.

## Quickstart

```powershell
# 1. deps (already installed in .venv if this scaffold was generated for you)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. env
Copy-Item .env.example .env
# add LLM_API_KEY (OpenAI, Groq, Gemini OpenAI-compatible endpoint, etc.)

# 3. ingest documents
.\.venv\Scripts\python.exe -m src.ingest --recreate

# 4. test retrieval (no LLM key needed)
.\.venv\Scripts\python.exe -m src.retrieve "who is eligible for PM-KISAN"

# 5. run the API + UI
.\.venv\Scripts\python.exe -m uvicorn api.main:app --port 8000
# open http://127.0.0.1:8000
```

On Linux/macOS use `source .venv/bin/activate` and `python ...`.

## Evaluation

```powershell
# retrieval only (fast, free)
.\.venv\Scripts\python.exe -m src.eval --questions evals/questions.jsonl

# full generation eval incl. LLM judge (needs LLM_API_KEY + quota)
.\.venv\Scripts\python.exe -m src.eval --questions evals/questions.jsonl --gen

# cheaper run: generation eval on an even subset (answerable + unanswerable)
.\.venv\Scripts\python.exe -m src.eval --questions evals/questions.jsonl --gen --gen-subset 20

# reuse the retrieval results already saved in evals/results.json
.\.venv\Scripts\python.exe -m src.eval --questions evals/questions.jsonl --gen --gen-only --gen-subset 20
```

Questions live in `evals/questions.jsonl`, one JSON per line:

```json
{"question": "Who is eligible?", "expected_doc": "pm-kisan", "expected_page": null, "answerable": true, "category": "eligibility"}
```

`expected_doc` is matched case-insensitively against the source filename / title / doc_id. The current 62-question starter set was derived from official scheme FAQs (48 answerable questions across 24 schemes) plus 14 unanswerable questions. Replace/expand it with real user questions as you collect them.

## Results

Measured on 26 Dec 2026 — see `evals/results.json` for per-question details.

| Metric | Value |
| --- | --- |
| Documents / chunks | 85 files (58 scheme Markdown + 27 guideline PDFs) / 1,751 chunks |
| Users | Pilot stage — not yet publicly launched |
| Recall@5 — dense | 77.1% (37/48) |
| Recall@5 — hybrid (BM25 + dense) | 91.7% (44/48) |
| Recall@5 — hybrid + rerank | 91.7% (44/48) |
| Faithfulness (answerable) | 85.7% (12/14 answerable questions) |
| Citation accuracy | 92.9% (13/14) |
| Refusal accuracy (unanswerable) | 83.3% (5/6) |
| p95 latency | 25.5 s in eval run (includes Groq free-tier retry backoff); unthrottled single request: ~1–2 s generation + ~1–4 s retrieval |
| Cost per query | $0.00 on Groq free tier (~3.4k prompt + 0.4k completion tokens per answered question; set prices in `.env` for USD) |

Notes on the generation numbers: the starter golden set has 48 answerable questions, but generation eval ran on an even 20-question subset (14 answerable + 6 unanswerable) because Groq's free tier hit its daily token cap. Findings from that run worth fixing before the full run: 4 answers had no `[n]` citation (uncited), 2 answers were judged unfaithful, and 1 unanswerable question ("minimum salary for a software engineer") was not refused. Rerun `--gen` without `--gen-subset` (or on a paid tier) for final resume numbers, and add real user questions to the golden set.

## Project layout

```
data/raw/            put documents here
data/processed/      manifests
src/collect.py       MyScheme API collector: scheme Markdown + guideline PDFs
src/ingest.py        extraction, chunking, embeddings, Qdrant upsert
src/retrieve.py      dense + BM25 + RRF + rerank, CLI
src/generate.py      prompt, citations, refusal, injection filter
src/eval.py          recall@k and generation eval, CLI
src/store.py         sqlite request logs + cache + /stats
api/main.py          FastAPI service
api/static/index.html  minimal chat UI
evals/               questions.jsonl + results
tests/               unit tests (pytest)
```

## Deploying

1. Create a free Qdrant Cloud cluster and copy its URL + API key.
2. Run ingest locally with `QDRANT_URL` / `QDRANT_API_KEY` set in `.env` so the cloud collection is populated.
3. Deploy the repo to Render / Railway / Fly with env vars `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, `QDRANT_URL`, `QDRANT_API_KEY`, `PRICE_INPUT_PER_1M`, `PRICE_OUTPUT_PER_1M`.
4. Put the live link at the top of this README and on your resume.

## Notes and gotchas

- Local Qdrant (`data/qdrant`) locks the folder while the API runs; stop the API before re-running `src.ingest`.
- Scanned PDFs need OCR; `ingest` reports files with no extractable text.
- Chunking is paragraph-based, ~2400 chars with ~360 overlap; tune `CHUNK_CHARS` / `CHUNK_OVERLAP_CHARS`.
- The LLM judge is noisy; spot-check ~20% of rows manually before trusting faithfulness numbers.
- Never commit `.env` or private documents.
