"""SQLite storage for request logs, cache, and stats."""
import json
import sqlite3
import time
from pathlib import Path

from src import config

DB_PATH = config.DATA_DIR / "app.db"


def _connect() -> sqlite3.Connection:
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                question TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                prompt_tokens INTEGER DEFAULT 0,
                completion_tokens INTEGER DEFAULT 0,
                refused INTEGER DEFAULT 0,
                cached INTEGER DEFAULT 0,
                cost_usd REAL DEFAULT 0,
                error TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cache (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )


def normalize_question(question: str) -> str:
    return " ".join(question.lower().split()).strip("?!. ")


def get_cached(question: str) -> dict | None:
    init_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT value FROM cache WHERE key = ?", (normalize_question(question),)
        ).fetchone()
    return json.loads(row["value"]) if row else None


def set_cached(question: str, payload: dict) -> None:
    init_db()
    with _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO cache (key, value, created_at) VALUES (?, ?, ?)",
            (normalize_question(question), json.dumps(payload), time.time()),
        )


def log_request(
    question: str,
    latency_ms: float,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    refused: bool = False,
    cached: bool = False,
    cost_usd: float = 0.0,
    error: str | None = None,
) -> None:
    init_db()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO requests (ts, question, latency_ms, prompt_tokens, completion_tokens,
                                  refused, cached, cost_usd, error)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                time.time(),
                question[:500],
                latency_ms,
                prompt_tokens,
                completion_tokens,
                int(refused),
                int(cached),
                cost_usd,
                error,
            ),
        )


def get_stats() -> dict:
    init_db()
    with _connect() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_requests,
                SUM(CASE WHEN cached = 1 THEN 1 ELSE 0 END) AS cached_requests,
                SUM(CASE WHEN refused = 1 THEN 1 ELSE 0 END) AS refused_requests,
                SUM(prompt_tokens) AS prompt_tokens,
                SUM(completion_tokens) AS completion_tokens,
                SUM(cost_usd) AS total_cost_usd,
                AVG(CASE WHEN cached = 0 AND error IS NULL THEN latency_ms END) AS avg_latency_ms,
                MAX(CASE WHEN cached = 0 AND error IS NULL THEN latency_ms END) AS max_latency_ms
            FROM requests
            """
        ).fetchone()
        recent = conn.execute(
            "SELECT ts, question, latency_ms, refused, cached, error FROM requests ORDER BY id DESC LIMIT 10"
        ).fetchall()
    stats = {k: row[k] for k in row.keys()}
    stats["recent"] = [dict(r) for r in recent]
    return stats
