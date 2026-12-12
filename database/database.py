"""
Database Layer (`database/database.py`)

Manages SQLite schema initialization and append-only provenance persistence for:
- Extracted claims and input hashes
- Retrieved evidence snapshots (Local and External Web, with source URL,
  evidence version, and SHA-256 hashes)
- Chronological verification provenance history (append-only so historical
  verification records are always preserved)
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterator, List, Optional


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "provenance.db"


@contextmanager
def _connect(db_path: Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def initialize_database(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Create SQLite tables for claims, evidence snapshots, and verification history."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS claims (
                claim_id TEXT PRIMARY KEY,
                input_hash TEXT NOT NULL,
                claim_hash TEXT NOT NULL,
                claim_text TEXT NOT NULL,
                original_sentence TEXT NOT NULL,
                source_platform TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS evidence_snapshots (
                snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                evidence_id TEXT NOT NULL,
                claim_id TEXT NOT NULL,
                retrieval_origin TEXT NOT NULL,
                source_name TEXT NOT NULL,
                source_url TEXT,
                source_reference TEXT NOT NULL,
                publication_date TEXT,
                evidence_version TEXT NOT NULL,
                evidence_hash TEXT NOT NULL,
                document_hash TEXT,
                evidence_text TEXT NOT NULL,
                similarity_score REAL,
                credibility_score REAL,
                freshness_score REAL,
                quality_score REAL,
                retrieval_timestamp_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS verification_history (
                history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                claim_id TEXT NOT NULL,
                claim_text TEXT NOT NULL,
                evidence_id TEXT,
                evidence_hash TEXT,
                evidence_version TEXT,
                retrieval_origin TEXT,
                source_name TEXT,
                source_url TEXT,
                overall_status TEXT NOT NULL,
                predicted_relationship TEXT,
                entailment_score REAL,
                contradiction_score REAL,
                neutral_score REAL,
                model_name TEXT,
                model_version TEXT,
                status_reason TEXT,
                is_duplicate_evidence INTEGER NOT NULL DEFAULT 0,
                verification_timestamp_utc TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_evidence_claim_id
                ON evidence_snapshots (claim_id);
            CREATE INDEX IF NOT EXISTS idx_history_claim_id
                ON verification_history (claim_id);
            """
        )


def upsert_claim_record(
    *,
    claim_id: str,
    input_hash: str,
    claim_hash: str,
    claim_text: str,
    original_sentence: str,
    source_platform: str,
    created_at_utc: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Insert or preserve a claim record."""
    initialize_database(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO claims (
                claim_id, input_hash, claim_hash, claim_text,
                original_sentence, source_platform, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                claim_id,
                input_hash,
                claim_hash,
                claim_text,
                original_sentence,
                source_platform,
                created_at_utc,
            ),
        )


def insert_evidence_snapshot(
    *,
    evidence_id: str,
    claim_id: str,
    retrieval_origin: str,
    source_name: str,
    source_url: Optional[str],
    source_reference: str,
    publication_date: Optional[str],
    evidence_version: str,
    evidence_hash: str,
    document_hash: str,
    evidence_text: str,
    similarity_score: float,
    credibility_score: float,
    freshness_score: float,
    quality_score: float,
    retrieval_timestamp_utc: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Append a retrieved evidence snapshot to SQLite."""
    initialize_database(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO evidence_snapshots (
                evidence_id, claim_id, retrieval_origin, source_name, source_url,
                source_reference, publication_date, evidence_version, evidence_hash,
                document_hash, evidence_text, similarity_score, credibility_score,
                freshness_score, quality_score, retrieval_timestamp_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                evidence_id,
                claim_id,
                retrieval_origin,
                source_name,
                source_url,
                source_reference,
                publication_date,
                evidence_version,
                evidence_hash,
                document_hash,
                evidence_text,
                similarity_score,
                credibility_score,
                freshness_score,
                quality_score,
                retrieval_timestamp_utc,
            ),
        )
        return int(cur.lastrowid or 0)


def append_verification_event(
    *,
    claim_id: str,
    claim_text: str,
    evidence_id: Optional[str],
    evidence_hash: Optional[str],
    evidence_version: Optional[str],
    retrieval_origin: Optional[str],
    source_name: Optional[str],
    source_url: Optional[str],
    overall_status: str,
    predicted_relationship: Optional[str],
    entailment_score: Optional[float],
    contradiction_score: Optional[float],
    neutral_score: Optional[float],
    model_name: Optional[str],
    model_version: Optional[str],
    status_reason: str,
    is_duplicate_evidence: bool,
    verification_timestamp_utc: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Append an immutable chronological verification event to SQLite."""
    initialize_database(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO verification_history (
                claim_id, claim_text, evidence_id, evidence_hash, evidence_version,
                retrieval_origin, source_name, source_url, overall_status,
                predicted_relationship, entailment_score, contradiction_score,
                neutral_score, model_name, model_version, status_reason,
                is_duplicate_evidence, verification_timestamp_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                claim_id,
                claim_text,
                evidence_id,
                evidence_hash,
                evidence_version,
                retrieval_origin,
                source_name,
                source_url,
                overall_status,
                predicted_relationship,
                entailment_score,
                contradiction_score,
                neutral_score,
                model_name,
                model_version,
                status_reason,
                1 if is_duplicate_evidence else 0,
                verification_timestamp_utc,
            ),
        )
        return int(cur.lastrowid or 0)


def fetch_verification_history(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    claim_id: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """Query historical verification events ordered newest first."""
    initialize_database(db_path)
    with _connect(db_path) as conn:
        if claim_id:
            rows = conn.execute(
                """
                SELECT * FROM verification_history
                WHERE claim_id = ?
                ORDER BY history_id DESC
                LIMIT ?
                """,
                (claim_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM verification_history
                ORDER BY history_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]


def fetch_evidence_snapshots(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    claim_id: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """Query persisted evidence snapshots ordered newest first."""
    initialize_database(db_path)
    with _connect(db_path) as conn:
        if claim_id:
            rows = conn.execute(
                """
                SELECT * FROM evidence_snapshots
                WHERE claim_id = ?
                ORDER BY snapshot_id DESC
                LIMIT ?
                """,
                (claim_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM evidence_snapshots
                ORDER BY snapshot_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
