"""
Module 6: Content Provenance Engine (`provenance.py`)

Persists claim-level evidence lineage and append-only historical verification
records in SQLite (`database/database.py`), recording whether each piece of
evidence originated from the Local curated corpus or External Web search.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from database.database import (
    DEFAULT_DB_PATH,
    append_verification_event,
    fetch_evidence_snapshots,
    fetch_verification_history,
    initialize_database,
    insert_evidence_snapshot,
    upsert_claim_record,
)
from modules.claim_extraction import ClaimExtractionResult
from modules.evidence_retrieval import BatchEvidenceRetrievalResult
from modules.hallucination_detection import BatchVerificationResult
from modules.preprocessing import PreprocessedInput


@dataclass(frozen=True)
class ProvenanceRecord:
    """Structured provenance schema linking a claim to versioned evidence."""

    claim_id: str
    original_response: str
    extracted_claim: str
    evidence_source: Optional[str]
    evidence_passage: Optional[str]
    source_url: Optional[str]
    retrieval_timestamp_utc: Optional[str]
    publication_date: Optional[str]
    verification_result: str
    model_name: Optional[str]
    model_version: Optional[str]
    evidence_document_hash: Optional[str]
    evidence_version_id: Optional[str]
    evidence_id: Optional[str] = None
    retrieval_origin: str = "Local"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def record_provenance(
    entry: ProvenanceRecord,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """Persist a single `ProvenanceRecord` into the append-only verification log."""
    initialize_database(db_path)
    return append_verification_event(
        claim_id=entry.claim_id,
        claim_text=entry.extracted_claim,
        evidence_id=entry.evidence_id,
        evidence_hash=entry.evidence_document_hash,
        evidence_version=entry.evidence_version_id,
        retrieval_origin=entry.retrieval_origin,
        source_name=entry.evidence_source,
        source_url=entry.source_url,
        overall_status=entry.verification_result,
        predicted_relationship=None,
        entailment_score=None,
        contradiction_score=None,
        neutral_score=None,
        model_name=entry.model_name,
        model_version=entry.model_version,
        status_reason="Direct provenance record entry.",
        is_duplicate_evidence=False,
        verification_timestamp_utc=entry.retrieval_timestamp_utc or _utc_now_iso(),
        db_path=db_path,
    )


def persist_verification_run(
    preprocessed: PreprocessedInput,
    extraction: ClaimExtractionResult,
    evidence_batch: BatchEvidenceRetrievalResult,
    verification_batch: Optional[BatchVerificationResult] = None,
    *,
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    """
    Persist claims, retrieved evidence snapshots (Local or External Web), and
    append-only historical verification records for a full pipeline run.

    Returns the number of verification history rows appended.
    """
    initialize_database(db_path)
    appended_count = 0

    for claim in extraction.claims:
        upsert_claim_record(
            claim_id=claim.claim_id,
            input_hash=preprocessed.input_hash,
            claim_hash=claim.claim_hash,
            claim_text=claim.claim_text,
            original_sentence=claim.original_sentence,
            source_platform=preprocessed.source_platform,
            created_at_utc=preprocessed.created_at_utc or _utc_now_iso(),
            db_path=db_path,
        )

        ev_result = evidence_batch.get_result_for_claim(claim.claim_id)
        if ev_result is not None:
            for rec in ev_result.evidence_records:
                insert_evidence_snapshot(
                    evidence_id=rec.evidence_id,
                    claim_id=rec.claim_id,
                    retrieval_origin=rec.retrieval_origin,
                    source_name=rec.source_name,
                    source_url=rec.source_url,
                    source_reference=rec.source_reference,
                    publication_date=rec.publication_date,
                    evidence_version=rec.evidence_version,
                    evidence_hash=rec.evidence_hash,
                    document_hash=rec.document_hash,
                    evidence_text=rec.evidence_text,
                    similarity_score=rec.similarity_score,
                    credibility_score=rec.credibility_score,
                    freshness_score=rec.freshness_score,
                    quality_score=rec.quality_score,
                    retrieval_timestamp_utc=rec.retrieval_timestamp_utc,
                    db_path=db_path,
                )

        ver_result = (
            verification_batch.get_result_for_claim(claim.claim_id)
            if verification_batch is not None
            else None
        )

        if ver_result is None:
            appended_count += 1
            append_verification_event(
                claim_id=claim.claim_id,
                claim_text=claim.claim_text,
                evidence_id=None,
                evidence_hash=None,
                evidence_version=None,
                retrieval_origin=ev_result.retrieval_origin if ev_result else None,
                source_name=None,
                source_url=None,
                overall_status=claim.verification_status,
                predicted_relationship=None,
                entailment_score=None,
                contradiction_score=None,
                neutral_score=None,
                model_name=None,
                model_version=None,
                status_reason=(
                    ev_result.status if ev_result is not None else "NLI verification unavailable."
                ),
                is_duplicate_evidence=False,
                verification_timestamp_utc=_utc_now_iso(),
                db_path=db_path,
            )
            continue

        if not ver_result.evidence_assessments:
            appended_count += 1
            append_verification_event(
                claim_id=ver_result.claim_id,
                claim_text=ver_result.claim_text,
                evidence_id=None,
                evidence_hash=None,
                evidence_version=None,
                retrieval_origin=ev_result.retrieval_origin if ev_result else "None",
                source_name=None,
                source_url=None,
                overall_status=ver_result.overall_status,
                predicted_relationship=None,
                entailment_score=None,
                contradiction_score=None,
                neutral_score=None,
                model_name=ver_result.model_name,
                model_version=ver_result.model_version,
                status_reason=ver_result.status_reason,
                is_duplicate_evidence=False,
                verification_timestamp_utc=ver_result.verification_timestamp_utc,
                db_path=db_path,
            )
            continue

        for item in ver_result.evidence_assessments:
            appended_count += 1
            append_verification_event(
                claim_id=item.claim_id,
                claim_text=item.claim_text,
                evidence_id=item.evidence_id,
                evidence_hash=item.evidence_hash,
                evidence_version=item.evidence_version,
                retrieval_origin=item.retrieval_origin,
                source_name=item.source_name,
                source_url=item.source_url,
                overall_status=ver_result.overall_status,
                predicted_relationship=item.predicted_relationship,
                entailment_score=item.entailment_score,
                contradiction_score=item.contradiction_score,
                neutral_score=item.neutral_score,
                model_name=item.model_name,
                model_version=item.model_version,
                status_reason=ver_result.status_reason,
                is_duplicate_evidence=item.is_duplicate_evidence,
                verification_timestamp_utc=item.verification_timestamp_utc,
                db_path=db_path,
            )

    return appended_count


def get_historical_verifications(
    *,
    claim_id: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """Retrieve append-only historical verification records."""
    return fetch_verification_history(db_path=db_path, claim_id=claim_id, limit=limit)


def get_persisted_evidence(
    *,
    claim_id: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """Retrieve persisted evidence snapshots."""
    return fetch_evidence_snapshots(db_path=db_path, claim_id=claim_id, limit=limit)
