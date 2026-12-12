"""
Module 4: NLI-Based Claim Verification Engine (`hallucination_detection.py`) — Milestone 4

Evaluates each extracted atomic claim against its retrieved evidence passages
using a pretrained Natural Language Inference (NLI) model (default:
`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`).

Design Principles:
- Strict separation from Module 3 similarity scores: retrieval similarity is NOT
  treated as verification confidence.
- Three-way NLI classification per claim-evidence pair:
  - `Entailment`    -> `Supported`
  - `Contradiction` -> `Contradicted`
  - `Neutral`       -> `Unverified`
- Conflict-aware claim aggregation (`Conflicting` when independent retrieved
  passages both support and contradict the claim), without breaking ties by
  similarity score and without double-counting duplicate/syndicated passages.
- Modular backend (`BaseNLIBackend`) with thread-safe model caching.
- Honest unavailability handling: if `transformers`/`torch` are missing or the
  pretrained model cannot be loaded, raises `NLIModelUnavailableError` instead
  of silently falling back to keyword heuristics or fabricating results.
- NLI scores represent premise-hypothesis label probabilities relative to the
  retrieved passage, NOT the real-world probability that a claim is true.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from modules.claim_extraction import ExtractedClaim
from modules.evidence_retrieval import (
    ORIGIN_LOCAL,
    BatchEvidenceRetrievalResult,
    ClaimEvidenceResult,
    EvidenceRecord,
)
from modules.source_analysis import detect_syndicated_or_duplicate_sources


class NLIVerificationError(ValueError):
    """Raised when NLI verification receives invalid input or configuration."""


class NLIModelUnavailableError(RuntimeError):
    """Raised when the configured pretrained NLI model cannot be loaded."""


DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
DEFAULT_MIN_NLI_SCORE = 0.50

NLI_ENTAILMENT = "Entailment"
NLI_CONTRADICTION = "Contradiction"
NLI_NEUTRAL = "Neutral"

STATUS_SUPPORTED = "Supported"
STATUS_CONTRADICTED = "Contradicted"
STATUS_UNVERIFIED = "Unverified"
STATUS_CONFLICTING = "Conflicting"

RELATIONSHIP_TO_STATUS: Dict[str, str] = {
    NLI_ENTAILMENT: STATUS_SUPPORTED,
    NLI_CONTRADICTION: STATUS_CONTRADICTED,
    NLI_NEUTRAL: STATUS_UNVERIFIED,
}

_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: Dict[Tuple[str, Optional[str], bool], Tuple[Any, Any, str]] = {}


def _utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as ISO-8601."""
    return datetime.now(timezone.utc).isoformat()


def _normalize_passage_text(text: str) -> str:
    """Normalize whitespace and casing for duplicate/syndicated passage checks."""
    return re.sub(r"\s+", " ", text.strip().lower())


def clear_nli_model_cache() -> None:
    """Clear the cached Hugging Face NLI tokenizer/model instances."""
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE.clear()


@dataclass(frozen=True)
class NLIPairPrediction:
    """Raw NLI probability distribution for a single (premise, hypothesis) pair."""

    entailment_score: float
    contradiction_score: float
    neutral_score: float
    predicted_relationship: str
    model_name: str
    model_version: str


@dataclass(frozen=True)
class EvidenceNLIAssessment:
    """
    Evidence-level NLI classification preserving full claim and evidence provenance.
    """

    claim_id: str
    claim_text: str
    evidence_id: str
    evidence_text: str
    source_name: str
    source_reference: str
    retrieval_timestamp_utc: str
    evidence_version: str
    evidence_hash: str
    similarity_score: float
    entailment_score: float
    contradiction_score: float
    neutral_score: float
    predicted_relationship: str
    mapped_status: str
    model_name: str
    model_version: str
    verification_timestamp_utc: str
    document_hash: str = ""
    retrieval_origin: str = ORIGIN_LOCAL
    source_url: Optional[str] = None
    publication_date: Optional[str] = None
    credibility_score: float = 0.85
    freshness_score: float = 0.50
    quality_score: float = 0.0
    is_duplicate_evidence: bool = False
    duplicate_of_evidence_id: Optional[str] = None


@dataclass(frozen=True)
class ClaimVerificationResult:
    """Aggregated NLI verification outcome for a single Claim ID."""

    claim_id: str
    claim_text: str
    overall_status: str
    status_reason: str
    evidence_assessments: List[EvidenceNLIAssessment] = field(default_factory=list)
    supporting_evidence_ids: List[str] = field(default_factory=list)
    contradicting_evidence_ids: List[str] = field(default_factory=list)
    neutral_evidence_ids: List[str] = field(default_factory=list)
    conflicting_evidence_ids: List[str] = field(default_factory=list)
    duplicate_evidence_ids: List[str] = field(default_factory=list)
    model_name: str = ""
    model_version: str = ""
    verification_timestamp_utc: str = ""


@dataclass(frozen=True)
class BatchVerificationResult:
    """Aggregated NLI verification output across multiple Claim IDs."""

    results: List[ClaimVerificationResult] = field(default_factory=list)
    model_name: str = ""
    model_version: str = ""
    verification_timestamp_utc: str = ""
    min_label_score: float = DEFAULT_MIN_NLI_SCORE

    @property
    def total_claims(self) -> int:
        return len(self.results)

    @property
    def supported_count(self) -> int:
        return sum(1 for r in self.results if r.overall_status == STATUS_SUPPORTED)

    @property
    def contradicted_count(self) -> int:
        return sum(1 for r in self.results if r.overall_status == STATUS_CONTRADICTED)

    @property
    def conflicting_count(self) -> int:
        return sum(1 for r in self.results if r.overall_status == STATUS_CONFLICTING)

    @property
    def unverified_count(self) -> int:
        return sum(1 for r in self.results if r.overall_status == STATUS_UNVERIFIED)

    @property
    def results_by_claim_id(self) -> Dict[str, ClaimVerificationResult]:
        return {r.claim_id: r for r in self.results}

    def get_result_for_claim(self, claim_id: str) -> Optional[ClaimVerificationResult]:
        """Return the ClaimVerificationResult for a given Claim ID, if present."""
        return self.results_by_claim_id.get(claim_id)


@dataclass(frozen=True)
class NLIResult:
    """Single-pair NLI classification result for direct claim-evidence checks."""

    claim_id: str
    evidence_id: str
    label: str
    mapped_status: str
    entailment_score: float
    contradiction_score: float
    neutral_score: float
    model_name: str
    model_version: str
    verification_timestamp_utc: str


def _canonical_nli_label(raw_label: str) -> Optional[str]:
    """Map Hugging Face config label strings to canonical NLI labels."""
    normalized = raw_label.strip().lower()
    if "entail" in normalized:
        return NLI_ENTAILMENT
    if "contradict" in normalized:
        return NLI_CONTRADICTION
    if "neutral" in normalized:
        return NLI_NEUTRAL
    return None


def _select_predicted_relationship(
    entailment_score: float,
    contradiction_score: float,
    neutral_score: float,
) -> str:
    """Return the canonical NLI relationship with the highest probability."""
    scores = [
        (NLI_ENTAILMENT, entailment_score),
        (NLI_CONTRADICTION, contradiction_score),
        (NLI_NEUTRAL, neutral_score),
    ]
    scores.sort(key=lambda pair: pair[1], reverse=True)
    return scores[0][0]


class BaseNLIBackend(ABC):
    """Abstract modular interface for pretrained NLI inference backends."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the configured NLI model."""

    @property
    @abstractmethod
    def model_version(self) -> str:
        """Version or commit revision of the loaded NLI model."""

    @abstractmethod
    def predict_pair(self, premise: str, hypothesis: str) -> NLIPairPrediction:
        """
        Evaluate whether `premise` (evidence) entails, contradicts, or is
        neutral with respect to `hypothesis` (claim).
        """


class HuggingFaceNLIBackend(BaseNLIBackend):
    """
    Pretrained Hugging Face Transformers NLI classifier with process-level caching.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        revision: Optional[str] = None,
        local_files_only: bool = False,
        max_length: int = 512,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise NLIVerificationError("NLI model_name must be a non-empty string.")
        self._model_name = model_name.strip()
        self._revision = revision
        self._local_files_only = local_files_only
        self._max_length = max_length
        self._resolved_version: Optional[str] = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model_version(self) -> str:
        if self._resolved_version is not None:
            return self._resolved_version
        _, _, version = self._load_cached_model()
        return version

    def _load_cached_model(self) -> Tuple[Any, Any, str]:
        cache_key = (self._model_name, self._revision, self._local_files_only)
        with _MODEL_CACHE_LOCK:
            if cache_key in _MODEL_CACHE:
                tokenizer, model, version = _MODEL_CACHE[cache_key]
                self._resolved_version = version
                return tokenizer, model, version

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise NLIModelUnavailableError(
                "Pretrained NLI verification requires 'transformers', 'torch', and "
                "'sentencepiece' (for DeBERTa-v3 tokenizers), which are not installed "
                "in the active Python environment."
            ) from exc

        load_kwargs: Dict[str, Any] = {"local_files_only": self._local_files_only}
        if self._revision:
            load_kwargs["revision"] = self._revision

        try:
            tokenizer = AutoTokenizer.from_pretrained(self._model_name, **load_kwargs)
            model = AutoModelForSequenceClassification.from_pretrained(
                self._model_name, **load_kwargs
            )
            model.eval()
        except Exception as exc:
            raise NLIModelUnavailableError(
                f"Failed to load pretrained NLI model '{self._model_name}': {exc}"
            ) from exc

        commit_hash = getattr(model.config, "_commit_hash", None)
        version = str(
            commit_hash
            or self._revision
            or f"transformers-{getattr(__import__('transformers'), '__version__', 'unknown')}"
        )

        # Ensure torch is imported and usable; also move to GPU if available.
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)

        with _MODEL_CACHE_LOCK:
            _MODEL_CACHE[cache_key] = (tokenizer, model, version)
            self._resolved_version = version

        return tokenizer, model, version

    def ensure_loaded(self) -> None:
        """Eagerly load and cache the tokenizer and model."""
        self._load_cached_model()

    def predict_pair(self, premise: str, hypothesis: str) -> NLIPairPrediction:
        if not premise.strip() or not hypothesis.strip():
            raise NLIVerificationError("Both premise (evidence) and hypothesis (claim) must be non-empty.")

        tokenizer, model, version = self._load_cached_model()
        import torch
        id2label = getattr(model.config, "id2label", None) or {}

        label_indices: Dict[str, int] = {}
        for raw_idx, raw_name in id2label.items():
            idx = int(raw_idx)
            canonical = _canonical_nli_label(str(raw_name))
            if canonical is not None:
                label_indices[canonical] = idx

        if set(label_indices.keys()) != {NLI_ENTAILMENT, NLI_CONTRADICTION, NLI_NEUTRAL}:
            raise NLIModelUnavailableError(
                f"Model '{self._model_name}' id2label {id2label!r} does not map cleanly "
                "to Entailment, Contradiction, and Neutral."
            )

        inputs = tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=self._max_length,
            return_tensors="pt",
        )
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0].detach().cpu().tolist()

        entail_score = round(float(probs[label_indices[NLI_ENTAILMENT]]), 6)
        contra_score = round(float(probs[label_indices[NLI_CONTRADICTION]]), 6)
        neutral_score = round(float(probs[label_indices[NLI_NEUTRAL]]), 6)
        predicted = _select_predicted_relationship(entail_score, contra_score, neutral_score)

        return NLIPairPrediction(
            entailment_score=entail_score,
            contradiction_score=contra_score,
            neutral_score=neutral_score,
            predicted_relationship=predicted,
            model_name=self._model_name,
            model_version=version,
        )


def create_nli_backend(
    model_name: str = DEFAULT_NLI_MODEL,
    *,
    revision: Optional[str] = None,
    local_files_only: bool = False,
    eager_load: bool = True,
) -> HuggingFaceNLIBackend:
    """
    Create and optionally load/cache a pretrained Hugging Face NLI backend.
    """
    backend = HuggingFaceNLIBackend(
        model_name=model_name,
        revision=revision,
        local_files_only=local_files_only,
    )
    if eager_load:
        backend.ensure_loaded()
    return backend


def _validate_nli_thresholds(
    min_label_score: float,
    min_conflict_support: int,
    min_conflict_contradict: int,
) -> None:
    if not (0.0 <= min_label_score <= 1.0):
        raise NLIVerificationError("min_label_score must be between 0.0 and 1.0.")
    if min_conflict_support < 1 or min_conflict_contradict < 1:
        raise NLIVerificationError(
            "min_conflict_support and min_conflict_contradict must be at least 1."
        )


def _detect_duplicate_evidence(
    records: Sequence[EvidenceRecord],
) -> Dict[str, Optional[str]]:
    """
    Identify duplicate or syndicated passages within a claim's retrieved evidence
    using content hash, normalized text, and shingle Jaccard similarity.
    """
    return detect_syndicated_or_duplicate_sources(records)


def verify_claim_with_evidence(
    claim: ExtractedClaim,
    evidence_result: Optional[ClaimEvidenceResult],
    *,
    backend: Optional[BaseNLIBackend] = None,
    model_name: str = DEFAULT_NLI_MODEL,
    min_label_score: float = DEFAULT_MIN_NLI_SCORE,
    min_conflict_support: int = 1,
    min_conflict_contradict: int = 1,
    local_files_only: bool = False,
) -> ClaimVerificationResult:
    """
    Evaluate a single ExtractedClaim against its retrieved evidence passages.

    - If no evidence is retrieved, keeps the claim `Unverified` with an explicit
      explanation (and still checks/records backend availability if passed).
    - Evaluates the complete `claim.claim_text` against each `EvidenceRecord`.
    - Deduplicates identical/syndicated evidence passages before counting
      independent confirmations or conflicts.
    """
    if not isinstance(claim, ExtractedClaim):
        raise NLIVerificationError("claim must be an ExtractedClaim instance.")
    _validate_nli_thresholds(min_label_score, min_conflict_support, min_conflict_contradict)

    if evidence_result is not None and evidence_result.claim_id != claim.claim_id:
        raise NLIVerificationError(
            f"Claim ID mismatch: claim '{claim.claim_id}' vs evidence '{evidence_result.claim_id}'."
        )

    active_backend = (
        backend
        if backend is not None
        else create_nli_backend(model_name=model_name, local_files_only=local_files_only, eager_load=True)
    )
    verified_at = _utc_now_iso()

    if evidence_result is None or not evidence_result.has_evidence or not evidence_result.evidence_records:
        return ClaimVerificationResult(
            claim_id=claim.claim_id,
            claim_text=claim.claim_text,
            overall_status=STATUS_UNVERIFIED,
            status_reason="No evidence is available for this claim.",
            evidence_assessments=[],
            model_name=active_backend.model_name,
            model_version=active_backend.model_version,
            verification_timestamp_utc=verified_at,
        )

    duplicate_map = _detect_duplicate_evidence(evidence_result.evidence_records)
    assessments: List[EvidenceNLIAssessment] = []

    supporting_ids: List[str] = []
    contradicting_ids: List[str] = []
    neutral_ids: List[str] = []
    duplicate_ids: List[str] = []

    for rec in evidence_result.evidence_records:
        if rec.claim_id != claim.claim_id:
            raise NLIVerificationError(
                f"EvidenceRecord '{rec.evidence_id}' is linked to '{rec.claim_id}', "
                f"expected '{claim.claim_id}'."
            )

        prediction = active_backend.predict_pair(
            premise=rec.evidence_text,
            hypothesis=claim.claim_text,
        )
        mapped_status = RELATIONSHIP_TO_STATUS.get(
            prediction.predicted_relationship, STATUS_UNVERIFIED
        )

        dup_of = duplicate_map.get(rec.evidence_id)
        is_duplicate = dup_of is not None
        if is_duplicate:
            duplicate_ids.append(rec.evidence_id)

        assessments.append(
            EvidenceNLIAssessment(
                claim_id=claim.claim_id,
                claim_text=claim.claim_text,
                evidence_id=rec.evidence_id,
                evidence_text=rec.evidence_text,
                source_name=rec.source_name,
                source_reference=rec.source_reference,
                retrieval_timestamp_utc=rec.retrieval_timestamp_utc,
                evidence_version=rec.evidence_version,
                evidence_hash=rec.evidence_hash,
                similarity_score=rec.similarity_score,
                entailment_score=prediction.entailment_score,
                contradiction_score=prediction.contradiction_score,
                neutral_score=prediction.neutral_score,
                predicted_relationship=prediction.predicted_relationship,
                mapped_status=mapped_status,
                model_name=prediction.model_name,
                model_version=prediction.model_version,
                verification_timestamp_utc=verified_at,
                document_hash=rec.document_hash,
                retrieval_origin=rec.retrieval_origin,
                source_url=rec.source_url,
                publication_date=rec.publication_date,
                credibility_score=rec.credibility_score,
                freshness_score=rec.freshness_score,
                quality_score=rec.quality_score,
                is_duplicate_evidence=is_duplicate,
                duplicate_of_evidence_id=dup_of,
            )
        )

        if is_duplicate:
            # Do not count duplicate or syndicated passages as independent confirmation.
            continue

        if (
            prediction.predicted_relationship == NLI_ENTAILMENT
            and prediction.entailment_score >= min_label_score
        ):
            supporting_ids.append(rec.evidence_id)
        elif (
            prediction.predicted_relationship == NLI_CONTRADICTION
            and prediction.contradiction_score >= min_label_score
        ):
            contradicting_ids.append(rec.evidence_id)
        else:
            neutral_ids.append(rec.evidence_id)

    has_conflict = (
        len(supporting_ids) >= min_conflict_support
        and len(contradicting_ids) >= min_conflict_contradict
    )

    if has_conflict:
        overall_status = STATUS_CONFLICTING
        conflicting_ids = supporting_ids + contradicting_ids
        status_reason = (
            f"Conflicting NLI evidence detected across independent passages: "
            f"supporting={supporting_ids}, contradicting={contradicting_ids}."
        )
    elif supporting_ids and not contradicting_ids:
        overall_status = STATUS_SUPPORTED
        conflicting_ids = []
        status_reason = (
            f"Supported by {len(supporting_ids)} independent evidence passage(s): "
            f"{supporting_ids}."
        )
    elif contradicting_ids and not supporting_ids:
        overall_status = STATUS_CONTRADICTED
        conflicting_ids = []
        status_reason = (
            f"Contradicted by {len(contradicting_ids)} independent evidence passage(s): "
            f"{contradicting_ids}."
        )
    else:
        overall_status = STATUS_UNVERIFIED
        conflicting_ids = []
        status_reason = (
            "Retrieved evidence is neutral or below the NLI decision threshold; "
            "claim remains Unverified."
        )

    if duplicate_ids:
        status_reason += (
            f" Duplicate/syndicated passages excluded from independent counting: {duplicate_ids}."
        )

    return ClaimVerificationResult(
        claim_id=claim.claim_id,
        claim_text=claim.claim_text,
        overall_status=overall_status,
        status_reason=status_reason,
        evidence_assessments=assessments,
        supporting_evidence_ids=supporting_ids,
        contradicting_evidence_ids=contradicting_ids,
        neutral_evidence_ids=neutral_ids,
        conflicting_evidence_ids=conflicting_ids,
        duplicate_evidence_ids=duplicate_ids,
        model_name=active_backend.model_name,
        model_version=active_backend.model_version,
        verification_timestamp_utc=verified_at,
    )


def verify_claims_against_evidence(
    claims: Sequence[ExtractedClaim],
    evidence_batch: BatchEvidenceRetrievalResult,
    *,
    backend: Optional[BaseNLIBackend] = None,
    model_name: str = DEFAULT_NLI_MODEL,
    min_label_score: float = DEFAULT_MIN_NLI_SCORE,
    min_conflict_support: int = 1,
    min_conflict_contradict: int = 1,
    local_files_only: bool = False,
) -> BatchVerificationResult:
    """
    Independently verify every Claim ID in `claims` against its corresponding
    retrieved evidence in `evidence_batch`.
    """
    if not isinstance(evidence_batch, BatchEvidenceRetrievalResult):
        raise NLIVerificationError("evidence_batch must be a BatchEvidenceRetrievalResult instance.")
    _validate_nli_thresholds(min_label_score, min_conflict_support, min_conflict_contradict)

    active_backend = (
        backend
        if backend is not None
        else create_nli_backend(model_name=model_name, local_files_only=local_files_only, eager_load=True)
    )
    batch_ts = _utc_now_iso()

    results: List[ClaimVerificationResult] = []
    for claim in claims:
        if not isinstance(claim, ExtractedClaim):
            raise NLIVerificationError("All items in 'claims' must be ExtractedClaim instances.")
        evidence_result = evidence_batch.get_result_for_claim(claim.claim_id)
        results.append(
            verify_claim_with_evidence(
                claim,
                evidence_result,
                backend=active_backend,
                min_label_score=min_label_score,
                min_conflict_support=min_conflict_support,
                min_conflict_contradict=min_conflict_contradict,
            )
        )

    return BatchVerificationResult(
        results=results,
        model_name=active_backend.model_name,
        model_version=active_backend.model_version,
        verification_timestamp_utc=batch_ts,
        min_label_score=min_label_score,
    )


def verify_claim_against_evidence(
    claim_text: str,
    evidence_passage: str,
    *,
    claim_id: str = "CLM-ADHOC",
    evidence_id: str = "EVD-ADHOC",
    backend: Optional[BaseNLIBackend] = None,
    model_name: str = DEFAULT_NLI_MODEL,
    local_files_only: bool = False,
) -> NLIResult:
    """
    Evaluate a single claim string against a single evidence passage string.
    """
    if not isinstance(claim_text, str) or not claim_text.strip():
        raise NLIVerificationError("claim_text must be a non-empty string.")
    if not isinstance(evidence_passage, str) or not evidence_passage.strip():
        raise NLIVerificationError("evidence_passage must be a non-empty string.")

    active_backend = (
        backend
        if backend is not None
        else create_nli_backend(model_name=model_name, local_files_only=local_files_only, eager_load=True)
    )
    prediction = active_backend.predict_pair(
        premise=evidence_passage.strip(),
        hypothesis=claim_text.strip(),
    )
    mapped = RELATIONSHIP_TO_STATUS.get(prediction.predicted_relationship, STATUS_UNVERIFIED)
    return NLIResult(
        claim_id=claim_id,
        evidence_id=evidence_id,
        label=prediction.predicted_relationship,
        mapped_status=mapped,
        entailment_score=prediction.entailment_score,
        contradiction_score=prediction.contradiction_score,
        neutral_score=prediction.neutral_score,
        model_name=prediction.model_name,
        model_version=prediction.model_version,
        verification_timestamp_utc=_utc_now_iso(),
    )
