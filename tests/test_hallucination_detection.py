"""Unit tests for Module 4: NLI-Based Claim Verification (`modules/hallucination_detection.py`)."""

from datetime import datetime
import hashlib
from typing import Dict, Tuple

import pytest

from modules.claim_extraction import ExtractedClaim, extract_claims
from modules.evidence_retrieval import (
    EVIDENCE_RETRIEVED_STATUS,
    NO_EVIDENCE_FOUND_MESSAGE,
    BatchEvidenceRetrievalResult,
    ClaimEvidenceResult,
    EvidenceRecord,
)
from modules.hallucination_detection import (
    NLI_CONTRADICTION,
    NLI_ENTAILMENT,
    NLI_NEUTRAL,
    STATUS_CONFLICTING,
    STATUS_CONTRADICTED,
    STATUS_SUPPORTED,
    STATUS_UNVERIFIED,
    BaseNLIBackend,
    HuggingFaceNLIBackend,
    NLIModelUnavailableError,
    NLIPairPrediction,
    NLIVerificationError,
    clear_nli_model_cache,
    verify_claim_against_evidence,
    verify_claim_with_evidence,
    verify_claims_against_evidence,
)
from modules.preprocessing import preprocess_text


class _DeterministicMockNLIBackend(BaseNLIBackend):
    """Deterministic lookup-based NLI backend for offline unit testing."""

    def __init__(
        self,
        predictions_by_evidence_id: Dict[str, Tuple[float, float, float, str]] | None = None,
        predictions_by_pair: Dict[Tuple[str, str], Tuple[float, float, float, str]] | None = None,
        model_name: str = "mock/DeBERTa-v3-base-mnli-fever-anli",
        model_version: str = "mock-rev-1.0",
    ) -> None:
        self._predictions_by_pair = predictions_by_pair or {}
        self._predictions_by_evidence_id = predictions_by_evidence_id or {}
        self._model_name = model_name
        self._model_version = model_version
        self.calls: list[Tuple[str, str]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model_version(self) -> str:
        return self._model_version

    def predict_pair(self, premise: str, hypothesis: str) -> NLIPairPrediction:
        self.calls.append((premise, hypothesis))
        if (premise, hypothesis) in self._predictions_by_pair:
            ent, con, neu, rel = self._predictions_by_pair[(premise, hypothesis)]
        else:
            ent, con, neu, rel = (0.05, 0.05, 0.90, NLI_NEUTRAL)
        return NLIPairPrediction(
            entailment_score=ent,
            contradiction_score=con,
            neutral_score=neu,
            predicted_relationship=rel,
            model_name=self._model_name,
            model_version=self._model_version,
        )


def _make_claim(claim_text: str, claim_id: str = "CLM-001-TEST") -> ExtractedClaim:
    return ExtractedClaim(
        claim_id=claim_id,
        claim_hash=hashlib.sha256(claim_text.strip().lower().encode("utf-8")).hexdigest(),
        claim_text=claim_text,
        original_sentence=claim_text,
        paragraph_index=1,
        sentence_index=1,
        global_sentence_index=1,
        source_sentence_id="S-001",
    )


def _make_evidence_record(
    claim_id: str,
    evidence_id: str,
    evidence_text: str,
    *,
    source_name: str = "Curated Local Source",
    source_reference: str = "data/sample_evidence/test.json",
    evidence_version: str = "1.2.0",
    similarity_score: float = 0.72,
    retrieval_ts: str = "2026-12-12T06:00:00+00:00",
) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=evidence_id,
        claim_id=claim_id,
        evidence_text=evidence_text,
        source_name=source_name,
        source_reference=source_reference,
        retrieval_timestamp_utc=retrieval_ts,
        evidence_version=evidence_version,
        evidence_hash=hashlib.sha256(evidence_text.encode("utf-8")).hexdigest(),
        similarity_score=similarity_score,
        retrieval_method="tfidf_cosine_fallback",
        document_hash="a" * 64,
    )


def _make_claim_evidence_result(
    claim: ExtractedClaim,
    records: list[EvidenceRecord],
) -> ClaimEvidenceResult:
    return ClaimEvidenceResult(
        claim_id=claim.claim_id,
        claim_text=claim.claim_text,
        status=EVIDENCE_RETRIEVED_STATUS if records else NO_EVIDENCE_FOUND_MESSAGE,
        has_evidence=bool(records),
        evidence_records=records,
        retrieval_timestamp_utc="2026-12-12T06:00:00+00:00",
        retrieval_method="tfidf_cosine_fallback",
        corpus_passage_count=12,
    )


def test_entailment_maps_to_supported() -> None:
    claim = _make_claim("Mars has two moons named Phobos and Deimos.", "CLM-001-ENT")
    passage = "Mars has two small natural moons named Phobos and Deimos."
    record = _make_evidence_record(claim.claim_id, "EVD-ASTRO-002", passage)
    ev_result = _make_claim_evidence_result(claim, [record])

    backend = _DeterministicMockNLIBackend(
        predictions_by_pair={(passage, claim.claim_text): (0.94, 0.02, 0.04, NLI_ENTAILMENT)}
    )
    result = verify_claim_with_evidence(claim, ev_result, backend=backend)

    assert result.overall_status == STATUS_SUPPORTED
    assert result.supporting_evidence_ids == ["EVD-ASTRO-002"]
    assert result.contradicting_evidence_ids == []
    assert len(result.evidence_assessments) == 1
    assessment = result.evidence_assessments[0]
    assert assessment.predicted_relationship == NLI_ENTAILMENT
    assert assessment.mapped_status == STATUS_SUPPORTED
    assert assessment.entailment_score == pytest.approx(0.94)


def test_contradiction_maps_to_contradicted() -> None:
    claim = _make_claim("Mars has five moons.", "CLM-001-CON")
    passage = "Mars has two small natural moons named Phobos and Deimos."
    record = _make_evidence_record(claim.claim_id, "EVD-ASTRO-002", passage)
    ev_result = _make_claim_evidence_result(claim, [record])

    backend = _DeterministicMockNLIBackend(
        predictions_by_pair={(passage, claim.claim_text): (0.01, 0.96, 0.03, NLI_CONTRADICTION)}
    )
    result = verify_claim_with_evidence(claim, ev_result, backend=backend)

    assert result.overall_status == STATUS_CONTRADICTED
    assert result.contradicting_evidence_ids == ["EVD-ASTRO-002"]
    assert result.supporting_evidence_ids == []
    assert result.evidence_assessments[0].predicted_relationship == NLI_CONTRADICTION
    assert result.evidence_assessments[0].mapped_status == STATUS_CONTRADICTED
    assert result.evidence_assessments[0].contradiction_score == pytest.approx(0.96)


def test_neutral_and_weak_scores_map_to_unverified() -> None:
    claim = _make_claim("Mars has iron-rich dust.", "CLM-001-NEU")
    passage = "Mars has two small natural moons named Phobos and Deimos."
    record = _make_evidence_record(claim.claim_id, "EVD-ASTRO-002", passage, similarity_score=0.60)
    ev_result = _make_claim_evidence_result(claim, [record])

    backend = _DeterministicMockNLIBackend(
        predictions_by_pair={(passage, claim.claim_text): (0.04, 0.03, 0.93, NLI_NEUTRAL)}
    )
    result = verify_claim_with_evidence(claim, ev_result, backend=backend)

    assert result.overall_status == STATUS_UNVERIFIED
    assert result.neutral_evidence_ids == ["EVD-ASTRO-002"]
    assert result.evidence_assessments[0].predicted_relationship == NLI_NEUTRAL
    assert result.evidence_assessments[0].mapped_status == STATUS_UNVERIFIED

    # Even if Entailment is highest, a score below min_label_score stays Unverified.
    weak_backend = _DeterministicMockNLIBackend(
        predictions_by_pair={(passage, claim.claim_text): (0.42, 0.28, 0.30, NLI_ENTAILMENT)}
    )
    weak_result = verify_claim_with_evidence(
        claim, ev_result, backend=weak_backend, min_label_score=0.50
    )
    assert weak_result.overall_status == STATUS_UNVERIFIED


def test_multiple_evidence_passages_consistent_support() -> None:
    claim = _make_claim("Earth orbits the Sun.", "CLM-001-MUL")
    p1 = "Earth orbits the Sun at an average distance of 149.6 million kilometers."
    p2 = "Planetary observations confirm Earth completes one orbit around the Sun each year."
    r1 = _make_evidence_record(claim.claim_id, "EVD-1", p1, similarity_score=0.82)
    r2 = _make_evidence_record(claim.claim_id, "EVD-2", p2, similarity_score=0.71)
    ev_result = _make_claim_evidence_result(claim, [r1, r2])

    backend = _DeterministicMockNLIBackend(
        predictions_by_pair={
            (p1, claim.claim_text): (0.91, 0.02, 0.07, NLI_ENTAILMENT),
            (p2, claim.claim_text): (0.87, 0.03, 0.10, NLI_ENTAILMENT),
        }
    )
    result = verify_claim_with_evidence(claim, ev_result, backend=backend)

    assert result.overall_status == STATUS_SUPPORTED
    assert result.supporting_evidence_ids == ["EVD-1", "EVD-2"]
    assert len(result.evidence_assessments) == 2


def test_conflicting_evidence_not_resolved_by_similarity_score() -> None:
    claim = _make_claim("Example exoplanet X has two moons.", "CLM-001-CNF")
    p_support = "Survey A reported that Example exoplanet X has two moons."
    p_contra = "Survey B concluded that Example exoplanet X has zero moons."

    # Supporting passage has a MUCH higher similarity score, yet conflict must NOT
    # be hidden by picking the highest similarity score.
    r_support = _make_evidence_record(claim.claim_id, "EVD-SUP-HIGH", p_support, similarity_score=0.95)
    r_contra = _make_evidence_record(claim.claim_id, "EVD-CON-LOW", p_contra, similarity_score=0.42)
    ev_result = _make_claim_evidence_result(claim, [r_support, r_contra])

    backend = _DeterministicMockNLIBackend(
        predictions_by_pair={
            (p_support, claim.claim_text): (0.92, 0.03, 0.05, NLI_ENTAILMENT),
            (p_contra, claim.claim_text): (0.02, 0.93, 0.05, NLI_CONTRADICTION),
        }
    )
    result = verify_claim_with_evidence(claim, ev_result, backend=backend)

    assert result.overall_status == STATUS_CONFLICTING
    assert result.supporting_evidence_ids == ["EVD-SUP-HIGH"]
    assert result.contradicting_evidence_ids == ["EVD-CON-LOW"]
    assert result.conflicting_evidence_ids == ["EVD-SUP-HIGH", "EVD-CON-LOW"]
    assert len(result.evidence_assessments) == 2
    assert result.evidence_assessments[0].predicted_relationship == NLI_ENTAILMENT
    assert result.evidence_assessments[1].predicted_relationship == NLI_CONTRADICTION


def test_duplicate_or_syndicated_passages_not_counted_as_independent_confirmation() -> None:
    claim = _make_claim("Python 3.11 was released in October 2022.", "CLM-001-DUP")
    p_orig = "Python 3.11 was released in October 2022 with faster CPython execution."
    p_mirror = "  Python 3.11 was released in October 2022 with faster CPython execution. "

    r1 = _make_evidence_record(claim.claim_id, "EVD-ORIG", p_orig, source_name="Primary Doc")
    r2 = _make_evidence_record(claim.claim_id, "EVD-MIRROR", p_mirror, source_name="Syndicated Mirror")
    ev_result = _make_claim_evidence_result(claim, [r1, r2])

    backend = _DeterministicMockNLIBackend(
        predictions_by_pair={
            (p_orig, claim.claim_text): (0.95, 0.01, 0.04, NLI_ENTAILMENT),
            (p_mirror, claim.claim_text): (0.95, 0.01, 0.04, NLI_ENTAILMENT),
        }
    )
    # Require 2 independent supporting sources to trigger a conflict/check counting:
    result = verify_claim_with_evidence(claim, ev_result, backend=backend)

    assert result.overall_status == STATUS_SUPPORTED
    assert result.supporting_evidence_ids == ["EVD-ORIG"]
    assert result.duplicate_evidence_ids == ["EVD-MIRROR"]
    assert len(result.evidence_assessments) == 2
    assert result.evidence_assessments[0].is_duplicate_evidence is False
    assert result.evidence_assessments[1].is_duplicate_evidence is True
    assert result.evidence_assessments[1].duplicate_of_evidence_id == "EVD-ORIG"


def test_no_evidence_available_keeps_claim_unverified() -> None:
    claim = _make_claim("Bananas grow on herbaceous plants.", "CLM-001-NONE")
    empty_ev = _make_claim_evidence_result(claim, [])
    backend = _DeterministicMockNLIBackend()

    result = verify_claim_with_evidence(claim, empty_ev, backend=backend)

    assert result.overall_status == STATUS_UNVERIFIED
    assert "No evidence is available" in result.status_reason
    assert result.evidence_assessments == []
    assert backend.calls == []


def test_missing_model_or_load_failure_raises_unavailable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_nli_model_cache()
    backend = HuggingFaceNLIBackend(model_name="nonexistent/invalid-nli-model", local_files_only=True)
    claim = _make_claim("Earth orbits the Sun.", "CLM-001-FAIL")
    ev = _make_claim_evidence_result(
        claim,
        [_make_evidence_record(claim.claim_id, "EVD-1", "Earth orbits the Sun.")],
    )

    with pytest.raises(NLIModelUnavailableError):
        verify_claim_with_evidence(claim, ev, backend=backend)

    # Also ensure an invalid empty model name fails validation cleanly.
    with pytest.raises(NLIVerificationError):
        HuggingFaceNLIBackend(model_name="   ")


def test_preserves_full_provenance_metadata_across_verification() -> None:
    claim = _make_claim("HTTP was developed at CERN.", "CLM-007-PROV")
    passage = "The Hypertext Transfer Protocol (HTTP) was originally developed by Tim Berners-Lee at CERN."
    record = _make_evidence_record(
        claim.claim_id,
        "EVD-COMP-002",
        passage,
        source_name="Curated Local Reference: Computing & Web Standards",
        source_reference="data/sample_evidence/computing_and_web.json",
        evidence_version="1.0.0",
        similarity_score=0.68,
        retrieval_ts="2026-12-12T06:15:00+00:00",
    )
    ev_result = _make_claim_evidence_result(claim, [record])
    backend = _DeterministicMockNLIBackend(
        predictions_by_pair={(passage, claim.claim_text): (0.91, 0.02, 0.07, NLI_ENTAILMENT)}
    )

    result = verify_claim_with_evidence(claim, ev_result, backend=backend)
    item = result.evidence_assessments[0]

    assert item.claim_id == claim.claim_id
    assert item.claim_text == claim.claim_text
    assert item.evidence_id == record.evidence_id
    assert item.evidence_text == record.evidence_text
    assert item.source_name == record.source_name
    assert item.source_reference == record.source_reference
    assert item.retrieval_timestamp_utc == record.retrieval_timestamp_utc
    assert item.evidence_version == record.evidence_version
    assert item.evidence_hash == record.evidence_hash
    assert item.similarity_score == record.similarity_score
    assert item.model_name == backend.model_name
    assert item.model_version == backend.model_version
    parsed_ver_ts = datetime.fromisoformat(item.verification_timestamp_utc)
    assert parsed_ver_ts.tzinfo is not None


def test_independent_verification_of_multiple_claim_ids() -> None:
    raw = (
        "Earth orbits the Sun and Mars has five moons. "
        "Penguins wear purple tuxedos."
    )
    extraction = extract_claims(preprocess_text(raw))
    assert len(extraction.claims) == 3

    c1, c2, c3 = extraction.claims
    p1 = "Earth orbits the Sun at an average distance of approximately 149.6 million kilometers."
    p2 = "Mars has two small natural moons named Phobos and Deimos."

    r1 = _make_evidence_record(c1.claim_id, "EVD-ASTRO-001", p1)
    r2 = _make_evidence_record(c2.claim_id, "EVD-ASTRO-002", p2)

    batch_ev = BatchEvidenceRetrievalResult(
        results=[
            _make_claim_evidence_result(c1, [r1]),
            _make_claim_evidence_result(c2, [r2]),
            _make_claim_evidence_result(c3, []),
        ],
        retrieval_timestamp_utc="2026-12-12T06:20:00+00:00",
        retrieval_method="tfidf_cosine_fallback",
        corpus_passage_count=12,
    )

    backend = _DeterministicMockNLIBackend(
        predictions_by_pair={
            (p1, c1.claim_text): (0.93, 0.02, 0.05, NLI_ENTAILMENT),
            (p2, c2.claim_text): (0.01, 0.95, 0.04, NLI_CONTRADICTION),
        }
    )

    batch_ver = verify_claims_against_evidence(extraction.claims, batch_ev, backend=backend)

    assert batch_ver.total_claims == 3
    assert batch_ver.supported_count == 1
    assert batch_ver.contradicted_count == 1
    assert batch_ver.conflicting_count == 0
    assert batch_ver.unverified_count == 1

    res1 = batch_ver.get_result_for_claim(c1.claim_id)
    res2 = batch_ver.get_result_for_claim(c2.claim_id)
    res3 = batch_ver.get_result_for_claim(c3.claim_id)

    assert res1 is not None and res1.overall_status == STATUS_SUPPORTED
    assert res2 is not None and res2.overall_status == STATUS_CONTRADICTED
    assert res3 is not None and res3.overall_status == STATUS_UNVERIFIED


def test_single_pair_helper_works_with_injected_backend() -> None:
    backend = _DeterministicMockNLIBackend(
        predictions_by_pair={
            ("Water boils at 100 degrees Celsius.", "Water boils at 100 C."): (
                0.89,
                0.03,
                0.08,
                NLI_ENTAILMENT,
            )
        }
    )
    res = verify_claim_against_evidence(
        "Water boils at 100 C.",
        "Water boils at 100 degrees Celsius.",
        backend=backend,
    )
    assert res.label == NLI_ENTAILMENT
    assert res.mapped_status == STATUS_SUPPORTED
    assert res.entailment_score == pytest.approx(0.89)
