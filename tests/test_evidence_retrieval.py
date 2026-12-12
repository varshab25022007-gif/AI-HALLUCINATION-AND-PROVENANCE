"""Unit tests for Module 3: Evidence Retrieval (`modules/evidence_retrieval.py`)."""

from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from modules.claim_extraction import DEFAULT_UNVERIFIED_STATUS, extract_claims
from modules.evidence_retrieval import (
    DEFAULT_MIN_SIMILARITY,
    EVIDENCE_RETRIEVED_STATUS,
    NO_EVIDENCE_FOUND_MESSAGE,
    CorpusPassage,
    EvidenceRetrievalError,
    SentenceTransformerRetriever,
    assess_claim_relevance,
    load_evidence_corpus,
    retrieve_evidence_for_claim,
    retrieve_evidence_for_claims,
)
from modules.preprocessing import preprocess_text


def _make_claim(text: str):
    preprocessed = preprocess_text(text)
    extraction = extract_claims(preprocessed)
    assert len(extraction.claims) >= 1
    return extraction.claims[0]


def test_retrieve_evidence_for_matching_claim() -> None:
    claim = _make_claim("The Eiffel Tower was completed in 1889 in Paris.")
    result = retrieve_evidence_for_claim(claim, top_k=2)

    assert result.has_evidence is True
    assert result.status == EVIDENCE_RETRIEVED_STATUS
    assert len(result.evidence_records) == 1
    top_record = result.evidence_records[0]
    assert top_record.evidence_id == "EVD-LAND-001"
    assert "1889" in top_record.evidence_text
    assert "Paris" in top_record.evidence_text
    assert claim.verification_status == DEFAULT_UNVERIFIED_STATUS


def test_rejects_topically_similar_but_irrelevant_moon_evidence_for_earth_sun_claim() -> None:
    claim_earth_sun = _make_claim("The Earth revolves around the Sun.")
    result_earth_sun = retrieve_evidence_for_claim(claim_earth_sun, top_k=3)

    assert result_earth_sun.has_evidence is True
    retrieved_ids = [rec.evidence_id for rec in result_earth_sun.evidence_records]
    assert "EVD-ASTRO-001" in retrieved_ids
    assert "EVD-ASTRO-005" not in retrieved_ids

    claim_moon_earth = _make_claim("The Moon revolves around the Earth.")
    result_moon_earth = retrieve_evidence_for_claim(claim_moon_earth, top_k=3)

    assert result_moon_earth.has_evidence is True
    moon_ids = [rec.evidence_id for rec in result_moon_earth.evidence_records]
    assert "EVD-ASTRO-005" in moon_ids
    assert "EVD-ASTRO-001" not in moon_ids


def test_rejects_topic_only_overlap_when_focal_entity_missing() -> None:
    claim = _make_claim("Jupiter is the largest planet in the Solar System.")
    result = retrieve_evidence_for_claim(claim)

    assert result.has_evidence is False
    assert result.status == NO_EVIDENCE_FOUND_MESSAGE
    assert result.evidence_records == []


def test_handles_claim_with_no_matching_evidence() -> None:
    claim = _make_claim("Bananas are curved yellow tropical fruits grown on large herbaceous plants.")
    result = retrieve_evidence_for_claim(claim)

    assert result.claim_id == claim.claim_id
    assert result.has_evidence is False
    assert result.status == NO_EVIDENCE_FOUND_MESSAGE
    assert result.evidence_records == []


def test_configurable_min_similarity_threshold_filters_weak_matches() -> None:
    claim = _make_claim("The Earth revolves around the Sun.")

    permissive = retrieve_evidence_for_claim(claim, min_similarity=DEFAULT_MIN_SIMILARITY)
    assert permissive.has_evidence is True
    assert permissive.min_similarity_threshold == DEFAULT_MIN_SIMILARITY

    strict = retrieve_evidence_for_claim(claim, min_similarity=0.95)
    assert strict.has_evidence is False
    assert strict.status == NO_EVIDENCE_FOUND_MESSAGE
    assert strict.evidence_records == []
    assert strict.min_similarity_threshold == 0.95


def test_preserves_original_evidence_text_and_all_provenance_fields() -> None:
    corpus = load_evidence_corpus()
    corpus_by_id = {p.evidence_id: p for p in corpus}

    claim = _make_claim("Python 3.11 was released in October 2022.")
    result = retrieve_evidence_for_claim(claim, corpus=corpus)

    assert result.has_evidence is True
    assert len(result.evidence_records) == 1
    record = result.evidence_records[0]
    original = corpus_by_id[record.evidence_id]

    assert record.evidence_id == original.evidence_id
    assert record.claim_id == claim.claim_id
    assert record.evidence_text == original.evidence_text
    assert record.source_name == original.source_name
    assert record.source_reference == original.source_reference
    assert record.evidence_version == original.evidence_version
    assert record.evidence_hash == hashlib.sha256(original.evidence_text.encode("utf-8")).hexdigest()
    assert len(record.evidence_hash) == 64
    assert len(record.document_hash) == 64
    assert 0.0 <= record.similarity_score <= 1.0

    parsed_ts = datetime.fromisoformat(record.retrieval_timestamp_utc)
    assert parsed_ts.tzinfo is not None


def test_preserves_evidence_versions_from_corpus(tmp_path: Path) -> None:
    custom_doc = {
        "source_name": "Curated Local Test Source",
        "source_reference": "data/sample_evidence/custom_versioned.json",
        "evidence_version": "2.4.1",
        "last_updated": "2026-12-12",
        "passages": [
            {
                "evidence_id": "EVD-VER-001",
                "evidence_text": "Neptune is the eighth planet from the Sun in the Solar System.",
            },
            {
                "evidence_id": "EVD-VER-002",
                "evidence_text": "Uranus rotates on its side with an axial tilt near 98 degrees.",
                "evidence_version": "3.0.0-rc1",
            },
        ],
    }
    (tmp_path / "custom_versioned.json").write_text(json.dumps(custom_doc), encoding="utf-8")

    corpus = load_evidence_corpus(tmp_path)
    assert len(corpus) == 2

    claim = _make_claim("Neptune is the eighth planet from the Sun.")
    result = retrieve_evidence_for_claim(claim, corpus=corpus)

    assert result.has_evidence is True
    assert result.evidence_records[0].evidence_id == "EVD-VER-001"
    assert result.evidence_records[0].evidence_version == "2.4.1"

    claim_two = _make_claim("Uranus has an axial tilt near 98 degrees.")
    result_two = retrieve_evidence_for_claim(claim_two, corpus=corpus)
    assert result_two.has_evidence is True
    assert result_two.evidence_records[0].evidence_id == "EVD-VER-002"
    assert result_two.evidence_records[0].evidence_version == "3.0.0-rc1"


def test_separate_independent_retrieval_for_multiple_claims() -> None:
    raw = (
        "The Earth revolves around the Sun and the Moon revolves around the Earth. "
        "Penguins wear tiny purple tuxedos on Tuesday evenings."
    )
    preprocessed = preprocess_text(raw)
    extraction = extract_claims(preprocessed)
    assert len(extraction.claims) == 3

    batch = retrieve_evidence_for_claims(extraction.claims, top_k=3)

    assert batch.total_claims == 3
    assert batch.claims_with_evidence == 2
    assert batch.claims_without_evidence == 1

    res_earth_sun = batch.get_result_for_claim(extraction.claims[0].claim_id)
    res_moon_earth = batch.get_result_for_claim(extraction.claims[1].claim_id)
    res_unrelated = batch.get_result_for_claim(extraction.claims[2].claim_id)

    assert res_earth_sun is not None and res_earth_sun.has_evidence is True
    assert [r.evidence_id for r in res_earth_sun.evidence_records] == ["EVD-ASTRO-001"]
    assert all(r.claim_id == extraction.claims[0].claim_id for r in res_earth_sun.evidence_records)

    assert res_moon_earth is not None and res_moon_earth.has_evidence is True
    assert [r.evidence_id for r in res_moon_earth.evidence_records] == ["EVD-ASTRO-005"]
    assert all(r.claim_id == extraction.claims[1].claim_id for r in res_moon_earth.evidence_records)

    assert res_unrelated is not None and res_unrelated.has_evidence is False
    assert res_unrelated.status == NO_EVIDENCE_FOUND_MESSAGE
    assert res_unrelated.evidence_records == []

    # Claims remain Unverified until Module 4.
    assert all(c.verification_status == DEFAULT_UNVERIFIED_STATUS for c in extraction.claims)


def test_modular_sentence_transformer_retriever_rejects_topic_only_match() -> None:
    """Verify relevance filtering blocks topic-only matches even on dense embeddings."""

    class _StubSentenceTransformer:
        def encode(self, texts, convert_to_numpy: bool = True):
            vectors = []
            for text in texts:
                lower = text.lower()
                if "earth" in lower and "sun" in lower:
                    vectors.append([0.85, 0.50, 0.0])
                elif "moon" in lower and "earth" in lower:
                    # Artificially close in topic space to test anchor gating.
                    vectors.append([0.80, 0.60, 0.0])
                else:
                    vectors.append([0.0, 0.0, 1.0])
            return np.asarray(vectors, dtype=np.float32)

    corpus = [
        CorpusPassage(
            evidence_id="EVD-STUB-MOON",
            evidence_text="The Moon revolves around the Earth in an elliptical orbit.",
            source_name="Stub Source",
            source_reference="local://stub/moon",
            evidence_version="1.0.0",
            evidence_hash=hashlib.sha256(
                b"The Moon revolves around the Earth in an elliptical orbit."
            ).hexdigest(),
            document_hash="0" * 64,
        ),
        CorpusPassage(
            evidence_id="EVD-STUB-SUN",
            evidence_text="Earth orbits the Sun at an average distance of 149.6 million km.",
            source_name="Stub Source",
            source_reference="local://stub/sun",
            evidence_version="1.0.0",
            evidence_hash=hashlib.sha256(
                b"Earth orbits the Sun at an average distance of 149.6 million km."
            ).hexdigest(),
            document_hash="0" * 64,
        ),
    ]

    retriever = SentenceTransformerRetriever(model=_StubSentenceTransformer())
    claim = _make_claim("The Earth revolves around the Sun.")
    result = retrieve_evidence_for_claim(claim, corpus=corpus, retriever=retriever, top_k=2)

    assert result.retrieval_method == "sentence_transformers"
    assert result.has_evidence is True
    assert [r.evidence_id for r in result.evidence_records] == ["EVD-STUB-SUN"]


def test_assess_claim_relevance_reports_rejection_reason() -> None:
    assessment = assess_claim_relevance(
        "The Earth revolves around the Sun.",
        "The Moon revolves around the Earth in an elliptical orbit.",
        base_similarity=0.75,
    )
    assert assessment.is_relevant is False
    assert assessment.anchor_coverage == pytest.approx(0.5)
    assert assessment.rejection_reason is not None


def test_invalid_inputs_and_thresholds_raise_evidence_retrieval_error() -> None:
    with pytest.raises(EvidenceRetrievalError):
        retrieve_evidence_for_claim("   ")
    with pytest.raises(EvidenceRetrievalError):
        retrieve_evidence_for_claim("Earth orbits the Sun.", top_k=0)
    with pytest.raises(EvidenceRetrievalError):
        retrieve_evidence_for_claim("Earth orbits the Sun.", min_similarity=1.5)
    with pytest.raises(EvidenceRetrievalError):
        retrieve_evidence_for_claim("Earth orbits the Sun.", min_similarity=-0.1)
    with pytest.raises(EvidenceRetrievalError):
        load_evidence_corpus(Path("nonexistent_directory_for_test"))
