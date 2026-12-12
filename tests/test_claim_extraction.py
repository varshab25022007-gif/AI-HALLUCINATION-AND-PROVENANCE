"""Unit tests for Module 2: Claim Extraction (`modules/claim_extraction.py`)."""

import pytest

from modules.claim_extraction import (
    ClaimExtractionError,
    DEFAULT_UNVERIFIED_STATUS,
    extract_claims,
)
from modules.preprocessing import preprocess_text


def test_extracts_multiple_claims_with_unique_ids_and_unverified_status() -> None:
    raw = (
        "Sure, here is an overview of historical facts.\n\n"
        "The Eiffel Tower was completed in 1889 in Paris. "
        "It was designed by Gustave Eiffel's engineering company.\n\n"
        "In my opinion, it is the best landmark in Europe. "
        "Would you like to know its exact height? "
        "Hope this helps!"
    )
    preprocessed = preprocess_text(raw)
    result = extract_claims(preprocessed)

    assert len(result.claims) == 2
    claim_ids = [c.claim_id for c in result.claims]
    assert len(set(claim_ids)) == 2
    assert all(cid.startswith("CLM-") for cid in claim_ids)
    assert all(c.verification_status == DEFAULT_UNVERIFIED_STATUS for c in result.claims)
    assert result.claims[0].original_sentence == "The Eiffel Tower was completed in 1889 in Paris."

    reasons = {f.exclusion_reason for f in result.filtered_sentences}
    assert "conversational_meta" in reasons
    assert "opinion_or_subjective" in reasons
    assert "question" in reasons


def test_preserves_original_bullet_sentence_while_cleaning_claim_text() -> None:
    raw = "- HTTP was originally developed at CERN by Tim Berners-Lee."
    preprocessed = preprocess_text(raw)
    result = extract_claims(preprocessed)

    assert len(result.claims) == 1
    assert result.claims[0].original_sentence == raw
    assert result.claims[0].claim_text == "HTTP was originally developed at CERN by Tim Berners-Lee."


def test_filters_various_question_and_opinion_forms() -> None:
    raw = (
        "Can you clarify which region you mean? "
        "I think renewable energy is the best investment. "
        "Solar panels convert sunlight into electricity."
    )
    preprocessed = preprocess_text(raw)
    result = extract_claims(preprocessed)

    assert len(result.claims) == 1
    assert result.claims[0].claim_text == "Solar panels convert sunlight into electricity."
    assert len(result.filtered_sentences) == 2


def test_invalid_input_type_raises_claim_extraction_error() -> None:
    with pytest.raises(ClaimExtractionError):
        extract_claims("not preprocessed")  # type: ignore[arg-type]


def test_single_factual_claim_sentence() -> None:
    raw = "Water boils at 100 degrees Celsius at standard atmospheric pressure."
    preprocessed = preprocess_text(raw)
    result = extract_claims(preprocessed)

    assert len(result.claims) == 1
    claim = result.claims[0]
    assert claim.claim_text == raw
    assert claim.original_sentence == raw
    assert claim.source_sentence_id == "S-001"
    assert claim.clause_index == 1


def test_two_factual_clauses_joined_by_and() -> None:
    raw = "The Earth revolves around the Sun and the Moon revolves around the Earth."
    preprocessed = preprocess_text(raw)
    result = extract_claims(preprocessed)

    assert len(result.claims) == 2
    assert result.claims[0].claim_text == "The Earth revolves around the Sun."
    assert result.claims[1].claim_text == "The Moon revolves around the Earth."
    assert result.claims[0].claim_id != result.claims[1].claim_id
    assert all(c.original_sentence == raw for c in result.claims)
    assert all(c.source_sentence_id == "S-001" for c in result.claims)
    assert [c.clause_index for c in result.claims] == [1, 2]


def test_three_independent_factual_clauses() -> None:
    raw = (
        "Mercury is closest to the Sun, Venus is the hottest planet, "
        "and Mars has two moons."
    )
    preprocessed = preprocess_text(raw)
    result = extract_claims(preprocessed)

    assert len(result.claims) == 3
    assert [c.claim_text for c in result.claims] == [
        "Mercury is closest to the Sun.",
        "Venus is the hottest planet.",
        "Mars has two moons.",
    ]
    assert len({c.claim_id for c in result.claims}) == 3
    assert all(c.original_sentence == raw for c in result.claims)
    assert all(c.source_sentence_id == "S-001" for c in result.claims)


def test_compound_subject_is_not_split() -> None:
    raw = "Neil Armstrong and Buzz Aldrin walked on the lunar surface."
    preprocessed = preprocess_text(raw)
    result = extract_claims(preprocessed)

    assert len(result.claims) == 1
    assert result.claims[0].claim_text == raw


def test_compound_predicate_is_not_split() -> None:
    raw = "Marie Curie discovered polonium and won two Nobel Prizes."
    preprocessed = preprocess_text(raw)
    result = extract_claims(preprocessed)

    assert len(result.claims) == 1
    assert result.claims[0].claim_text == raw


def test_abbreviations_and_decimal_numbers_preserved_across_split() -> None:
    raw = (
        "Dr. Smith recorded a temperature of 98.6 degrees Fahrenheit, "
        "and Prof. Lee measured a pressure of 1.01 bar."
    )
    preprocessed = preprocess_text(raw)
    result = extract_claims(preprocessed)

    assert len(result.claims) == 2
    assert result.claims[0].claim_text == "Dr. Smith recorded a temperature of 98.6 degrees Fahrenheit."
    assert result.claims[1].claim_text == "Prof. Lee measured a pressure of 1.01 bar."
    assert all(c.original_sentence == raw for c in result.claims)
