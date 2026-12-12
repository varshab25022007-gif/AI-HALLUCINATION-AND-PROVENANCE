"""Unit tests for Module 1: Input Processing (`modules/preprocessing.py`)."""

import pytest

from modules.preprocessing import (
    PreprocessingError,
    _regex_split_sentences,
    clean_text,
    preprocess_text,
)


def test_empty_or_whitespace_input_raises_error() -> None:
    with pytest.raises(PreprocessingError):
        preprocess_text("")
    with pytest.raises(PreprocessingError):
        preprocess_text("   \n\t  ")


def test_non_string_input_raises_error() -> None:
    with pytest.raises(PreprocessingError):
        preprocess_text(None)  # type: ignore[arg-type]


def test_preserves_original_text_and_splits_multi_paragraph() -> None:
    raw = (
        "Dr. Smith works at NASA in the U.S. since 2015.\u200b "
        "Mars has two moons.\n\n"
        "Water boils at 100.0 degrees Celsius at standard pressure. "
        "It is essential for known life."
    )
    result = preprocess_text(raw, source_platform="ChatGPT")

    assert result.original_text == raw
    assert result.source_platform == "ChatGPT"
    assert len(result.input_hash) == 64
    assert len(result.paragraphs) == 2
    assert len(result.sentences) == 4
    assert "\u200b" not in result.cleaned_text

    assert result.sentences[0].paragraph_index == 1
    assert result.sentences[0].sentence_index == 1
    assert result.sentences[2].paragraph_index == 2
    assert result.sentences[2].sentence_index == 1


def test_regex_splitter_respects_abbreviations_and_decimals() -> None:
    paragraph = (
        "Dr. Ada Lovelace studied computing, e.g. analytical engines, in the U.K. during the 1840s. "
        "Python 3.11 improved speed by 1.25x on average. "
        'She wrote, "That engine could compose music." Next sentence follows.'
    )
    sentences = _regex_split_sentences(paragraph)
    assert len(sentences) == 4
    assert sentences[0].startswith("Dr. Ada Lovelace")
    assert "3.11" in sentences[1]
    assert sentences[2].endswith('"')


def test_bullet_items_are_preserved_and_cleaned() -> None:
    raw = (
        "- Earth is the third planet from the Sun.\n"
        "- Mercury is the closest planet to the Sun."
    )
    result = preprocess_text(raw)

    assert len(result.paragraphs) == 2
    assert len(result.sentences) == 2
    assert result.sentences[0].original_sentence.startswith("- Earth")
    assert result.sentences[0].cleaned_sentence == "Earth is the third planet from the Sun."


def test_clean_text_normalizes_smart_quotes() -> None:
    cleaned = clean_text("\u201cHello,\u201d she said \u2014 it\u2019s working.")
    assert cleaned == '"Hello," she said - it\'s working.'
