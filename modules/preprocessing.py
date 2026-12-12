"""
Module 1: Input Processing (`preprocessing.py`)

Responsible for accepting raw AI-generated text, validating it, normalizing
formatting noise without losing semantic meaning, splitting multi-paragraph
responses into structured paragraphs and sentences, and preserving the exact
original input alongside a SHA-256 input hash for end-to-end traceability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import re
import unicodedata
from typing import List, Tuple


class PreprocessingError(ValueError):
    """Raised when raw input text fails validation or cannot be processed."""


# Zero-width and invisible formatting characters commonly introduced when
# copying text from web chat interfaces.
_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\x00-\x08\x0b\x0c\x0e-\x1f]")

# Common abbreviations that should not trigger sentence boundaries on their
# trailing period in the deterministic fallback splitter.
_ABBREVIATIONS = (
    "Dr.",
    "Mr.",
    "Mrs.",
    "Ms.",
    "Prof.",
    "Sr.",
    "Jr.",
    "St.",
    "vs.",
    "etc.",
    "e.g.",
    "i.e.",
    "Fig.",
    "Eq.",
    "No.",
    "Vol.",
    "Inc.",
    "Ltd.",
    "Corp.",
    "U.S.",
    "U.K.",
    "U.N.",
    "a.m.",
    "p.m.",
)


@dataclass(frozen=True)
class SentenceRecord:
    """Represents a single segmented sentence with structural provenance."""

    sentence_id: str
    paragraph_index: int
    sentence_index: int
    global_index: int
    original_sentence: str
    cleaned_sentence: str


@dataclass(frozen=True)
class PreprocessedInput:
    """Structured output produced by Module 1 for downstream claim extraction."""

    input_hash: str
    original_text: str
    cleaned_text: str
    paragraphs: List[str] = field(default_factory=list)
    sentences: List[SentenceRecord] = field(default_factory=list)
    tokenizer_backend: str = "regex_fallback"
    source_platform: str = "Unspecified"
    created_at_utc: str = ""


def compute_sha256(text: str) -> str:
    """Return the lowercase SHA-256 hex digest for a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_raw_text(raw_text: str) -> None:
    """Validate that input text is a non-empty string with meaningful content."""
    if not isinstance(raw_text, str):
        raise PreprocessingError("Input text must be a string.")
    if not raw_text.strip():
        raise PreprocessingError("Input text is empty. Paste an AI-generated response to analyze.")


def clean_text(raw_text: str) -> str:
    """
    Normalize Unicode, quotes, and whitespace while preserving paragraph breaks.

    The original raw text is retained separately by `preprocess_text`; this
    function prepares text for reliable sentence segmentation.
    """
    validate_raw_text(raw_text)

    normalized = unicodedata.normalize("NFKC", raw_text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _INVISIBLE_CHARS_RE.sub("", normalized)
    normalized = normalized.replace("\u00a0", " ")

    # Normalize typographic quotes and dashes for consistent downstream heuristics.
    replacements = {
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u2014": " - ",
        "\u2013": "-",
    }
    for src, dst in replacements.items():
        normalized = normalized.replace(src, dst)

    # Collapse excessive spaces per line, preserving newline structure.
    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(cleaned_lines)

    # Collapse 3+ consecutive newlines into a standard blank-line paragraph separator.
    joined = re.sub(r"\n{3,}", "\n\n", joined).strip()
    if not joined:
        raise PreprocessingError("Input text contains no readable characters after cleaning.")
    return joined


def split_paragraphs(cleaned_text: str) -> List[str]:
    """
    Split cleaned text into non-empty paragraphs.

    Blank lines define paragraph boundaries. Single line breaks inside a
    paragraph (for example, wrapped lines or list items) are preserved cleanly
    by joining lines with spaces unless a line looks like a standalone bullet.
    """
    raw_blocks = re.split(r"\n\s*\n", cleaned_text.strip())
    paragraphs: List[str] = []

    for block in raw_blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue

        # If a block contains multiple bulleted/numbered items separated by single
        # newlines, keep each bullet item as its own paragraph block so items do
        # not accidentally fuse without terminal punctuation.
        bullet_pattern = re.compile(r"^(?:[-*\u2022]|\d+[.)])\s+")
        if len(lines) > 1 and all(bullet_pattern.match(line) for line in lines):
            paragraphs.extend(lines)
        else:
            paragraphs.append(" ".join(lines))

    return paragraphs


def _protect_abbreviations(text: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Temporarily replace periods in known abbreviations and decimals."""
    placeholders: List[Tuple[str, str]] = []
    protected = text

    # Protect decimal numbers such as 3.14 or 99.9.
    decimal_matches = list(re.finditer(r"\b\d+\.\d+\b", protected))
    for idx, match in enumerate(reversed(decimal_matches)):
        token = f"__DEC_{idx}__"
        span_start, span_end = match.span()
        placeholders.append((token, match.group(0)))
        protected = protected[:span_start] + token + protected[span_end:]

    # Protect known abbreviations (case-insensitive boundary check).
    for idx, abbr in enumerate(_ABBREVIATIONS):
        pattern = re.compile(r"(?<!\w)" + re.escape(abbr), flags=re.IGNORECASE)
        if pattern.search(protected):
            token = f"__ABBR_{idx}__"
            # Store original matched text via callback to preserve exact casing.
            def _replace(m: re.Match, tok: str = token) -> str:
                sub_token = f"{tok}_{len(placeholders)}__"
                placeholders.append((sub_token, m.group(0)))
                return sub_token

            protected = pattern.sub(_replace, protected)

    return protected, placeholders


def _restore_placeholders(text: str, placeholders: List[Tuple[str, str]]) -> str:
    """Restore abbreviation and decimal tokens back to their original strings."""
    restored = text
    for token, original in reversed(placeholders):
        restored = restored.replace(token, original)
    return restored


def _regex_split_sentences(paragraph: str) -> List[str]:
    """Deterministic abbreviation-aware fallback sentence splitter."""
    protected, placeholders = _protect_abbreviations(paragraph)

    # Insert a split sentinel after sentence-ending punctuation (preserving any
    # trailing closing quotes or brackets) when followed by whitespace and a
    # likely new sentence start.
    marked = re.sub(
        r'([.!?]["\')\]]*)\s+(?=[A-Z0-9"\'(\[\u2022\-])',
        lambda m: f"{m.group(1)}\x00",
        protected,
    )
    raw_parts = marked.split("\x00")

    sentences: List[str] = []
    for part in raw_parts:
        restored = _restore_placeholders(part, placeholders).strip()
        if restored:
            sentences.append(restored)
    return sentences


def split_sentences(paragraph: str) -> Tuple[List[str], str]:
    """
    Split a paragraph into individual sentences.

    Uses NLTK's Punkt tokenizer if both `nltk` and local Punkt data are already
    available; otherwise falls back to `_regex_split_sentences` without making
    network requests.
    """
    if not paragraph or not paragraph.strip():
        return [], "none"

    try:
        import nltk  # type: ignore
        from nltk.tokenize import sent_tokenize  # type: ignore

        # Check locally cached Punkt resources without triggering downloads.
        try:
            nltk.data.find("tokenizers/punkt_tab")
            backend = "nltk_punkt_tab"
        except LookupError:
            nltk.data.find("tokenizers/punkt")
            backend = "nltk_punkt"

        sentences = [s.strip() for s in sent_tokenize(paragraph) if s.strip()]
        if sentences:
            return sentences, backend
    except (ImportError, LookupError):
        pass

    return _regex_split_sentences(paragraph), "regex_fallback"


def _strip_list_marker(sentence: str) -> str:
    """Remove leading bullet or numbered list prefix from a sentence copy."""
    return re.sub(r"^(?:[-*\u2022]|\d+[.)])\s+", "", sentence).strip()


def preprocess_text(raw_text: str, source_platform: str = "Unspecified") -> PreprocessedInput:
    """
    Execute Module 1 end-to-end preprocessing on raw AI-generated text.

    Args:
        raw_text: Verbatim AI-generated text pasted by the user.
        source_platform: Optional label identifying the generating AI platform.

    Returns:
        PreprocessedInput containing original text, hash, cleaned text,
        paragraphs, and indexed SentenceRecord items.
    """
    validate_raw_text(raw_text)
    platform = source_platform.strip() if isinstance(source_platform, str) and source_platform.strip() else "Unspecified"

    input_hash = compute_sha256(raw_text)
    cleaned = clean_text(raw_text)
    paragraphs = split_paragraphs(cleaned)

    if not paragraphs:
        raise PreprocessingError("No valid paragraphs could be extracted from the input text.")

    sentence_records: List[SentenceRecord] = []
    global_idx = 0
    used_backend = "regex_fallback"

    for p_idx, paragraph in enumerate(paragraphs, start=1):
        para_sentences, backend = split_sentences(paragraph)
        if backend != "none":
            used_backend = backend

        for s_idx, sent in enumerate(para_sentences, start=1):
            global_idx += 1
            cleaned_sent = _strip_list_marker(sent)
            sentence_records.append(
                SentenceRecord(
                    sentence_id=f"S-{global_idx:03d}",
                    paragraph_index=p_idx,
                    sentence_index=s_idx,
                    global_index=global_idx,
                    original_sentence=sent,
                    cleaned_sentence=cleaned_sent,
                )
            )

    if not sentence_records:
        raise PreprocessingError("No individual sentences could be segmented from the input text.")

    return PreprocessedInput(
        input_hash=input_hash,
        original_text=raw_text,
        cleaned_text=cleaned,
        paragraphs=paragraphs,
        sentences=sentence_records,
        tokenizer_backend=used_backend,
        source_platform=platform,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )
