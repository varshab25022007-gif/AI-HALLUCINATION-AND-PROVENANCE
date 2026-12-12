"""
Module 5: Evidence Quality & Source Independence Analysis (`source_analysis.py`)

Provides domain-general evidence quality scoring and source-independence checks:
1. Source credibility tiering based on URL domain/TLD and local curated origin
   (without hardcoding claim answers).
2. Publication date parsing and freshness scoring (returns neutral 0.50 when no
   publication date is available rather than fabricating dates).
3. Composite evidence quality scoring combining semantic/relevance score,
   credibility, freshness, and full-text completeness.
4. Syndicated/copied article detection using exact SHA-256 hashes, normalized
   text equality, and word-shingle Jaccard similarity so mirrored articles across
   different URLs are not counted as independent confirmation.
5. Source disagreement analysis across independent NLI assessments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse


_HIGH_CREDIBILITY_SUFFIXES = (".gov", ".edu", ".ac.uk", ".gov.uk", ".gov.in", ".nic.in")
_HIGH_CREDIBILITY_DOMAINS = frozenset(
    {
        "nasa.gov",
        "who.int",
        "nih.gov",
        "cdc.gov",
        "noaa.gov",
        "nist.gov",
        "usgs.gov",
        "cern.ch",
        "w3.org",
        "python.org",
        "docs.python.org",
        "peps.python.org",
        "ietf.org",
        "nature.com",
        "science.org",
        "thelancet.com",
        "nejm.org",
        "britannica.com",
        "un.org",
        "unesco.org",
    }
)
_REFERENCE_ENCYCLOPEDIA_DOMAINS = frozenset(
    {
        "wikipedia.org",
        "en.wikipedia.org",
        "wikidata.org",
        "wikimedia.org",
    }
)
_ESTABLISHED_NEWS_OR_ORG_DOMAINS = frozenset(
    {
        "reuters.com",
        "apnews.com",
        "bbc.com",
        "bbc.co.uk",
        "npr.org",
        "pbs.org",
        "theguardian.com",
        "nytimes.com",
        "economist.com",
        "ieee.org",
        "acm.org",
    }
)
_LOW_CREDIBILITY_UGC_DOMAINS = frozenset(
    {
        "reddit.com",
        "quora.com",
        "medium.com",
        "substack.com",
        "blogspot.com",
        "wordpress.com",
        "tumblr.com",
        "facebook.com",
        "x.com",
        "twitter.com",
        "tiktok.com",
        "youtube.com",
        "answers.com",
    }
)


def _extract_host(source_url: Optional[str]) -> str:
    if not source_url:
        return ""
    host = urlparse(source_url.strip()).netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def _domain_matches(host: str, domain_set: Iterable[str]) -> bool:
    return any(host == d or host.endswith("." + d) for d in domain_set)


def assess_source_credibility(
    source_url: Optional[str],
    source_name: str = "",
    retrieval_origin: str = "Local",
) -> float:
    """
    Estimate source credibility on [0.0, 1.0] from origin and domain tiering.
    """
    if retrieval_origin == "Local" and not source_url:
        return 0.85

    host = _extract_host(source_url)
    if not host:
        return 0.50

    if _domain_matches(host, _HIGH_CREDIBILITY_DOMAINS) or any(
        host.endswith(suffix) for suffix in _HIGH_CREDIBILITY_SUFFIXES
    ):
        return 0.92

    if _domain_matches(host, _ESTABLISHED_NEWS_OR_ORG_DOMAINS):
        return 0.82

    if _domain_matches(host, _REFERENCE_ENCYCLOPEDIA_DOMAINS):
        return 0.78

    if _domain_matches(host, _LOW_CREDIBILITY_UGC_DOMAINS):
        return 0.35

    if ".org" in host:
        return 0.68

    return 0.55


def parse_publication_date(raw_date: Optional[str]) -> Optional[datetime]:
    """Best-effort parser for ISO-8601 and common YYYY-MM-DD publication dates."""
    if not raw_date or not isinstance(raw_date, str):
        return None
    cleaned = raw_date.strip()
    if not cleaned:
        return None

    iso_candidate = cleaned.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(iso_candidate)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        pass

    match = re.search(r"(\d{4}-\d{2}-\d{2})", cleaned)
    if match:
        try:
            return datetime.fromisoformat(match.group(1)).replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def assess_freshness(
    publication_date: Optional[str],
    reference_time: Optional[datetime] = None,
) -> float:
    """
    Score freshness on [0.0, 1.0]. Returns neutral 0.50 when no publication
    date is present so undated sources are neither fabricated nor unfairly zeroed.
    """
    parsed = parse_publication_date(publication_date)
    if parsed is None:
        return 0.50

    now = reference_time or datetime.now(timezone.utc)
    age_days = max(0.0, (now - parsed).total_seconds() / 86400.0)
    if age_days <= 30:
        return 1.00
    if age_days <= 365:
        return 0.85
    if age_days <= 365 * 3:
        return 0.70
    if age_days <= 365 * 7:
        return 0.55
    return 0.40


def compute_evidence_quality_score(
    relevance_score: float,
    credibility_score: float,
    freshness_score: float,
    *,
    is_snippet_only: bool = False,
) -> float:
    """
    Combine semantic relevance, source credibility, freshness, and full-text
    completeness into a bounded [0.0, 1.0] ranking score.
    """
    completeness = 0.65 if is_snippet_only else 1.00
    combined = (
        0.55 * max(0.0, min(1.0, relevance_score))
        + 0.25 * max(0.0, min(1.0, credibility_score))
        + 0.10 * max(0.0, min(1.0, freshness_score))
        + 0.10 * completeness
    )
    return round(max(0.0, min(1.0, combined)), 4)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _word_shingles(text: str, k: int = 4) -> Set[Tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < k:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def text_jaccard_similarity(text_a: str, text_b: str, k: int = 3) -> float:
    """Compute k-gram shingle Jaccard similarity between two passages."""
    shingles_a = _word_shingles(text_a, k=k)
    shingles_b = _word_shingles(text_b, k=k)
    if not shingles_a or not shingles_b:
        return 0.0
    union = shingles_a | shingles_b
    if not union:
        return 0.0
    return len(shingles_a & shingles_b) / len(union)


def detect_syndicated_or_duplicate_sources(
    items: Sequence[Any],
    *,
    shingle_threshold: float = 0.65,
) -> Dict[str, Optional[str]]:
    """
    Detect exact duplicates, normalized text duplicates, and syndicated/copied
    near-duplicate passages across different URLs or sources.

    Expects each item to expose `evidence_id`, `evidence_text`, and optionally
    `evidence_hash`. Returns `{evidence_id: duplicate_of_evidence_id | None}`.
    """
    seen_hashes: Dict[str, str] = {}
    seen_texts: List[Tuple[str, str]] = []  # (evidence_id, normalized_text)
    duplicate_map: Dict[str, Optional[str]] = {}

    for item in items:
        ev_id = str(getattr(item, "evidence_id"))
        ev_text = str(getattr(item, "evidence_text"))
        ev_hash = str(getattr(item, "evidence_hash", "") or "")
        norm_text = _normalize_text(ev_text)

        dup_of: Optional[str] = None
        if ev_hash and ev_hash in seen_hashes:
            dup_of = seen_hashes[ev_hash]
        else:
            for prev_id, prev_norm in seen_texts:
                if norm_text == prev_norm:
                    dup_of = prev_id
                    break
                if text_jaccard_similarity(norm_text, prev_norm, k=3) >= shingle_threshold:
                    dup_of = prev_id
                    break

        if dup_of is None:
            if ev_hash:
                seen_hashes[ev_hash] = ev_id
            seen_texts.append((ev_id, norm_text))

        duplicate_map[ev_id] = dup_of

    return duplicate_map


@dataclass(frozen=True)
class SourceDisagreementSummary:
    """Aggregated multi-source agreement/conflict summary for a claim."""

    claim_id: str
    supporting_sources: List[str] = field(default_factory=list)
    contradicting_sources: List[str] = field(default_factory=list)
    insufficient_sources: List[str] = field(default_factory=list)
    duplicate_sources: List[str] = field(default_factory=list)
    has_conflict: bool = False
    aggregate_status: str = "Unverified"
    analysis_notes: str = ""


def analyze_source_disagreement(
    claim_id: str,
    assessments: Sequence[Any] = (),
) -> SourceDisagreementSummary:
    """
    Aggregate NLI assessments across independent retrieved sources for `claim_id`,
    excluding syndicated/copied passages from independent counts.
    """
    if not assessments:
        return SourceDisagreementSummary(
            claim_id=claim_id,
            has_conflict=False,
            aggregate_status="Unverified",
            analysis_notes="No NLI assessments available for source disagreement analysis.",
        )

    dup_map = detect_syndicated_or_duplicate_sources(assessments)
    supporting: List[str] = []
    contradicting: List[str] = []
    insufficient: List[str] = []
    duplicates: List[str] = []

    for item in assessments:
        ev_id = str(getattr(item, "evidence_id"))
        if dup_map.get(ev_id) is not None or getattr(item, "is_duplicate_evidence", False):
            duplicates.append(ev_id)
            continue

        rel = str(getattr(item, "predicted_relationship", "Neutral"))
        if rel == "Entailment":
            supporting.append(ev_id)
        elif rel == "Contradiction":
            contradicting.append(ev_id)
        else:
            insufficient.append(ev_id)

    has_conflict = bool(supporting and contradicting)
    if has_conflict:
        status = "Conflicting"
        notes = f"Independent sources disagree: supporting={supporting}, contradicting={contradicting}."
    elif supporting:
        status = "Supported"
        notes = f"Consistent support from {len(supporting)} independent source(s)."
    elif contradicting:
        status = "Contradicted"
        notes = f"Consistent contradiction from {len(contradicting)} independent source(s)."
    else:
        status = "Unverified"
        notes = "Retrieved sources are neutral or insufficient."

    if duplicates:
        notes += f" Syndicated/duplicate passages excluded: {duplicates}."

    return SourceDisagreementSummary(
        claim_id=claim_id,
        supporting_sources=supporting,
        contradicting_sources=contradicting,
        insufficient_sources=insufficient,
        duplicate_sources=duplicates,
        has_conflict=has_conflict,
        aggregate_status=status,
        analysis_notes=notes,
    )
