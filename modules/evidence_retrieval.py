"""
Module 3: Hybrid & Iterative Evidence Retrieval Engine (`evidence_retrieval.py`)

Retrieves candidate evidence passages independently for each Claim ID using a
hybrid two-tier strategy:
1. Local curated corpus retrieval (`data/sample_evidence/`).
2. Automatic external web search (`modules/web_search.py`) with iterative query
   reformulation and full webpage text extraction whenever local retrieval
   returns no evidence or insufficient relevant evidence.

Evidence passages are scored for claim-level relevance (rejecting topic-only
overlap when key claim subject/anchors fail), ranked by composite evidence
quality (semantic/relevance score, source credibility, publication freshness,
and full-text completeness), and deduplicated against copied/syndicated mirrors.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
import uuid

import numpy as np

from modules.claim_extraction import ExtractedClaim
from modules.source_analysis import (
    assess_freshness,
    assess_source_credibility,
    compute_evidence_quality_score,
    detect_syndicated_or_duplicate_sources,
)
from modules.web_search import (
    BaseWebSearchProvider,
    WebSearchError,
    create_search_provider,
    fetch_and_extract_page,
    generate_search_queries,
)


class EvidenceRetrievalError(ValueError):
    """Raised when evidence retrieval receives invalid input or corpus data."""


class RetrieverUnavailableError(RuntimeError):
    """Raised when a requested retriever backend cannot be initialized."""


DEFAULT_EVIDENCE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_evidence"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_TOP_K = 3
DEFAULT_MIN_SIMILARITY = 0.35
DEFAULT_MIN_ANCHOR_COVERAGE = 0.75
DEFAULT_MIN_CONTENT_COVERAGE = 0.35
DEFAULT_MAX_SEARCH_ITERATIONS = 3
DEFAULT_MIN_SUFFICIENT_EVIDENCE = 1

ORIGIN_LOCAL = "Local"
ORIGIN_EXTERNAL_WEB = "External Web"
ORIGIN_HYBRID = "Hybrid"
ORIGIN_NONE = "None"

EVIDENCE_RETRIEVED_STATUS = "Evidence retrieved"
NO_EVIDENCE_FOUND_MESSAGE = "No Evidence Found"

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:\.[0-9]+)?")
_NUMERIC_RE = re.compile(r"^\d+(?:\.\d+)?$")

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "after",
        "an",
        "and",
        "are",
        "around",
        "as",
        "at",
        "be",
        "been",
        "before",
        "being",
        "between",
        "by",
        "during",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "his",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "over",
        "she",
        "since",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "through",
        "to",
        "under",
        "until",
        "was",
        "were",
        "will",
        "with",
    }
)

_NON_ENTITY_CAPITALIZED = frozenset(
    {
        "all",
        "although",
        "another",
        "any",
        "both",
        "each",
        "every",
        "few",
        "first",
        "many",
        "most",
        "no",
        "only",
        "pure",
        "several",
        "some",
        "such",
    }
)


def compute_sha256(text: str) -> str:
    """Return the lowercase SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as ISO-8601."""
    return datetime.now(timezone.utc).isoformat()


def _stem_token(token: str) -> str:
    """Lightweight inflection normalization for English content tokens."""
    lower = token.lower()
    if len(lower) <= 3 or _NUMERIC_RE.fullmatch(lower):
        return lower
    if lower.endswith("ies") and len(lower) > 4:
        return lower[:-3] + "y"
    if lower.endswith("es") and len(lower) > 4 and not lower.endswith(("ses", "xes", "zes", "ches", "shes")):
        return lower[:-1]
    if lower.endswith("s") and not lower.endswith(("ss", "us", "is")):
        return lower[:-1]
    if lower.endswith("ed") and len(lower) > 4:
        return lower[:-2]
    if lower.endswith("ing") and len(lower) > 5:
        return lower[:-3]
    return lower


def _extract_content_stems(text: str) -> List[str]:
    """Extract normalized non-stopword content stems from text."""
    stems: List[str] = []
    for raw_tok in _TOKEN_RE.findall(text):
        lower = raw_tok.lower()
        if lower in _STOPWORDS or len(lower) <= 1:
            continue
        stems.append(_stem_token(lower))
    return stems


def _extract_focal_entity_anchors(claim_text: str) -> List[str]:
    """
    Identify focal entity anchors in a claim (proper nouns, acronyms,
    capitalized domain nouns).
    """
    anchors: List[str] = []
    seen: Set[str] = set()
    for raw_tok in _TOKEN_RE.findall(claim_text):
        lower = raw_tok.lower()
        if lower in _STOPWORDS or lower in _NON_ENTITY_CAPITALIZED or len(lower) <= 1:
            continue
        if _NUMERIC_RE.fullmatch(lower):
            continue
        if raw_tok[0].isupper():
            stem = _stem_token(lower)
            if stem not in seen:
                seen.add(stem)
                anchors.append(stem)
    return anchors


@dataclass(frozen=True)
class RelevanceAssessment:
    """Transparent breakdown of claim-to-passage relevance scoring."""

    is_relevant: bool
    relevance_score: float
    base_similarity: float
    anchor_coverage: float
    content_coverage: float
    rejection_reason: Optional[str] = None


def assess_claim_relevance(
    claim_text: str,
    passage_text: str,
    base_similarity: float,
    *,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    min_anchor_coverage: float = DEFAULT_MIN_ANCHOR_COVERAGE,
    min_content_coverage: float = DEFAULT_MIN_CONTENT_COVERAGE,
    dense_semantic_backend: bool = False,
    passage_title: Optional[str] = None,
) -> RelevanceAssessment:
    """
    Evaluate whether `passage_text` directly addresses `claim_text`.

    Combines base retrieval similarity with focal entity-anchor coverage and
    content-term coverage. When a passage's title or opening subject matches
    the claim's primary subject entity (e.g., an encyclopedia page about
    `Chennai` evaluated against a false claim `"Chennai is located in Australia"`),
    the passage is retained so Module 4 NLI can detect contradictions; otherwise
    the stricter `min_anchor_coverage` gate rejects topic-only overlap (e.g.,
    `"The Moon revolves around the Earth"` for `"The Earth revolves around the Sun"`).
    """
    clamped_base = max(0.0, min(1.0, float(base_similarity)))
    claim_stems = list(dict.fromkeys(_extract_content_stems(claim_text)))
    passage_stem_list = _extract_content_stems(passage_text)
    passage_stems = set(passage_stem_list)
    title_stems = set(_extract_content_stems(passage_title or ""))

    if not claim_stems or not passage_stems:
        return RelevanceAssessment(
            is_relevant=False,
            relevance_score=0.0,
            base_similarity=clamped_base,
            anchor_coverage=0.0,
            content_coverage=0.0,
            rejection_reason="Insufficient content tokens for relevance comparison.",
        )

    matched_content = sum(1 for stem in claim_stems if stem in passage_stems)
    content_coverage = matched_content / len(claim_stems)

    entity_anchors = _extract_focal_entity_anchors(claim_text)
    primary_subject_aligned = False
    if entity_anchors:
        matched_anchors = sum(1 for anchor in entity_anchors if anchor in passage_stems)
        anchor_coverage = matched_anchors / len(entity_anchors)
        primary_anchor = entity_anchors[0]
        leading_subject_stem = passage_stem_list[0] if passage_stem_list else ""
        primary_subject_aligned = (
            primary_anchor in title_stems or primary_anchor == leading_subject_stem
        )
    else:
        anchor_coverage = content_coverage

    coverage_score = 0.6 * anchor_coverage + 0.4 * content_coverage
    if dense_semantic_backend:
        relevance_score = 0.70 * clamped_base + 0.30 * coverage_score
    else:
        relevance_score = 0.55 * clamped_base + 0.45 * coverage_score

    effective_anchor_gate = min_anchor_coverage
    if primary_subject_aligned and len(entity_anchors) >= 2:
        effective_anchor_gate = min(min_anchor_coverage, 0.50)

    if entity_anchors and anchor_coverage < effective_anchor_gate:
        return RelevanceAssessment(
            is_relevant=False,
            relevance_score=relevance_score,
            base_similarity=clamped_base,
            anchor_coverage=anchor_coverage,
            content_coverage=content_coverage,
            rejection_reason="Missing focal claim entities (topic similarity only).",
        )

    if entity_anchors and entity_anchors[0] not in passage_stems and entity_anchors[0] not in title_stems:
        return RelevanceAssessment(
            is_relevant=False,
            relevance_score=relevance_score,
            base_similarity=clamped_base,
            anchor_coverage=anchor_coverage,
            content_coverage=content_coverage,
            rejection_reason="Primary claim subject entity is absent from passage.",
        )

    if content_coverage < min_content_coverage:
        return RelevanceAssessment(
            is_relevant=False,
            relevance_score=relevance_score,
            base_similarity=clamped_base,
            anchor_coverage=anchor_coverage,
            content_coverage=content_coverage,
            rejection_reason="Insufficient claim content-term coverage.",
        )

    if relevance_score < min_similarity:
        return RelevanceAssessment(
            is_relevant=False,
            relevance_score=relevance_score,
            base_similarity=clamped_base,
            anchor_coverage=anchor_coverage,
            content_coverage=content_coverage,
            rejection_reason=f"Relevance score {relevance_score:.4f} below threshold {min_similarity:.4f}.",
        )

    return RelevanceAssessment(
        is_relevant=True,
        relevance_score=relevance_score,
        base_similarity=clamped_base,
        anchor_coverage=anchor_coverage,
        content_coverage=content_coverage,
        rejection_reason=None,
    )


@dataclass(frozen=True)
class CorpusPassage:
    """A single evidence passage from the local corpus or extracted web page."""

    evidence_id: str
    evidence_text: str
    source_name: str
    source_reference: str
    evidence_version: str
    evidence_hash: str
    document_hash: str
    last_updated: Optional[str] = None
    retrieval_origin: str = ORIGIN_LOCAL
    source_url: Optional[str] = None
    is_snippet_only: bool = False
    search_query_used: Optional[str] = None


@dataclass(frozen=True)
class EvidenceRecord:
    """
    Retrieved evidence record linked to a specific Claim ID.

    Preserves full provenance across both Local and External Web evidence.
    """

    evidence_id: str
    claim_id: str
    evidence_text: str
    source_name: str
    source_reference: str
    retrieval_timestamp_utc: str
    evidence_version: str
    evidence_hash: str
    similarity_score: float
    retrieval_method: str
    document_hash: str = ""
    retrieval_origin: str = ORIGIN_LOCAL
    source_url: Optional[str] = None
    publication_date: Optional[str] = None
    credibility_score: float = 0.85
    freshness_score: float = 0.50
    quality_score: float = 0.0
    is_snippet_only: bool = False
    search_query_used: Optional[str] = None


@dataclass(frozen=True)
class ClaimEvidenceResult:
    """Retrieval outcome for a single Claim ID without verification judgment."""

    claim_id: str
    claim_text: str
    status: str
    has_evidence: bool
    evidence_records: List[EvidenceRecord] = field(default_factory=list)
    retrieval_timestamp_utc: str = ""
    retrieval_method: str = ""
    corpus_passage_count: int = 0
    min_similarity_threshold: float = DEFAULT_MIN_SIMILARITY
    retrieval_origin: str = ORIGIN_NONE
    queries_attempted: List[str] = field(default_factory=list)
    iterations_run: int = 0
    stop_reason: str = ""
    web_search_errors: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class BatchEvidenceRetrievalResult:
    """Aggregated retrieval output across multiple independent Claim IDs."""

    results: List[ClaimEvidenceResult] = field(default_factory=list)
    retrieval_timestamp_utc: str = ""
    retrieval_method: str = ""
    corpus_passage_count: int = 0
    min_similarity_threshold: float = DEFAULT_MIN_SIMILARITY
    web_search_enabled: bool = False
    web_provider_name: Optional[str] = None

    @property
    def total_claims(self) -> int:
        return len(self.results)

    @property
    def claims_with_evidence(self) -> int:
        return sum(1 for item in self.results if item.has_evidence)

    @property
    def claims_without_evidence(self) -> int:
        return sum(1 for item in self.results if not item.has_evidence)

    @property
    def results_by_claim_id(self) -> Dict[str, ClaimEvidenceResult]:
        return {item.claim_id: item for item in self.results}

    def get_result_for_claim(self, claim_id: str) -> Optional[ClaimEvidenceResult]:
        """Return the ClaimEvidenceResult for a given Claim ID, if present."""
        return self.results_by_claim_id.get(claim_id)


def load_evidence_corpus(evidence_dir: Path = DEFAULT_EVIDENCE_DIR) -> List[CorpusPassage]:
    """Load and validate curated JSON evidence documents from `evidence_dir`."""
    directory = Path(evidence_dir)
    if not directory.exists() or not directory.is_dir():
        raise EvidenceRetrievalError(
            f"Evidence directory does not exist or is not a directory: {directory}"
        )

    passages: List[CorpusPassage] = []
    seen_ids: set[str] = set()

    for json_path in sorted(directory.glob("*.json")):
        raw_content = json_path.read_text(encoding="utf-8")
        document_hash = compute_sha256(raw_content)

        try:
            payload = json.loads(raw_content)
        except json.JSONDecodeError as exc:
            raise EvidenceRetrievalError(
                f"Invalid JSON in evidence file '{json_path.name}': {exc}"
            ) from exc

        if not isinstance(payload, dict) or "passages" not in payload:
            raise EvidenceRetrievalError(
                f"Evidence file '{json_path.name}' must be a JSON object with a 'passages' list."
            )

        doc_source_name = str(payload.get("source_name", "")).strip()
        doc_source_ref = str(payload.get("source_reference", "")).strip()
        doc_version = str(payload.get("evidence_version", "")).strip()
        doc_updated = payload.get("last_updated")
        raw_passages = payload.get("passages")

        if not isinstance(raw_passages, list):
            raise EvidenceRetrievalError(
                f"'passages' in '{json_path.name}' must be a list."
            )

        for idx, item in enumerate(raw_passages, start=1):
            if not isinstance(item, dict):
                raise EvidenceRetrievalError(
                    f"Passage #{idx} in '{json_path.name}' must be a JSON object."
                )

            evidence_id = str(item.get("evidence_id", "")).strip()
            evidence_text = str(item.get("evidence_text", "")).strip()
            source_name = str(item.get("source_name", doc_source_name)).strip()
            source_reference = str(item.get("source_reference", doc_source_ref)).strip()
            evidence_version = str(item.get("evidence_version", doc_version)).strip()

            if not evidence_id or not evidence_text:
                raise EvidenceRetrievalError(
                    f"Passage #{idx} in '{json_path.name}' is missing 'evidence_id' or 'evidence_text'."
                )
            if not source_name or not source_reference or not evidence_version:
                raise EvidenceRetrievalError(
                    f"Passage '{evidence_id}' in '{json_path.name}' is missing source or version metadata."
                )
            if evidence_id in seen_ids:
                raise EvidenceRetrievalError(
                    f"Duplicate evidence_id '{evidence_id}' found in '{json_path.name}'."
                )
            seen_ids.add(evidence_id)

            passages.append(
                CorpusPassage(
                    evidence_id=evidence_id,
                    evidence_text=evidence_text,
                    source_name=source_name,
                    source_reference=source_reference,
                    evidence_version=evidence_version,
                    evidence_hash=compute_sha256(evidence_text),
                    document_hash=document_hash,
                    last_updated=str(doc_updated) if doc_updated is not None else None,
                    retrieval_origin=ORIGIN_LOCAL,
                    source_url=None,
                )
            )

    return passages


class BaseEvidenceRetriever(ABC):
    """Abstract interface for modular, swappable evidence retrieval backends."""

    method_name: str = "base"
    default_min_similarity: float = DEFAULT_MIN_SIMILARITY
    is_dense_semantic: bool = False

    @abstractmethod
    def score_passages(
        self,
        query_text: str,
        corpus: Sequence[CorpusPassage],
    ) -> List[Tuple[CorpusPassage, float]]:
        """Score all passages in `corpus` against `query_text`."""


class SentenceTransformerRetriever(BaseEvidenceRetriever):
    """Dense semantic retriever backed by Sentence Transformers cosine similarity."""

    method_name: str = "sentence_transformers"
    default_min_similarity: float = DEFAULT_MIN_SIMILARITY
    is_dense_semantic: bool = True

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        model: Optional[Any] = None,
        local_files_only: bool = True,
    ) -> None:
        self.model_name = model_name
        self._model = model
        self.local_files_only = local_files_only
        self._cached_corpus_key: Optional[Tuple[str, ...]] = None
        self._cached_embeddings: Optional[np.ndarray] = None

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RetrieverUnavailableError(
                "The 'sentence-transformers' package is not installed."
            ) from exc

        try:
            self._model = SentenceTransformer(
                self.model_name,
                local_files_only=self.local_files_only,
            )
        except Exception as exc:
            raise RetrieverUnavailableError(
                f"Unable to load SentenceTransformer model '{self.model_name}': {exc}"
            ) from exc

        return self._model

    @staticmethod
    def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
        arr = np.asarray(matrix, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return arr / norms

    def score_passages(
        self,
        query_text: str,
        corpus: Sequence[CorpusPassage],
    ) -> List[Tuple[CorpusPassage, float]]:
        if not corpus:
            return []

        model = self._get_model()
        corpus_key = tuple(p.evidence_hash for p in corpus)

        if self._cached_corpus_key != corpus_key or self._cached_embeddings is None:
            passage_texts = [p.evidence_text for p in corpus]
            raw_passage_embs = model.encode(passage_texts, convert_to_numpy=True)
            self._cached_embeddings = self._normalize_rows(raw_passage_embs)
            self._cached_corpus_key = corpus_key

        raw_query_emb = model.encode([query_text], convert_to_numpy=True)
        query_emb = self._normalize_rows(raw_query_emb)[0]
        scores = self._cached_embeddings @ query_emb

        scored = [
            (passage, float(score))
            for passage, score in zip(corpus, scores.tolist())
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored


class TfidfCosineRetriever(BaseEvidenceRetriever):
    """Lightweight offline TF-IDF unigram+bigram cosine similarity retriever."""

    method_name: str = "tfidf_cosine_fallback"
    default_min_similarity: float = DEFAULT_MIN_SIMILARITY
    is_dense_semantic: bool = False

    def __init__(self) -> None:
        self._cached_corpus_key: Optional[Tuple[str, ...]] = None
        self._vocab: Dict[str, int] = {}
        self._idf: Optional[np.ndarray] = None
        self._corpus_matrix: Optional[np.ndarray] = None

    @staticmethod
    def _extract_terms(text: str) -> List[str]:
        tokens = _extract_content_stems(text)
        bigrams = [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        return tokens + bigrams

    def _fit_corpus(self, corpus: Sequence[CorpusPassage]) -> None:
        doc_terms = [self._extract_terms(p.evidence_text) for p in corpus]
        df_counts: Counter[str] = Counter()
        for terms in doc_terms:
            df_counts.update(set(terms))

        vocab = {term: idx for idx, term in enumerate(sorted(df_counts.keys()))}
        n_docs = len(corpus)
        idf = np.zeros(len(vocab), dtype=np.float32)
        for term, idx in vocab.items():
            idf[idx] = math.log((1.0 + n_docs) / (1.0 + df_counts[term])) + 1.0

        matrix = np.zeros((n_docs, len(vocab)), dtype=np.float32)
        for row_idx, terms in enumerate(doc_terms):
            tf_counts = Counter(terms)
            for term, count in tf_counts.items():
                col_idx = vocab[term]
                matrix[row_idx, col_idx] = (1.0 + math.log(count)) * idf[col_idx]

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)

        self._vocab = vocab
        self._idf = idf
        self._corpus_matrix = matrix / norms
        self._cached_corpus_key = tuple(p.evidence_hash for p in corpus)

    def score_passages(
        self,
        query_text: str,
        corpus: Sequence[CorpusPassage],
    ) -> List[Tuple[CorpusPassage, float]]:
        if not corpus:
            return []

        corpus_key = tuple(p.evidence_hash for p in corpus)
        if self._cached_corpus_key != corpus_key:
            self._fit_corpus(corpus)

        if not self._vocab or self._idf is None or self._corpus_matrix is None:
            return [(passage, 0.0) for passage in corpus]

        query_terms = self._extract_terms(query_text)
        query_tf = Counter(t for t in query_terms if t in self._vocab)
        if not query_tf:
            return [(passage, 0.0) for passage in corpus]

        query_vec = np.zeros(len(self._vocab), dtype=np.float32)
        for term, count in query_tf.items():
            col_idx = self._vocab[term]
            query_vec[col_idx] = (1.0 + math.log(count)) * self._idf[col_idx]

        norm = float(np.linalg.norm(query_vec))
        if norm == 0.0:
            return [(passage, 0.0) for passage in corpus]
        query_vec /= norm

        scores = self._corpus_matrix @ query_vec
        scored = [
            (passage, float(score))
            for passage, score in zip(corpus, scores.tolist())
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored


def create_retriever(
    backend: str = "auto",
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    local_files_only: bool = True,
) -> BaseEvidenceRetriever:
    """Instantiate an evidence retriever backend."""
    mode = backend.strip().lower()
    if mode == "tfidf":
        return TfidfCosineRetriever()

    if mode == "sentence_transformers":
        retriever = SentenceTransformerRetriever(
            model_name=model_name,
            local_files_only=local_files_only,
        )
        retriever._get_model()
        return retriever

    if mode == "auto":
        retriever = SentenceTransformerRetriever(
            model_name=model_name,
            local_files_only=local_files_only,
        )
        try:
            retriever._get_model()
            return retriever
        except RetrieverUnavailableError:
            return TfidfCosineRetriever()

    raise EvidenceRetrievalError(
        f"Unsupported retriever backend '{backend}'. Choose 'auto', 'sentence_transformers', or 'tfidf'."
    )


def _resolve_claim_input(
    claim: Union[ExtractedClaim, str],
    claim_id: Optional[str],
) -> Tuple[str, str]:
    """Validate and extract `(claim_id, claim_text)` from an ExtractedClaim or string."""
    if isinstance(claim, ExtractedClaim):
        resolved_id = claim_id.strip() if claim_id and claim_id.strip() else claim.claim_id
        resolved_text = claim.claim_text.strip()
    elif isinstance(claim, str):
        resolved_text = claim.strip()
        resolved_id = (
            claim_id.strip()
            if claim_id and claim_id.strip()
            else f"CLM-ADHOC-{uuid.uuid4().hex[:8].upper()}"
        )
    else:
        raise EvidenceRetrievalError(
            "Claim input must be an ExtractedClaim instance or a non-empty string."
        )

    if not resolved_text:
        raise EvidenceRetrievalError("Claim text must not be empty.")
    if not resolved_id:
        raise EvidenceRetrievalError("Claim ID must not be empty.")

    return resolved_id, resolved_text


def _validate_thresholds(
    top_k: int,
    min_similarity: float,
    min_anchor_coverage: float,
    min_content_coverage: float,
) -> None:
    if top_k < 1:
        raise EvidenceRetrievalError("top_k must be at least 1.")
    if not (0.0 <= min_similarity <= 1.0):
        raise EvidenceRetrievalError("min_similarity must be between 0.0 and 1.0.")
    if not (0.0 <= min_anchor_coverage <= 1.0):
        raise EvidenceRetrievalError("min_anchor_coverage must be between 0.0 and 1.0.")
    if not (0.0 <= min_content_coverage <= 1.0):
        raise EvidenceRetrievalError("min_content_coverage must be between 0.0 and 1.0.")


def _score_and_build_records(
    claim_id: str,
    claim_text: str,
    passages: Sequence[CorpusPassage],
    retriever: BaseEvidenceRetriever,
    *,
    threshold: float,
    min_anchor_coverage: float,
    min_content_coverage: float,
    retrieved_at: str,
) -> List[EvidenceRecord]:
    """Score passages, apply relevance gates, and build quality-ranked EvidenceRecords."""
    if not passages:
        return []

    scored = retriever.score_passages(claim_text, passages)
    records: List[EvidenceRecord] = []

    for passage, base_score in scored:
        assessment = assess_claim_relevance(
            claim_text,
            passage.evidence_text,
            base_score,
            min_similarity=threshold,
            min_anchor_coverage=min_anchor_coverage,
            min_content_coverage=min_content_coverage,
            dense_semantic_backend=retriever.is_dense_semantic,
            passage_title=passage.source_name if passage.retrieval_origin == ORIGIN_EXTERNAL_WEB else None,
        )
        if not assessment.is_relevant:
            continue

        credibility = assess_source_credibility(
            passage.source_url,
            passage.source_name,
            retrieval_origin=passage.retrieval_origin,
        )
        freshness = assess_freshness(passage.last_updated)
        quality = compute_evidence_quality_score(
            assessment.relevance_score,
            credibility,
            freshness,
            is_snippet_only=passage.is_snippet_only,
        )

        records.append(
            EvidenceRecord(
                evidence_id=passage.evidence_id,
                claim_id=claim_id,
                evidence_text=passage.evidence_text,
                source_name=passage.source_name,
                source_reference=passage.source_reference,
                retrieval_timestamp_utc=retrieved_at,
                evidence_version=passage.evidence_version,
                evidence_hash=passage.evidence_hash,
                similarity_score=round(assessment.relevance_score, 4),
                retrieval_method=retriever.method_name,
                document_hash=passage.document_hash,
                retrieval_origin=passage.retrieval_origin,
                source_url=passage.source_url,
                publication_date=passage.last_updated,
                credibility_score=credibility,
                freshness_score=freshness,
                quality_score=quality,
                is_snippet_only=passage.is_snippet_only,
                search_query_used=passage.search_query_used,
            )
        )

    records.sort(key=lambda r: (r.quality_score, r.similarity_score), reverse=True)
    return records


def _retrieve_web_evidence_iteratively(
    claim_id: str,
    claim_text: str,
    existing_records: Sequence[EvidenceRecord],
    retriever: BaseEvidenceRetriever,
    search_provider: BaseWebSearchProvider,
    *,
    threshold: float,
    min_anchor_coverage: float,
    min_content_coverage: float,
    max_iterations: int,
    max_results_per_query: int,
    min_sufficient_evidence: int,
    retrieved_at: str,
) -> Tuple[List[EvidenceRecord], List[str], int, str, List[str]]:
    """
    Iteratively generate queries, fetch full webpages, extract passages, and
    collect independent relevant evidence until sufficient or limit reached.
    """
    queries = generate_search_queries(claim_text, max_queries=max_iterations)
    visited_urls: Set[str] = set()
    collected_records: List[EvidenceRecord] = list(existing_records)
    queries_attempted: List[str] = []
    web_errors: List[str] = []
    iterations_run = 0
    stop_reason = "No search queries generated."

    for iter_idx, query in enumerate(queries, start=1):
        iterations_run = iter_idx
        queries_attempted.append(query)

        try:
            hits = search_provider.search(query, max_results=max_results_per_query)
        except WebSearchError as exc:
            web_errors.append(f"Query '{query}' failed: {exc}")
            continue

        candidate_passages: List[CorpusPassage] = []
        for hit in hits:
            if hit.url in visited_urls:
                continue
            visited_urls.add(hit.url)

            page = fetch_and_extract_page(hit)
            if page.fetch_error and not page.passages:
                web_errors.append(f"{hit.url}: {page.fetch_error}")
                continue

            for p_idx, p_text in enumerate(page.passages, start=1):
                ev_hash = compute_sha256(p_text)
                ev_id = f"WEB-{ev_hash[:8].upper()}-{p_idx}"
                ev_version = (
                    f"pub-{page.publication_date[:10]}"
                    if page.publication_date
                    else f"web-{page.document_hash[:8]}"
                )
                candidate_passages.append(
                    CorpusPassage(
                        evidence_id=ev_id,
                        evidence_text=p_text,
                        source_name=page.title or hit.title or hit.url,
                        source_reference=page.url,
                        evidence_version=ev_version,
                        evidence_hash=ev_hash,
                        document_hash=page.document_hash or ev_hash,
                        last_updated=page.publication_date,
                        retrieval_origin=ORIGIN_EXTERNAL_WEB,
                        source_url=page.url,
                        is_snippet_only=page.is_snippet_only,
                        search_query_used=query,
                    )
                )

        if candidate_passages:
            new_records = _score_and_build_records(
                claim_id,
                claim_text,
                candidate_passages,
                retriever,
                threshold=threshold,
                min_anchor_coverage=min_anchor_coverage,
                min_content_coverage=min_content_coverage,
                retrieved_at=retrieved_at,
            )
            seen_hashes = {r.evidence_hash for r in collected_records}
            for rec in new_records:
                if rec.evidence_hash not in seen_hashes:
                    seen_hashes.add(rec.evidence_hash)
                    collected_records.append(rec)

        dup_map = detect_syndicated_or_duplicate_sources(collected_records)
        independent_count = sum(1 for r in collected_records if dup_map.get(r.evidence_id) is None)
        if independent_count >= min_sufficient_evidence:
            stop_reason = (
                f"Sufficient independent evidence retrieved ({independent_count}) "
                f"after search iteration {iter_idx}."
            )
            break
    else:
        stop_reason = f"Reached configured maximum search iterations ({iterations_run})."

    collected_records.sort(key=lambda r: (r.quality_score, r.similarity_score), reverse=True)
    return collected_records, queries_attempted, iterations_run, stop_reason, web_errors


def retrieve_evidence_for_claim(
    claim: Union[ExtractedClaim, str],
    *,
    claim_id: Optional[str] = None,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: Optional[float] = None,
    min_anchor_coverage: float = DEFAULT_MIN_ANCHOR_COVERAGE,
    min_content_coverage: float = DEFAULT_MIN_CONTENT_COVERAGE,
    retriever: Optional[BaseEvidenceRetriever] = None,
    corpus: Optional[Sequence[CorpusPassage]] = None,
    enable_web_search: bool = False,
    web_search_provider: Optional[BaseWebSearchProvider] = None,
    web_provider_name: str = "auto",
    max_search_iterations: int = DEFAULT_MAX_SEARCH_ITERATIONS,
    max_results_per_query: int = 4,
    min_sufficient_evidence: int = DEFAULT_MIN_SUFFICIENT_EVIDENCE,
) -> ClaimEvidenceResult:
    """
    Retrieve relevant evidence for a single Claim ID.

    Evaluates the local corpus first. When `enable_web_search=True` (or a
    `web_search_provider` is passed) and local evidence is missing or below
    `min_sufficient_evidence`, automatically runs iterative external web search
    and webpage extraction.
    """
    resolved_claim_id, resolved_claim_text = _resolve_claim_input(claim, claim_id)
    active_retriever = retriever if retriever is not None else create_retriever("auto")
    threshold = (
        active_retriever.default_min_similarity
        if min_similarity is None
        else float(min_similarity)
    )
    _validate_thresholds(top_k, threshold, min_anchor_coverage, min_content_coverage)

    loaded_corpus = list(corpus) if corpus is not None else load_evidence_corpus(evidence_dir)
    retrieved_at = _utc_now_iso()

    local_records = _score_and_build_records(
        resolved_claim_id,
        resolved_claim_text,
        loaded_corpus,
        active_retriever,
        threshold=threshold,
        min_anchor_coverage=min_anchor_coverage,
        min_content_coverage=min_content_coverage,
        retrieved_at=retrieved_at,
    )

    use_web = enable_web_search or (web_search_provider is not None)
    queries_attempted: List[str] = []
    iterations_run = 0
    stop_reason = "Local retrieval satisfied evidence requirements."
    web_errors: List[str] = []
    all_records = list(local_records)

    if use_web and len(local_records) < min_sufficient_evidence:
        provider = web_search_provider
        if provider is None:
            try:
                provider = create_search_provider(web_provider_name)
            except WebSearchError as exc:
                web_errors.append(str(exc))
                provider = None

        if provider is not None:
            (
                all_records,
                queries_attempted,
                iterations_run,
                stop_reason,
                web_errors,
            ) = _retrieve_web_evidence_iteratively(
                resolved_claim_id,
                resolved_claim_text,
                local_records,
                active_retriever,
                provider,
                threshold=threshold,
                min_anchor_coverage=min_anchor_coverage,
                min_content_coverage=min_content_coverage,
                max_iterations=max_search_iterations,
                max_results_per_query=max_results_per_query,
                min_sufficient_evidence=min_sufficient_evidence,
                retrieved_at=retrieved_at,
            )
    elif not use_web and not local_records:
        stop_reason = "Local retrieval found no matching evidence (external web search disabled)."

    matched = all_records[:top_k]

    if not matched:
        return ClaimEvidenceResult(
            claim_id=resolved_claim_id,
            claim_text=resolved_claim_text,
            status=NO_EVIDENCE_FOUND_MESSAGE,
            has_evidence=False,
            evidence_records=[],
            retrieval_timestamp_utc=retrieved_at,
            retrieval_method=active_retriever.method_name,
            corpus_passage_count=len(loaded_corpus),
            min_similarity_threshold=threshold,
            retrieval_origin=ORIGIN_NONE,
            queries_attempted=queries_attempted,
            iterations_run=iterations_run,
            stop_reason=stop_reason,
            web_search_errors=web_errors,
        )

    origins = {rec.retrieval_origin for rec in matched}
    if origins == {ORIGIN_LOCAL}:
        resolved_origin = ORIGIN_LOCAL
    elif origins == {ORIGIN_EXTERNAL_WEB}:
        resolved_origin = ORIGIN_EXTERNAL_WEB
    else:
        resolved_origin = ORIGIN_HYBRID

    return ClaimEvidenceResult(
        claim_id=resolved_claim_id,
        claim_text=resolved_claim_text,
        status=EVIDENCE_RETRIEVED_STATUS,
        has_evidence=True,
        evidence_records=matched,
        retrieval_timestamp_utc=retrieved_at,
        retrieval_method=active_retriever.method_name,
        corpus_passage_count=len(loaded_corpus),
        min_similarity_threshold=threshold,
        retrieval_origin=resolved_origin,
        queries_attempted=queries_attempted,
        iterations_run=iterations_run,
        stop_reason=stop_reason,
        web_search_errors=web_errors,
    )


def retrieve_evidence_for_claims(
    claims: Sequence[ExtractedClaim],
    *,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: Optional[float] = None,
    min_anchor_coverage: float = DEFAULT_MIN_ANCHOR_COVERAGE,
    min_content_coverage: float = DEFAULT_MIN_CONTENT_COVERAGE,
    retriever: Optional[BaseEvidenceRetriever] = None,
    corpus: Optional[Sequence[CorpusPassage]] = None,
    enable_web_search: bool = False,
    web_search_provider: Optional[BaseWebSearchProvider] = None,
    web_provider_name: str = "auto",
    max_search_iterations: int = DEFAULT_MAX_SEARCH_ITERATIONS,
    max_results_per_query: int = 4,
    min_sufficient_evidence: int = DEFAULT_MIN_SUFFICIENT_EVIDENCE,
) -> BatchEvidenceRetrievalResult:
    """
    Retrieve evidence independently for each ExtractedClaim in `claims`.
    """
    active_retriever = retriever if retriever is not None else create_retriever("auto")
    threshold = (
        active_retriever.default_min_similarity
        if min_similarity is None
        else float(min_similarity)
    )
    _validate_thresholds(top_k, threshold, min_anchor_coverage, min_content_coverage)

    loaded_corpus = list(corpus) if corpus is not None else load_evidence_corpus(evidence_dir)
    batch_timestamp = _utc_now_iso()

    active_provider = web_search_provider
    provider_label: Optional[str] = None
    if enable_web_search and active_provider is None:
        try:
            active_provider = create_search_provider(web_provider_name)
        except WebSearchError:
            active_provider = None

    if active_provider is not None:
        provider_label = active_provider.provider_name

    results: List[ClaimEvidenceResult] = []
    for claim in claims:
        if not isinstance(claim, ExtractedClaim):
            raise EvidenceRetrievalError("All items in 'claims' must be ExtractedClaim instances.")
        results.append(
            retrieve_evidence_for_claim(
                claim,
                top_k=top_k,
                min_similarity=threshold,
                min_anchor_coverage=min_anchor_coverage,
                min_content_coverage=min_content_coverage,
                retriever=active_retriever,
                corpus=loaded_corpus,
                enable_web_search=enable_web_search,
                web_search_provider=active_provider,
                web_provider_name=web_provider_name,
                max_search_iterations=max_search_iterations,
                max_results_per_query=max_results_per_query,
                min_sufficient_evidence=min_sufficient_evidence,
            )
        )

    return BatchEvidenceRetrievalResult(
        results=results,
        retrieval_timestamp_utc=batch_timestamp,
        retrieval_method=active_retriever.method_name,
        corpus_passage_count=len(loaded_corpus),
        min_similarity_threshold=threshold,
        web_search_enabled=bool(enable_web_search or active_provider is not None),
        web_provider_name=provider_label,
    )


def retrieve_hybrid_evidence_for_claim(
    claim: Union[ExtractedClaim, str],
    **kwargs: Any,
) -> ClaimEvidenceResult:
    """Convenience wrapper enabling hybrid local + external web search by default."""
    kwargs.setdefault("enable_web_search", True)
    return retrieve_evidence_for_claim(claim, **kwargs)


def retrieve_hybrid_evidence_for_claims(
    claims: Sequence[ExtractedClaim],
    **kwargs: Any,
) -> BatchEvidenceRetrievalResult:
    """Convenience wrapper enabling hybrid local + external web search by default."""
    kwargs.setdefault("enable_web_search", True)
    return retrieve_evidence_for_claims(claims, **kwargs)
