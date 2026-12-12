"""Integration & unit tests for Open-Domain Hybrid Retrieval, Web Search, Quality & Provenance."""

import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import pytest
import requests

from modules.claim_extraction import extract_claims
from modules.evidence_retrieval import (
    ORIGIN_EXTERNAL_WEB,
    ORIGIN_LOCAL,
    NO_EVIDENCE_FOUND_MESSAGE,
    retrieve_hybrid_evidence_for_claim,
    retrieve_hybrid_evidence_for_claims,
)
from modules.hallucination_detection import (
    NLI_CONTRADICTION,
    NLI_ENTAILMENT,
    NLI_NEUTRAL,
    STATUS_CONTRADICTED,
    STATUS_SUPPORTED,
    STATUS_UNVERIFIED,
    BaseNLIBackend,
    NLIPairPrediction,
    verify_claims_against_evidence,
)
from modules.preprocessing import preprocess_text
from modules.provenance import (
    get_historical_verifications,
    get_persisted_evidence,
    persist_verification_run,
)
from modules.source_analysis import (
    assess_freshness,
    assess_source_credibility,
    compute_evidence_quality_score,
    detect_syndicated_or_duplicate_sources,
)
from modules.web_search import (
    BaseWebSearchProvider,
    WebSearchError,
    WebSearchRateLimitError,
    WebSearchResult,
    create_search_provider,
    extract_text_from_html,
    fetch_and_extract_page,
    generate_search_queries,
)


class _MockOpenDomainSearchProvider(BaseWebSearchProvider):
    """Deterministic modular web search provider for offline tests."""

    provider_name = "mock_web"

    def __init__(self, query_to_hits: Dict[str, List[WebSearchResult]]) -> None:
        self._query_to_hits = query_to_hits
        self.queries_seen: List[str] = []

    def search(self, query: str, max_results: int = 5) -> List[WebSearchResult]:
        self.queries_seen.append(query)
        q_lower = query.lower()
        for key, hits in self._query_to_hits.items():
            if key.lower() in q_lower:
                return hits[:max_results]
        return []


class _MockNLIBackend(BaseNLIBackend):
    """Deterministic NLI backend keyed by (premise_substring, hypothesis_substring)."""

    model_name = "mock/DeBERTa-v3-base-mnli-fever-anli"
    model_version = "mock-open-domain-1.0"

    def __init__(self, rules: List[Tuple[str, str, Tuple[float, float, float, str]]]) -> None:
        self._rules = rules

    def predict_pair(self, premise: str, hypothesis: str) -> NLIPairPrediction:
        p_low = premise.lower()
        h_low = hypothesis.lower()
        for p_sub, h_sub, (ent, con, neu, rel) in self._rules:
            if p_sub.lower() in p_low and h_sub.lower() in h_low:
                return NLIPairPrediction(
                    entailment_score=ent,
                    contradiction_score=con,
                    neutral_score=neu,
                    predicted_relationship=rel,
                    model_name=self.model_name,
                    model_version=self.model_version,
                )
        return NLIPairPrediction(
            entailment_score=0.05,
            contradiction_score=0.05,
            neutral_score=0.90,
            predicted_relationship=NLI_NEUTRAL,
            model_name=self.model_name,
            model_version=self.model_version,
        )


def test_generate_search_queries_produces_diverse_queries() -> None:
    queries = generate_search_queries("Chennai is located in Tamil Nadu.", max_queries=3)
    assert len(queries) >= 2
    assert queries[0] == "Chennai is located in Tamil Nadu"
    assert any("Chennai" in q and "Tamil" in q for q in queries)


def test_html_extraction_and_page_fetch_prefers_full_text(monkeypatch: pytest.MonkeyPatch) -> None:
    html = """
    <html>
      <head>
        <title>Chennai Overview - Reference</title>
        <meta property="article:published_time" content="2026-05-01T00:00:00Z" />
        <style>.nav { display: none; }</style>
      </head>
      <body>
        <nav>Skip navigation links here in menu</nav>
        <article>
          <p>Chennai is the capital city of the Indian state of Tamil Nadu on the Coromandel Coast.</p>
          <p>It is a major cultural, economic, and educational center in South India.</p>
        </article>
      </body>
    </html>
    """
    title, pub_date, blocks = extract_text_from_html(html)
    assert title == "Chennai Overview - Reference"
    assert pub_date == "2026-05-01T00:00:00Z"
    assert any("Tamil Nadu" in b for b in blocks)
    assert all("Skip navigation" not in b for b in blocks)

    class _FakeResp:
        status_code = 200
        headers = {"Content-Type": "text/html; charset=utf-8"}
        text = html

        def raise_for_status(self) -> None:
            return None

    class _FakeSession(requests.Session):
        def request(self, method, url, **kwargs):  # type: ignore[override]
            return _FakeResp()

    page = fetch_and_extract_page(
        WebSearchResult(
            url="https://en.wikipedia.org/wiki/Chennai",
            title="Chennai",
            snippet="Short snippet",
            provider_name="mock",
        ),
        session=_FakeSession(),
    )
    assert page.is_snippet_only is False
    assert page.fetch_error is None
    assert any("Tamil Nadu" in p for p in page.passages)
    assert len(page.document_hash) == 64


def test_fetch_handles_unavailable_pages_and_rate_limits() -> None:
    class _FailingSession(requests.Session):
        def __init__(self, status_code: int) -> None:
            super().__init__()
            self._status = status_code

        def request(self, method, url, **kwargs):  # type: ignore[override]
            resp = requests.Response()
            resp.status_code = self._status
            resp.url = url
            if self._status == 429:
                return resp
            resp.raise_for_status()
            return resp

    page_404 = fetch_and_extract_page(
        WebSearchResult(
            url="https://example.org/missing",
            title="Missing",
            snippet="",
            provider_name="mock",
        ),
        session=_FailingSession(404),
    )
    assert page_404.passages == []
    assert page_404.fetch_error is not None

    with pytest.raises(WebSearchRateLimitError):
        from modules.web_search import _request_with_retries

        _request_with_retries(
            _FailingSession(429),
            "GET",
            "https://example.org/rate-limited",
            max_retries=0,
        )


def test_search_provider_factory_reads_env_vars_without_hardcoding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    monkeypatch.delenv("WEB_SEARCH_PROVIDER", raising=False)

    # Without paid API keys, defaults cleanly to key-free Wikipedia provider.
    assert create_search_provider("auto").provider_name == "wikipedia"

    with pytest.raises(WebSearchError):
        create_search_provider("tavily")

    monkeypatch.setenv("TAVILY_API_KEY", "test-env-token-value")
    assert create_search_provider("auto").provider_name == "tavily"


def test_evidence_quality_ranking_and_syndication_detection() -> None:
    high_cred = assess_source_credibility("https://www.nih.gov/heart", "NIH", "External Web")
    low_cred = assess_source_credibility("https://random.reddit.com/r/ask", "Reddit", "External Web")
    assert high_cred > low_cred

    recent_fresh = assess_freshness("2026-12-01T00:00:00+00:00")
    old_fresh = assess_freshness("2010-01-01T00:00:00+00:00")
    undated_fresh = assess_freshness(None)
    assert recent_fresh > old_fresh
    assert undated_fresh == pytest.approx(0.50)

    q_high = compute_evidence_quality_score(0.75, high_cred, recent_fresh, is_snippet_only=False)
    q_low = compute_evidence_quality_score(0.75, low_cred, old_fresh, is_snippet_only=True)
    assert q_high > q_low

    class _Item:
        def __init__(self, eid: str, text: str) -> None:
            self.evidence_id = eid
            self.evidence_text = text
            self.evidence_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    items = [
        _Item(
            "WEB-1",
            "Chennai is the capital city of the Indian state of Tamil Nadu on the Bay of Bengal.",
        ),
        _Item(
            "WEB-2",
            "Chennai is the capital city of the Indian state of Tamil Nadu along the Bay of Bengal.",
        ),
    ]
    dup_map = detect_syndicated_or_duplicate_sources(items, shingle_threshold=0.65)
    assert dup_map["WEB-1"] is None
    assert dup_map["WEB-2"] == "WEB-1"


def test_iterative_retrieval_triggers_second_query_when_first_insufficient() -> None:
    class _IterativeProvider(BaseWebSearchProvider):
        provider_name = "iterative_mock"

        def __init__(self) -> None:
            self.calls: List[str] = []

        def search(self, query: str, max_results: int = 5) -> List[WebSearchResult]:
            self.calls.append(query)
            if len(self.calls) == 1:
                # First query returns nothing.
                return []
            return [
                WebSearchResult(
                    url="https://en.wikipedia.org/wiki/Heart",
                    title="Heart",
                    snippet="The human heart pumps blood.",
                    provider_name=self.provider_name,
                    publication_date="2026-11-01T00:00:00Z",
                    raw_content=(
                        "The human heart is a muscular organ that pumps blood through the blood "
                        "vessels of the circulatory system."
                    ),
                )
            ]

    provider = _IterativeProvider()
    res = retrieve_hybrid_evidence_for_claim(
        "The human heart pumps blood.",
        claim_id="CLM-ITER-1",
        web_search_provider=provider,
        max_search_iterations=3,
    )
    assert res.has_evidence is True
    assert res.retrieval_origin == ORIGIN_EXTERNAL_WEB
    assert res.iterations_run == 2
    assert len(res.queries_attempted) == 2
    assert res.evidence_records[0].source_url == "https://en.wikipedia.org/wiki/Heart"


def test_open_domain_multidomain_claims_hybrid_and_nli_pipeline(tmp_path: Path) -> None:
    """
    Tests mixed local + open-domain claims including true claims across domains,
    a deliberately false claim, and an unverifiable claim.
    """
    text = (
        "Chennai is located in Tamil Nadu. "
        "The Eiffel Tower is located in Paris. "
        "The Earth revolves around the Sun. "
        "Python is a programming language. "
        "The human heart pumps blood. "
        "Chennai is located in Australia. "
        "Zorgon-9 is the capital of Fictionalia."
    )
    preprocessed = preprocess_text(text, source_platform="TestSuite")
    extraction = extract_claims(preprocessed)
    assert len(extraction.claims) == 7

    web_provider = _MockOpenDomainSearchProvider(
        {
            "Chennai": [
                WebSearchResult(
                    url="https://en.wikipedia.org/wiki/Chennai",
                    title="Chennai",
                    snippet="Capital of Tamil Nadu.",
                    provider_name="mock_web",
                    publication_date="2026-11-15T00:00:00Z",
                    raw_content=(
                        "Chennai is the capital city of the Indian state of Tamil Nadu. "
                        "Located on the Coromandel Coast off the Bay of Bengal, Chennai is India's sixth-most populous city."
                    ),
                )
            ],
            "Python": [
                WebSearchResult(
                    url="https://www.python.org/doc/essays/blurb/",
                    title="What is Python?",
                    snippet="Python programming language.",
                    provider_name="mock_web",
                    publication_date="2026-10-01T00:00:00Z",
                    raw_content=(
                        "Python is an interpreted, object-oriented, high-level programming language "
                        "with dynamic semantics."
                    ),
                )
            ],
            "heart": [
                WebSearchResult(
                    url="https://www.nih.gov/health/heart",
                    title="How the Heart Works",
                    snippet="The human heart pumps blood.",
                    provider_name="mock_web",
                    publication_date="2026-09-10T00:00:00Z",
                    raw_content=(
                        "The human heart is a vital organ that pumps blood throughout the body via "
                        "the circulatory system, supplying oxygen and nutrients."
                    ),
                )
            ],
        }
    )

    evidence_batch = retrieve_hybrid_evidence_for_claims(
        extraction.claims,
        web_search_provider=web_provider,
        top_k=2,
    )

    by_text = {r.claim_text: r for r in evidence_batch.results}

    # Local curated claims stay Local without external lookup.
    assert by_text["The Eiffel Tower is located in Paris."].retrieval_origin == ORIGIN_LOCAL
    assert by_text["The Earth revolves around the Sun."].retrieval_origin == ORIGIN_LOCAL

    # Non-local open-domain claims trigger External Web automatically.
    assert by_text["Chennai is located in Tamil Nadu."].retrieval_origin == ORIGIN_EXTERNAL_WEB
    assert by_text["Python is a programming language."].retrieval_origin == ORIGIN_EXTERNAL_WEB
    assert by_text["The human heart pumps blood."].retrieval_origin == ORIGIN_EXTERNAL_WEB
    assert by_text["Chennai is located in Australia."].retrieval_origin == ORIGIN_EXTERNAL_WEB

    # Unverifiable claim finds no reliable evidence.
    unverifiable_ev = by_text["Zorgon-9 is the capital of Fictionalia."]
    assert unverifiable_ev.has_evidence is False
    assert unverifiable_ev.status == NO_EVIDENCE_FOUND_MESSAGE

    nli_backend = _MockNLIBackend(
        [
            ("Tamil Nadu", "Chennai is located in Tamil Nadu", (0.96, 0.01, 0.03, NLI_ENTAILMENT)),
            ("Paris", "The Eiffel Tower is located in Paris", (0.95, 0.01, 0.04, NLI_ENTAILMENT)),
            ("Earth orbits the Sun", "The Earth revolves around the Sun", (0.92, 0.02, 0.06, NLI_ENTAILMENT)),
            ("programming language", "Python is a programming language", (0.97, 0.01, 0.02, NLI_ENTAILMENT)),
            ("pumps blood", "The human heart pumps blood", (0.96, 0.01, 0.03, NLI_ENTAILMENT)),
            ("Tamil Nadu", "Chennai is located in Australia", (0.01, 0.97, 0.02, NLI_CONTRADICTION)),
        ]
    )

    ver_batch = verify_claims_against_evidence(
        extraction.claims,
        evidence_batch,
        backend=nli_backend,
    )
    ver_by_text = {r.claim_text: r for r in ver_batch.results}

    assert ver_by_text["Chennai is located in Tamil Nadu."].overall_status == STATUS_SUPPORTED
    assert ver_by_text["The Eiffel Tower is located in Paris."].overall_status == STATUS_SUPPORTED
    assert ver_by_text["The Earth revolves around the Sun."].overall_status == STATUS_SUPPORTED
    assert ver_by_text["Python is a programming language."].overall_status == STATUS_SUPPORTED
    assert ver_by_text["The human heart pumps blood."].overall_status == STATUS_SUPPORTED
    assert ver_by_text["Chennai is located in Australia."].overall_status == STATUS_CONTRADICTED
    assert ver_by_text["Zorgon-9 is the capital of Fictionalia."].overall_status == STATUS_UNVERIFIED

    # Persist to SQLite and verify append-only historical provenance across two runs.
    db_file = tmp_path / "test_provenance.db"
    count_run1 = persist_verification_run(
        preprocessed, extraction, evidence_batch, ver_batch, db_path=db_file
    )
    count_run2 = persist_verification_run(
        preprocessed, extraction, evidence_batch, ver_batch, db_path=db_file
    )
    assert count_run1 >= 7
    assert count_run2 == count_run1

    history = get_historical_verifications(db_path=db_file, limit=100)
    assert len(history) == count_run1 + count_run2
    origins_logged = {row["retrieval_origin"] for row in history if row["retrieval_origin"]}
    assert ORIGIN_LOCAL in origins_logged
    assert ORIGIN_EXTERNAL_WEB in origins_logged

    chennai_claim_id = ver_by_text["Chennai is located in Tamil Nadu."].claim_id
    chennai_snapshots = get_persisted_evidence(claim_id=chennai_claim_id, db_path=db_file)
    assert len(chennai_snapshots) >= 2
    assert chennai_snapshots[0]["source_url"] == "https://en.wikipedia.org/wiki/Chennai"
    assert len(chennai_snapshots[0]["evidence_hash"]) == 64
