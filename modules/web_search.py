"""
Modular External Web Search & Content Extraction (`web_search.py`)

Provides a pluggable search-provider interface (`BaseWebSearchProvider`) for
open-domain claim verification without coupling the retrieval or NLI engines to
a single vendor:
- `TavilySearchProvider` (requires `TAVILY_API_KEY` env var)
- `SerperSearchProvider` (requires `SERPER_API_KEY` env var)
- `BraveSearchProvider` (requires `BRAVE_API_KEY` env var)
- `WikimediaSearchProvider` (open Wikipedia/MediaWiki API; no key required)

Also provides:
- Claim-driven search query generation (`generate_search_queries`) for iterative
  retrieval.
- Polite HTTP fetching with timeout/rate-limit/error handling and full-page
  HTML-to-passage extraction (`fetch_and_extract_page`, `extract_text_from_html`)
  so verification uses full webpage text rather than search snippets alone
  whenever accessible.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import urlparse

import requests


class WebSearchError(RuntimeError):
    """Raised when an external search provider or webpage fetch fails fatally."""


class WebSearchRateLimitError(WebSearchError):
    """Raised when an external search API or host returns HTTP 429 rate limits."""


DEFAULT_HTTP_TIMEOUT_SECONDS = 8.0
DEFAULT_MAX_PAGE_CHARS = 25_000
DEFAULT_USER_AGENT = (
    "ProvenanceAwareAIVerifier/1.0 (+https://github.com/research-verification; contact=local)"
)

_QUERY_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "very",
        "really",
        "approximately",
        "about",
        "generally",
        "actually",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_valid_http_url(url: str) -> bool:
    parsed = urlparse(url.strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


@dataclass(frozen=True)
class WebSearchResult:
    """Raw search hit returned by a modular web search provider."""

    url: str
    title: str
    snippet: str
    provider_name: str
    publication_date: Optional[str] = None
    raw_content: Optional[str] = None
    rank: int = 1


@dataclass(frozen=True)
class ExtractedWebPage:
    """Extracted full-text content and passages from a retrieved webpage."""

    url: str
    title: str
    full_text: str
    passages: List[str] = field(default_factory=list)
    publication_date: Optional[str] = None
    document_hash: str = ""
    retrieved_at_utc: str = ""
    is_snippet_only: bool = False
    fetch_error: Optional[str] = None


class _ReadableHTMLParser(HTMLParser):
    """Lightweight stdlib HTML parser extracting title, metadata dates, and body text."""

    _SKIP_TAGS = frozenset({"script", "style", "noscript", "svg", "nav", "footer", "aside", "form"})
    _BLOCK_TAGS = frozenset({"p", "article", "section", "li", "h1", "h2", "h3", "h4", "blockquote", "dd", "tr"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: List[str] = []
        self.publication_date: Optional[str] = None
        self._current_block: List[str] = []
        self.blocks: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if lower == "title":
            self._in_title = True
        elif lower == "meta":
            attr_map = {k.lower(): (v or "").strip() for k, v in attrs}
            key = (attr_map.get("property") or attr_map.get("name") or "").lower()
            content = attr_map.get("content", "").strip()
            if content and not self.publication_date and key in {
                "article:published_time",
                "article:modified_time",
                "og:updated_time",
                "pubdate",
                "publishdate",
                "dc.date.issued",
                "date",
            }:
                self.publication_date = content
        elif lower == "time" and not self.publication_date:
            attr_map = {k.lower(): (v or "").strip() for k, v in attrs}
            dt = attr_map.get("datetime", "")
            if dt:
                self.publication_date = dt
        elif lower in self._BLOCK_TAGS:
            self._flush_block()

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in self._SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if lower == "title":
            self._in_title = False
        elif lower in self._BLOCK_TAGS:
            self._flush_block()

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        cleaned = re.sub(r"\s+", " ", data)
        if not cleaned.strip():
            return
        if self._in_title:
            self.title_parts.append(cleaned.strip())
        else:
            self._current_block.append(cleaned.strip())

    def _flush_block(self) -> None:
        if self._current_block:
            joined = re.sub(r"\s+", " ", " ".join(self._current_block)).strip()
            if len(joined) >= 25:
                self.blocks.append(joined)
            self._current_block = []

    def finalize(self) -> tuple[str, List[str]]:
        self._flush_block()
        title = re.sub(r"\s+", " ", " ".join(self.title_parts)).strip()
        return title, self.blocks


def extract_text_from_html(html_content: str) -> tuple[str, Optional[str], List[str]]:
    """
    Parse raw HTML and return `(page_title, publication_date, paragraph_blocks)`.
    """
    parser = _ReadableHTMLParser()
    parser.feed(html_content)
    parser.close()
    title, blocks = parser.finalize()
    return title, parser.publication_date, blocks


def split_text_into_passages(
    text_blocks: Sequence[str] | str,
    *,
    max_passage_chars: int = 550,
    min_passage_chars: int = 30,
    max_passages: int = 12,
) -> List[str]:
    """
    Split extracted webpage text into coherent multi-sentence passages for
    semantic ranking and NLI evaluation.
    """
    if isinstance(text_blocks, str):
        raw_blocks = [b.strip() for b in re.split(r"\n{2,}", text_blocks) if b.strip()]
    else:
        raw_blocks = [b.strip() for b in text_blocks if b and b.strip()]

    passages: List[str] = []
    for block in raw_blocks:
        clean_block = re.sub(r"\s+", " ", block).strip()
        if len(clean_block) < min_passage_chars:
            continue

        if len(clean_block) <= max_passage_chars:
            passages.append(clean_block)
        else:
            sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", clean_block)
            buffer = ""
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                if not buffer:
                    buffer = sent
                elif len(buffer) + 1 + len(sent) <= max_passage_chars:
                    buffer = f"{buffer} {sent}"
                else:
                    if len(buffer) >= min_passage_chars:
                        passages.append(buffer)
                    buffer = sent
                if len(passages) >= max_passages:
                    break
            if buffer and len(buffer) >= min_passage_chars and len(passages) < max_passages:
                passages.append(buffer)

        if len(passages) >= max_passages:
            break

    return passages[:max_passages]


def generate_search_queries(claim_text: str, max_queries: int = 3) -> List[str]:
    """
    Generate ordered search queries from an atomic factual claim for iterative
    retrieval:
      1. Clean claim statement (preserves full relational context).
      2. Focused entity/content-term query (drops filler/hedges).
      3. Subject-predicate anchor query (shorter fallback for broader recall).
    """
    cleaned = re.sub(r"\s+", " ", claim_text.strip()).strip(" .!?")
    if not cleaned:
        return []

    queries: List[str] = [cleaned]

    raw_tokens = re.findall(r"[A-Za-z0-9]+(?:[.-][A-Za-z0-9]+)*", cleaned)
    content_tokens = [tok for tok in raw_tokens if tok.lower() not in _QUERY_STOPWORDS]
    if content_tokens:
        focused = " ".join(content_tokens)
        if focused.lower() != cleaned.lower():
            queries.append(focused)

    # Prioritized entities + leading content nouns/verbs for broader recall on retry.
    entity_tokens = [tok for tok in content_tokens if tok[0].isupper() or any(ch.isdigit() for ch in tok)]
    non_entity_tokens = [tok for tok in content_tokens if tok not in entity_tokens]
    if entity_tokens:
        broad_terms = entity_tokens[:4] + non_entity_tokens[:3]
        broad_query = " ".join(dict.fromkeys(broad_terms))
        if broad_query and broad_query.lower() not in {q.lower() for q in queries}:
            queries.append(broad_query)
    elif len(content_tokens) > 3:
        short_query = " ".join(content_tokens[:4])
        if short_query.lower() not in {q.lower() for q in queries}:
            queries.append(short_query)

    return queries[: max(1, max_queries)]


def _request_with_retries(
    session: requests.Session,
    method: str,
    url: str,
    *,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    max_retries: int = 2,
    **kwargs: Any,
) -> requests.Response:
    """Execute HTTP request with explicit rate-limit (429) and transient error handling."""
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            response = session.request(method, url, timeout=timeout, **kwargs)
            if response.status_code == 429:
                if attempt < max_retries:
                    retry_after = response.headers.get("Retry-After")
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else 0.5 * (attempt + 1)
                    time.sleep(min(delay, 2.0))
                    continue
                raise WebSearchRateLimitError(f"HTTP 429 rate limit exceeded for {url}")
            if response.status_code >= 500 and attempt < max_retries:
                time.sleep(0.3 * (attempt + 1))
                continue
            response.raise_for_status()
            return response
        except WebSearchRateLimitError:
            raise
        except requests.RequestException as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(0.25 * (attempt + 1))
                continue
            break

    raise WebSearchError(f"HTTP request failed for '{url}': {last_exc}")


def fetch_and_extract_page(
    search_result: WebSearchResult,
    *,
    session: Optional[requests.Session] = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    max_passages: int = 8,
) -> ExtractedWebPage:
    """
    Fetch the target webpage and extract full-text passages.

    Prefers full extracted page content (`raw_content` if supplied by the API
    or downloaded HTML body) over search-result snippets. If the page cannot be
    fetched, records the fetch error cleanly and falls back to `snippet` ONLY
    if the snippet is substantive, marking `is_snippet_only=True`.
    """
    retrieved_at = _utc_now_iso()
    if not _is_valid_http_url(search_result.url):
        return ExtractedWebPage(
            url=search_result.url,
            title=search_result.title,
            full_text="",
            passages=[],
            publication_date=search_result.publication_date,
            document_hash="",
            retrieved_at_utc=retrieved_at,
            is_snippet_only=True,
            fetch_error="Invalid or non-HTTP(S) URL.",
        )

    if search_result.raw_content and len(search_result.raw_content.strip()) >= 80:
        full_text = search_result.raw_content.strip()[:DEFAULT_MAX_PAGE_CHARS]
        passages = split_text_into_passages(full_text, max_passages=max_passages)
        return ExtractedWebPage(
            url=search_result.url,
            title=search_result.title,
            full_text=full_text,
            passages=passages,
            publication_date=search_result.publication_date,
            document_hash=_compute_sha256(full_text),
            retrieved_at_utc=retrieved_at,
            is_snippet_only=False,
            fetch_error=None,
        )

    active_session = session or requests.Session()
    headers = {"User-Agent": DEFAULT_USER_AGENT, "Accept": "text/html,application/xhtml+xml,text/plain"}

    try:
        resp = _request_with_retries(
            active_session,
            "GET",
            search_result.url,
            timeout=timeout,
            headers=headers,
        )
        content_type = resp.headers.get("Content-Type", "").lower()
        body = resp.text[:DEFAULT_MAX_PAGE_CHARS * 4]

        if "html" in content_type or "<html" in body[:500].lower():
            parsed_title, pub_date, blocks = extract_text_from_html(body)
            full_text = "\n\n".join(blocks)[:DEFAULT_MAX_PAGE_CHARS]
            passages = split_text_into_passages(blocks, max_passages=max_passages)
            title = parsed_title or search_result.title
            resolved_date = search_result.publication_date or pub_date
        else:
            full_text = re.sub(r"\s+", " ", body).strip()[:DEFAULT_MAX_PAGE_CHARS]
            passages = split_text_into_passages(full_text, max_passages=max_passages)
            title = search_result.title
            resolved_date = search_result.publication_date

        if passages:
            return ExtractedWebPage(
                url=search_result.url,
                title=title,
                full_text=full_text,
                passages=passages,
                publication_date=resolved_date,
                document_hash=_compute_sha256(full_text),
                retrieved_at_utc=retrieved_at,
                is_snippet_only=False,
                fetch_error=None,
            )
        fetch_err = "Page returned no extractable readable passages."
    except WebSearchError as exc:
        fetch_err = str(exc)

    # Page fetch failed or yielded no readable blocks: keep transparent error metadata.
    snippet = re.sub(r"\s+", " ", (search_result.snippet or "")).strip()
    if len(snippet) >= 40:
        return ExtractedWebPage(
            url=search_result.url,
            title=search_result.title,
            full_text=snippet,
            passages=[snippet],
            publication_date=search_result.publication_date,
            document_hash=_compute_sha256(snippet),
            retrieved_at_utc=retrieved_at,
            is_snippet_only=True,
            fetch_error=fetch_err,
        )

    return ExtractedWebPage(
        url=search_result.url,
        title=search_result.title,
        full_text="",
        passages=[],
        publication_date=search_result.publication_date,
        document_hash="",
        retrieved_at_utc=retrieved_at,
        is_snippet_only=True,
        fetch_error=fetch_err,
    )


class BaseWebSearchProvider(ABC):
    """Abstract modular interface for external web search providers."""

    provider_name: str = "base"

    @abstractmethod
    def search(self, query: str, max_results: int = 5) -> List[WebSearchResult]:
        """Execute a search query and return normalized `WebSearchResult` items."""


class TavilySearchProvider(BaseWebSearchProvider):
    """Tavily Search API provider (`TAVILY_API_KEY` env var)."""

    provider_name: str = "tavily"

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        session: Optional[requests.Session] = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    ) -> None:
        resolved_key = (api_key if api_key is not None else os.environ.get("TAVILY_API_KEY", "")).strip()
        if not resolved_key:
            raise WebSearchError("TAVILY_API_KEY environment variable is not set.")
        self._api_key = resolved_key
        self._session = session or requests.Session()
        self._timeout = timeout

    def search(self, query: str, max_results: int = 5) -> List[WebSearchResult]:
        payload = {
            "api_key": self._api_key,
            "query": query,
            "search_depth": "advanced",
            "max_results": max_results,
            "include_raw_content": True,
        }
        resp = _request_with_retries(
            self._session,
            "POST",
            "https://api.tavily.com/search",
            json=payload,
            timeout=self._timeout,
        )
        data = resp.json()
        results: List[WebSearchResult] = []
        for idx, item in enumerate(data.get("results", [])[:max_results], start=1):
            url = str(item.get("url", "")).strip()
            if not _is_valid_http_url(url):
                continue
            results.append(
                WebSearchResult(
                    url=url,
                    title=str(item.get("title", url)).strip(),
                    snippet=str(item.get("content", "")).strip(),
                    provider_name=self.provider_name,
                    publication_date=item.get("published_date"),
                    raw_content=item.get("raw_content") or item.get("content"),
                    rank=idx,
                )
            )
        return results


class SerperSearchProvider(BaseWebSearchProvider):
    """Google Serper API provider (`SERPER_API_KEY` env var)."""

    provider_name: str = "serper"

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        session: Optional[requests.Session] = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    ) -> None:
        resolved_key = (api_key if api_key is not None else os.environ.get("SERPER_API_KEY", "")).strip()
        if not resolved_key:
            raise WebSearchError("SERPER_API_KEY environment variable is not set.")
        self._api_key = resolved_key
        self._session = session or requests.Session()
        self._timeout = timeout

    def search(self, query: str, max_results: int = 5) -> List[WebSearchResult]:
        resp = _request_with_retries(
            self._session,
            "POST",
            "https://google.serper.dev/search",
            headers={"X-API-KEY": self._api_key, "Content-Type": "application/json"},
            json={"q": query, "num": max_results},
            timeout=self._timeout,
        )
        data = resp.json()
        results: List[WebSearchResult] = []
        for idx, item in enumerate(data.get("organic", [])[:max_results], start=1):
            url = str(item.get("link", "")).strip()
            if not _is_valid_http_url(url):
                continue
            results.append(
                WebSearchResult(
                    url=url,
                    title=str(item.get("title", url)).strip(),
                    snippet=str(item.get("snippet", "")).strip(),
                    provider_name=self.provider_name,
                    publication_date=item.get("date"),
                    raw_content=None,
                    rank=idx,
                )
            )
        return results


class BraveSearchProvider(BaseWebSearchProvider):
    """Brave Web Search API provider (`BRAVE_API_KEY` env var)."""

    provider_name: str = "brave"

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        session: Optional[requests.Session] = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    ) -> None:
        resolved_key = (api_key if api_key is not None else os.environ.get("BRAVE_API_KEY", "")).strip()
        if not resolved_key:
            raise WebSearchError("BRAVE_API_KEY environment variable is not set.")
        self._api_key = resolved_key
        self._session = session or requests.Session()
        self._timeout = timeout

    def search(self, query: str, max_results: int = 5) -> List[WebSearchResult]:
        resp = _request_with_retries(
            self._session,
            "GET",
            "https://api.search.brave.com/res/v1/web/search",
            headers={"X-Subscription-Token": self._api_key, "Accept": "application/json"},
            params={"q": query, "count": max_results},
            timeout=self._timeout,
        )
        data = resp.json()
        web_items = data.get("web", {}).get("results", [])
        results: List[WebSearchResult] = []
        for idx, item in enumerate(web_items[:max_results], start=1):
            url = str(item.get("url", "")).strip()
            if not _is_valid_http_url(url):
                continue
            results.append(
                WebSearchResult(
                    url=url,
                    title=str(item.get("title", url)).strip(),
                    snippet=str(item.get("description", "")).strip(),
                    provider_name=self.provider_name,
                    publication_date=item.get("page_age"),
                    raw_content=None,
                    rank=idx,
                )
            )
        return results


class WikimediaSearchProvider(BaseWebSearchProvider):
    """
    Open-domain Wikipedia / MediaWiki API search provider (no API key required).

    Queries MediaWiki's search + plaintext extract endpoints to retrieve real
    encyclopedic articles, canonical URLs, revision timestamps, and full article
    text extracts rather than snippets alone.
    """

    provider_name: str = "wikipedia"
    _API_URL = "https://en.wikipedia.org/w/api.php"

    def __init__(
        self,
        *,
        session: Optional[requests.Session] = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    ) -> None:
        self._session = session or requests.Session()
        self._timeout = timeout

    def search(self, query: str, max_results: int = 5) -> List[WebSearchResult]:
        headers = {"User-Agent": DEFAULT_USER_AGENT}
        search_resp = _request_with_retries(
            self._session,
            "GET",
            self._API_URL,
            headers=headers,
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": max_results,
                "format": "json",
            },
            timeout=self._timeout,
        )
        hits = search_resp.json().get("query", {}).get("search", [])
        if not hits:
            return []

        page_ids = [str(hit["pageid"]) for hit in hits[:max_results] if "pageid" in hit]
        if not page_ids:
            return []

        detail_resp = _request_with_retries(
            self._session,
            "GET",
            self._API_URL,
            headers=headers,
            params={
                "action": "query",
                "prop": "extracts|info|revisions",
                "inprop": "url",
                "rvprop": "timestamp",
                "explaintext": 1,
                "exintro": 0,
                "exchars": 6000,
                "pageids": "|".join(page_ids),
                "format": "json",
            },
            timeout=self._timeout,
        )
        pages_map = detail_resp.json().get("query", {}).get("pages", {})

        results: List[WebSearchResult] = []
        for idx, pid in enumerate(page_ids, start=1):
            page = pages_map.get(pid)
            if not page:
                continue
            url = str(page.get("fullurl", "")).strip()
            if not _is_valid_http_url(url):
                continue
            title = str(page.get("title", "")).strip()
            extract = str(page.get("extract", "")).strip()
            revisions = page.get("revisions") or []
            pub_date = revisions[0].get("timestamp") if revisions else None
            snippet_raw = re.sub(r"<[^>]+>", "", str(hits[idx - 1].get("snippet", ""))).strip()
            results.append(
                WebSearchResult(
                    url=url,
                    title=title,
                    snippet=snippet_raw,
                    provider_name=self.provider_name,
                    publication_date=pub_date,
                    raw_content=extract if extract else None,
                    rank=idx,
                )
            )
        return results


def create_search_provider(
    provider: str = "auto",
    *,
    session: Optional[requests.Session] = None,
) -> BaseWebSearchProvider:
    """
    Factory returning a configured `BaseWebSearchProvider`.

    In `"auto"` mode, checks `WEB_SEARCH_PROVIDER` env var first, then selects
    the first configured API key (`TAVILY_API_KEY`, `SERPER_API_KEY`,
    `BRAVE_API_KEY`), and falls back to `WikimediaSearchProvider` (no key
    required).
    """
    mode = (provider or "auto").strip().lower()
    if mode == "auto":
        env_choice = os.environ.get("WEB_SEARCH_PROVIDER", "").strip().lower()
        if env_choice and env_choice != "auto":
            mode = env_choice
        elif os.environ.get("TAVILY_API_KEY", "").strip():
            mode = "tavily"
        elif os.environ.get("SERPER_API_KEY", "").strip():
            mode = "serper"
        elif os.environ.get("BRAVE_API_KEY", "").strip():
            mode = "brave"
        else:
            mode = "wikipedia"

    if mode == "tavily":
        return TavilySearchProvider(session=session)
    if mode == "serper":
        return SerperSearchProvider(session=session)
    if mode == "brave":
        return BraveSearchProvider(session=session)
    if mode in {"wikipedia", "wikimedia"}:
        return WikimediaSearchProvider(session=session)

    raise WebSearchError(
        f"Unsupported web search provider '{provider}'. "
        "Choose 'auto', 'wikipedia', 'tavily', 'serper', or 'brave'."
    )
