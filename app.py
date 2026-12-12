"""
Streamlit Verification Dashboard (`app.py`) — Milestone 4

Provides the user interface for submitting pasted AI-generated responses,
running Module 1 (Input Processing), Module 2 (Atomic Claim Extraction),
Module 3 (Evidence Retrieval), and Module 4 (NLI-Based Claim Verification),
and inspecting extracted claims, retrieved local evidence, and NLI results
per Claim ID.

All processing, retrieval, and NLI verification logic lives inside `modules/`.
"""

from __future__ import annotations

from dataclasses import asdict
import pandas as pd
import streamlit as st

from modules.claim_extraction import (
    ClaimExtractionError,
    ClaimExtractionResult,
    extract_claims,
)
from modules.evidence_retrieval import (
    BatchEvidenceRetrievalResult,
    DEFAULT_MAX_SEARCH_ITERATIONS,
    DEFAULT_MIN_SIMILARITY,
    EvidenceRetrievalError,
    NO_EVIDENCE_FOUND_MESSAGE,
    retrieve_evidence_for_claims,
)
from modules.hallucination_detection import (
    BatchVerificationResult,
    DEFAULT_MIN_NLI_SCORE,
    DEFAULT_NLI_MODEL,
    NLIModelUnavailableError,
    NLIVerificationError,
    STATUS_CONFLICTING,
    STATUS_CONTRADICTED,
    STATUS_SUPPORTED,
    STATUS_UNVERIFIED,
    verify_claims_against_evidence,
)
from modules.preprocessing import (
    PreprocessedInput,
    PreprocessingError,
    preprocess_text,
)
from modules.provenance import (
    get_historical_verifications,
    persist_verification_run,
)


SAMPLE_INPUTS = {
    "None (Paste custom text)": "",
    "Sample 1: Multi-paragraph Astronomy & History": (
        "Sure, here is a summary of key facts about the solar system and space exploration!\n\n"
        "The Earth orbits the Sun at an average distance of approximately 149.6 million kilometers. "
        "Mars has two small moons named Phobos and Deimos. "
        "In my opinion, Mars is the most fascinating planet for future exploration.\n\n"
        "NASA's Apollo 11 mission landed the first humans on the Moon in July 1969. "
        "Neil Armstrong and Buzz Aldrin walked on the lunar surface during that mission. "
        "Would you like to learn more about other Apollo missions?"
    ),
    "Sample 2: Mixed Facts, Opinions & Bullet Points": (
        "Here is an overview of Python and web standards:\n\n"
        "- Python 3.11 was released in October 2022 and introduced significant speed improvements.\n"
        "- The HTTP protocol was originally developed by Tim Berners-Lee at CERN.\n"
        "- I think Python is the best programming language for beginners.\n\n"
        "Can you share which topic you want to explore next? Hope this helps!"
    ),
    "Sample 3: Open-Domain Geography & Biology": (
        "Chennai is located in Tamil Nadu. "
        "The human heart pumps blood through the circulatory system. "
        "Python is a programming language."
    ),
}


def _configure_page() -> None:
    st.set_page_config(
        page_title="Provenance-Aware AI Verification System",
        page_icon="🔍",
        layout="wide",
    )


def _render_sidebar() -> tuple[str, str, int, float, bool, str, int, str, float, bool]:
    """Render sidebar controls and module status overview."""
    st.sidebar.header("Session Configuration")

    source_platform = st.sidebar.selectbox(
        "Generating AI Platform (Metadata)",
        options=["Unspecified", "ChatGPT", "Claude", "Gemini", "Perplexity", "Other"],
        index=0,
        help="Recorded for input provenance traceability.",
    )

    sample_choice = st.sidebar.selectbox(
        "Load Sample Input (Optional)",
        options=list(SAMPLE_INPUTS.keys()),
        index=0,
    )

    top_k = st.sidebar.slider(
        "Max Evidence Passages per Claim (top_k)",
        min_value=1,
        max_value=5,
        value=3,
        help="Maximum evidence passages retrieved independently for each Claim ID.",
    )

    min_similarity = st.sidebar.slider(
        "Minimum Relevance Threshold",
        min_value=0.0,
        max_value=1.0,
        value=DEFAULT_MIN_SIMILARITY,
        step=0.05,
        help=(
            "Minimum combined relevance score required after focal entity-anchor and "
            "content-term coverage gates. Claims with no passing passage return "
            "'No Evidence Found'."
        ),
    )

    st.sidebar.divider()
    st.sidebar.subheader("Open-Domain Web Search (Hybrid)")

    enable_web_search = st.sidebar.checkbox(
        "Enable External Web Search Fallback",
        value=True,
        help="Automatically queries external web sources when local curated evidence is absent or insufficient.",
    )
    web_provider_name = st.sidebar.selectbox(
        "External Search Provider",
        options=["auto", "wikipedia", "tavily", "serper", "brave"],
        index=0,
        help=(
            "'auto' uses TAVILY_API_KEY / SERPER_API_KEY / BRAVE_API_KEY from environment "
            "variables if configured, otherwise falls back to the open Wikipedia API."
        ),
    )
    max_search_iterations = st.sidebar.slider(
        "Max Iterative Search Queries",
        min_value=1,
        max_value=3,
        value=DEFAULT_MAX_SEARCH_ITERATIONS,
        help="Maximum query reformulation iterations per claim when initial evidence is insufficient.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("NLI Verification Settings (Module 4)")

    nli_preset = st.sidebar.selectbox(
        "Pretrained NLI Model",
        options=[
            DEFAULT_NLI_MODEL,
            "cross-encoder/nli-deberta-v3-base",
            "roberta-large-mnli",
            "Custom...",
        ],
        index=0,
        help="Pretrained Hugging Face NLI model used to classify Entailment, Contradiction, and Neutral.",
    )
    if nli_preset == "Custom...":
        nli_model_name = st.sidebar.text_input(
            "Custom Hugging Face NLI Model ID",
            value=DEFAULT_NLI_MODEL,
        ).strip() or DEFAULT_NLI_MODEL
    else:
        nli_model_name = nli_preset

    min_nli_score = st.sidebar.slider(
        "Minimum NLI Decision Score",
        min_value=0.34,
        max_value=0.95,
        value=DEFAULT_MIN_NLI_SCORE,
        step=0.05,
        help=(
            "Minimum Entailment/Contradiction probability required to mark a passage "
            "decisive for Supported, Contradicted, or Conflicting status."
        ),
    )

    persist_history = st.sidebar.checkbox(
        "Persist Provenance History (SQLite)",
        value=True,
        help="Appends claim, evidence, source URL, hash, and verification records to data/provenance.db.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Architecture Status (Open-Domain)")
    st.sidebar.markdown(
        """
        - **Module 1 (Preprocessing):** Active
        - **Module 2 (Claim Extraction):** Active (Atomic clause-level)
        - **Module 3 (Hybrid Retrieval):** Active (Local + External Web)
        - **Module 4 (NLI Verification):** Active (Pretrained NLI)
        - **Module 5 (Evidence Quality):** Active (Credibility & syndication)
        - **Module 6 (Provenance SQLite):** Active (Append-only history)
        - **Module 7 (Dynamic Monitoring):** Planned
        """
    )

    return (
        source_platform,
        SAMPLE_INPUTS[sample_choice],
        top_k,
        min_similarity,
        enable_web_search,
        web_provider_name,
        max_search_iterations,
        nli_model_name,
        min_nli_score,
        persist_history,
    )


def _render_metrics(
    preprocessed: PreprocessedInput,
    extraction: ClaimExtractionResult,
) -> None:
    """Display top-level processing and extraction metrics."""
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Paragraphs", len(preprocessed.paragraphs))
    col2.metric("Total Sentences", extraction.total_sentences)
    col3.metric("Extracted Claims", len(extraction.claims))
    col4.metric("Filtered Out", len(extraction.filtered_sentences))
    col5.metric("Unverified Claims", len(extraction.claims))


def _render_claims_tab(extraction: ClaimExtractionResult) -> None:
    """Display extracted claims with unique IDs and preserved original sentences."""
    st.subheader("Extracted Factual Claim Candidates")
    if not extraction.claims:
        st.info(
            "No factual claim candidates were extracted from the input. "
            "Check the 'Filtered Sentences' tab to inspect why sentences were excluded."
        )
        return

    rows = []
    for claim in extraction.claims:
        rows.append(
            {
                "Claim ID": claim.claim_id,
                "Paragraph #": claim.paragraph_index,
                "Sentence #": claim.sentence_index,
                "Claim Text": claim.claim_text,
                "Original Sentence": claim.original_sentence,
                "Status": claim.verification_status,
                "Claim SHA-256 (12)": claim.claim_hash[:12],
            }
        )

    df_claims = pd.DataFrame(rows)
    st.dataframe(df_claims, width="stretch", hide_index=True)

    csv_data = df_claims.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Extracted Claims (CSV)",
        data=csv_data,
        file_name="extracted_claims_milestone1.csv",
        mime="text/csv",
    )


def _render_filtered_tab(extraction: ClaimExtractionResult) -> None:
    """Display excluded non-claim sentences with transparent exclusion reasons."""
    st.subheader("Filtered Non-Claim Sentences (Audit Log)")
    if not extraction.filtered_sentences:
        st.info("No sentences were filtered out as questions, opinions, or filler.")
        return

    rows = [
        {
            "Sentence ID": item.sentence_id,
            "Paragraph #": item.paragraph_index,
            "Sentence #": item.sentence_index,
            "Original Sentence": item.original_sentence,
            "Exclusion Reason": item.exclusion_reason,
            "Rule Explanation": item.explanation,
        }
        for item in extraction.filtered_sentences
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _render_traceability_tab(
    preprocessed: PreprocessedInput,
    extraction: ClaimExtractionResult,
) -> None:
    """Display preserved raw input, hash metadata, and segmented paragraphs."""
    st.subheader("Input Traceability Record")

    meta_col1, meta_col2 = st.columns(2)
    with meta_col1:
        st.text_input("Input SHA-256", value=preprocessed.input_hash, disabled=True)
        st.text_input("Source Platform", value=preprocessed.source_platform, disabled=True)
    with meta_col2:
        st.text_input("Tokenizer Backend", value=preprocessed.tokenizer_backend, disabled=True)
        st.text_input("Processed Timestamp (UTC)", value=preprocessed.created_at_utc, disabled=True)

    st.markdown("**Preserved Original AI-Generated Text (Verbatim)**")
    st.text_area(
        "Verbatim Original Input",
        value=preprocessed.original_text,
        height=160,
        disabled=True,
        label_visibility="collapsed",
    )

    st.markdown("**Segmented Paragraphs**")
    for idx, para in enumerate(preprocessed.paragraphs, start=1):
        st.markdown(f"**Paragraph {idx}:** {para}")

    with st.expander("Raw JSON Payload Preview"):
        st.json(
            {
                "input_hash": preprocessed.input_hash,
                "source_platform": preprocessed.source_platform,
                "tokenizer_backend": preprocessed.tokenizer_backend,
                "created_at_utc": preprocessed.created_at_utc,
                "claims": [asdict(c) for c in extraction.claims],
                "filtered_sentences": [asdict(f) for f in extraction.filtered_sentences],
            }
        )


def _render_evidence_retrieval_section(
    extraction: ClaimExtractionResult,
    evidence_batch: BatchEvidenceRetrievalResult,
) -> None:
    """Display retrieved local/external evidence and no-evidence results per Claim ID."""
    st.divider()
    st.header("Hybrid Evidence Retrieval (Module 3)")
    st.caption(
        "Queries the curated local corpus first and automatically falls back to iterative "
        "external web search when local evidence is absent or insufficient. "
        "Passages are ranked by semantic relevance, source credibility, freshness, and full-text completeness."
    )

    if not extraction.claims:
        st.info("No extracted claims are available for evidence retrieval.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Claims Evaluated", evidence_batch.total_claims)
    m2.metric("Relevant Evidence Found", evidence_batch.claims_with_evidence)
    m3.metric("No Evidence Found", evidence_batch.claims_without_evidence)
    m4.metric("Local Corpus Passages", evidence_batch.corpus_passage_count)

    web_desc = (
        f"Enabled (`{evidence_batch.web_provider_name}`)"
        if evidence_batch.web_search_enabled and evidence_batch.web_provider_name
        else ("Enabled (Unavailable)" if evidence_batch.web_search_enabled else "Disabled")
    )
    st.caption(
        f"Retriever Backend: `{evidence_batch.retrieval_method}` | "
        f"External Web Search: {web_desc} | "
        f"Minimum Relevance Threshold: `{evidence_batch.min_similarity_threshold:.2f}` | "
        f"Batch Retrieval Timestamp (UTC): `{evidence_batch.retrieval_timestamp_utc}`"
    )

    for claim in extraction.claims:
        claim_result = evidence_batch.get_result_for_claim(claim.claim_id)
        with st.container(border=True):
            origin_label = claim_result.retrieval_origin if claim_result is not None else "None"
            st.markdown(
                f"**Claim ID:** `{claim.claim_id}` &nbsp;|&nbsp; "
                f"**Retrieval Method:** `{origin_label}`"
            )
            st.markdown(f"**Claim Text:** {claim.claim_text}")

            if claim_result is None or not claim_result.has_evidence:
                msg = claim_result.status if claim_result is not None else NO_EVIDENCE_FOUND_MESSAGE
                ts = claim_result.retrieval_timestamp_utc if claim_result is not None else ""
                threshold = (
                    claim_result.min_similarity_threshold
                    if claim_result is not None
                    else evidence_batch.min_similarity_threshold
                )
                stop_note = claim_result.stop_reason if claim_result is not None else ""
                st.warning(
                    f"**{msg}** — No reliable local or external evidence passed relevance filtering "
                    f"(threshold `{threshold:.2f}`, Retrieval Timestamp UTC: `{ts}`). {stop_note}"
                )
                if claim_result is not None and claim_result.queries_attempted:
                    st.caption(f"Queries attempted: `{'` | `'.join(claim_result.queries_attempted)}`")
                if claim_result is not None and claim_result.web_search_errors:
                    st.caption(f"Search/Fetch notices: {'; '.join(claim_result.web_search_errors[:3])}")
                continue

            st.success(
                f"Relevant Evidence Retrieved ({len(claim_result.evidence_records)} "
                f"passage{'s' if len(claim_result.evidence_records) != 1 else ''}) via **{claim_result.retrieval_origin}**."
            )
            if claim_result.queries_attempted:
                st.caption(
                    f"Iterative search ({claim_result.iterations_run} iteration(s)): "
                    f"`{'` -> `'.join(claim_result.queries_attempted)}` | {claim_result.stop_reason}"
                )

            evidence_rows = [
                {
                    "Evidence ID": rec.evidence_id,
                    "Claim ID": rec.claim_id,
                    "Retrieval Method": rec.retrieval_origin,
                    "Evidence Text": rec.evidence_text,
                    "Source Name": rec.source_name,
                    "Source URL": rec.source_url,
                    "Source Reference": rec.source_reference,
                    "Publication Date": rec.publication_date or "N/A",
                    "Quality Score": rec.quality_score,
                    "Relevance Score": rec.similarity_score,
                    "Credibility": rec.credibility_score,
                    "Evidence Version": rec.evidence_version,
                    "SHA-256 Evidence Hash": rec.evidence_hash,
                    "Retrieval Timestamp (UTC)": rec.retrieval_timestamp_utc,
                }
                for rec in claim_result.evidence_records
            ]
            st.dataframe(
                pd.DataFrame(evidence_rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Source URL": st.column_config.LinkColumn(
                        "Source URL",
                        display_text="Open Source",
                    ),
                },
            )

            clickable_sources = [
                f"[{rec.source_name}]({rec.source_url})"
                for rec in claim_result.evidence_records
                if rec.source_url
            ]
            if clickable_sources:
                st.markdown("**Clickable Web Sources:** " + " &nbsp;|&nbsp; ".join(dict.fromkeys(clickable_sources)))


def _render_status_banner(status: str, message: str) -> None:
    """Render distinct visual labels for Supported, Contradicted, Conflicting, and Unverified."""
    if status == STATUS_SUPPORTED:
        st.success(f"**Overall Claim Status: {STATUS_SUPPORTED}** — {message}")
    elif status == STATUS_CONTRADICTED:
        st.error(f"**Overall Claim Status: {STATUS_CONTRADICTED}** — {message}")
    elif status == STATUS_CONFLICTING:
        st.warning(f"**Overall Claim Status: {STATUS_CONFLICTING}** — {message}")
    else:
        st.info(f"**Overall Claim Status: {STATUS_UNVERIFIED}** — {message}")


def _render_nli_verification_section(
    extraction: ClaimExtractionResult,
    verification_batch: BatchVerificationResult | None,
    verification_error: str | None,
    nli_model_name: str,
) -> None:
    """Display NLI-Based Claim Verification (Module 4) results per Claim ID."""
    st.divider()
    st.header("NLI-Based Claim Verification (Module 4)")
    st.caption(
        "Evaluates each extracted claim against retrieved evidence using a pretrained "
        "Natural Language Inference (NLI) model. NLI scores reflect premise-hypothesis "
        "model probabilities relative to retrieved passages, not real-world truth guarantees."
    )

    if not extraction.claims:
        st.info("No extracted claims are available for NLI verification.")
        return

    if verification_error:
        st.error(
            f"**NLI Model Unavailable (`{nli_model_name}`):** {verification_error}\n\n"
            "All claims remain **Unverified**. Module 4 never falls back to keyword "
            "matching or fabricated NLI scores. Install `transformers`, `torch`, and "
            "`sentencepiece` and ensure the pretrained model is accessible locally or online."
        )
        return

    if verification_batch is None:
        st.info("NLI verification has not run for the current claims yet.")
        return

    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Claims Verified", verification_batch.total_claims)
    s2.metric(STATUS_SUPPORTED, verification_batch.supported_count)
    s3.metric(STATUS_CONTRADICTED, verification_batch.contradicted_count)
    s4.metric(STATUS_CONFLICTING, verification_batch.conflicting_count)
    s5.metric(STATUS_UNVERIFIED, verification_batch.unverified_count)

    st.caption(
        f"NLI Model: `{verification_batch.model_name}` | "
        f"Model Version: `{verification_batch.model_version}` | "
        f"Min Decision Score: `{verification_batch.min_label_score:.2f}` | "
        f"Verification Timestamp (UTC): `{verification_batch.verification_timestamp_utc}`"
    )

    summary_rows = []
    for claim in extraction.claims:
        res = verification_batch.get_result_for_claim(claim.claim_id)
        if res is None:
            continue

        with st.container(border=True):
            st.markdown(f"**Claim ID:** `{res.claim_id}`")
            st.markdown(f"**Claim Text:** {res.claim_text}")
            _render_status_banner(res.overall_status, res.status_reason)

            if res.conflicting_evidence_ids:
                st.warning(
                    f"Conflicting Evidence IDs: `{', '.join(res.conflicting_evidence_ids)}` "
                    "(tie is not broken by similarity score)."
                )

            if not res.evidence_assessments:
                st.caption(
                    f"Reason Unverified: {res.status_reason} | "
                    f"Model: `{res.model_name}` | Verification Timestamp (UTC): `{res.verification_timestamp_utc}`"
                )
                summary_rows.append(
                    {
                        "Claim ID": res.claim_id,
                        "Claim Text": res.claim_text,
                        "Evidence ID": "None",
                        "Retrieval Method": "None",
                        "Source Name": "N/A",
                        "Source URL": None,
                        "Evidence Text": "No reliable evidence available",
                        "Entailment Score": None,
                        "Contradiction Score": None,
                        "Neutral Score": None,
                        "Predicted Relationship": "N/A",
                        "Overall Claim Status": res.overall_status,
                        "Model Name": res.model_name,
                        "Verification Timestamp": res.verification_timestamp_utc,
                    }
                )
                continue

            claim_rows = []
            for item in res.evidence_assessments:
                row = {
                    "Claim ID": item.claim_id,
                    "Claim Text": item.claim_text,
                    "Evidence ID": item.evidence_id,
                    "Retrieval Method": item.retrieval_origin,
                    "Source Name": item.source_name,
                    "Source URL": item.source_url,
                    "Evidence Text": item.evidence_text,
                    "Entailment Score": item.entailment_score,
                    "Contradiction Score": item.contradiction_score,
                    "Neutral Score": item.neutral_score,
                    "Predicted Relationship": item.predicted_relationship,
                    "Overall Claim Status": res.overall_status,
                    "Model Name": item.model_name,
                    "Verification Timestamp": item.verification_timestamp_utc,
                    "Duplicate Passage": (
                        f"Duplicate/Syndicated of {item.duplicate_of_evidence_id}"
                        if item.is_duplicate_evidence
                        else "Independent"
                    ),
                }
                claim_rows.append(row)
                summary_rows.append(
                    {
                        k: v
                        for k, v in row.items()
                        if k != "Duplicate Passage"
                    }
                )

            st.dataframe(
                pd.DataFrame(claim_rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Source URL": st.column_config.LinkColumn(
                        "Source URL",
                        display_text="Open Source",
                    ),
                },
            )

    if summary_rows:
        with st.expander("Combined NLI Verification Table (All Claims & Evidence Pairs)"):
            st.dataframe(
                pd.DataFrame(summary_rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Source URL": st.column_config.LinkColumn(
                        "Source URL",
                        display_text="Open Source",
                    ),
                },
            )


def _render_provenance_history_section() -> None:
    """Display persisted historical verification records from SQLite."""
    st.divider()
    with st.expander("Historical Verification Provenance (SQLite Audit Trail)"):
        history_rows = get_historical_verifications(limit=50)
        if not history_rows:
            st.info("No historical verification records persisted yet.")
            return
        display_rows = [
            {
                "History ID": row["history_id"],
                "Claim ID": row["claim_id"],
                "Evidence ID": row["evidence_id"] or "None",
                "Retrieval Method": row["retrieval_origin"] or "None",
                "Source Name": row["source_name"] or "N/A",
                "Source URL": row["source_url"],
                "Overall Status": row["overall_status"],
                "Predicted Relationship": row["predicted_relationship"] or "N/A",
                "Evidence Version": row["evidence_version"] or "N/A",
                "Evidence SHA-256": row["evidence_hash"] or "N/A",
                "Model Name": row["model_name"] or "N/A",
                "Verification Timestamp (UTC)": row["verification_timestamp_utc"],
            }
            for row in history_rows
        ]
        st.dataframe(
            pd.DataFrame(display_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "Source URL": st.column_config.LinkColumn(
                    "Source URL",
                    display_text="Open Source",
                ),
            },
        )


def _run_nli_for_current_state(
    extraction: ClaimExtractionResult,
    evidence_batch: BatchEvidenceRetrievalResult,
    nli_model_name: str,
    min_nli_score: float,
) -> tuple[BatchVerificationResult | None, str | None]:
    """Run Module 4 NLI verification and capture unavailability cleanly."""
    try:
        verification_batch = verify_claims_against_evidence(
            extraction.claims,
            evidence_batch,
            model_name=nli_model_name,
            min_label_score=min_nli_score,
        )
        return verification_batch, None
    except (NLIModelUnavailableError, NLIVerificationError) as exc:
        return None, str(exc)


def main() -> None:
    _configure_page()
    (
        source_platform,
        sample_text,
        top_k,
        min_similarity,
        enable_web_search,
        web_provider_name,
        max_search_iterations,
        nli_model_name,
        min_nli_score,
        persist_history,
    ) = _render_sidebar()

    st.title("Provenance-Aware Dynamic AI Verification System")
    st.caption(
        "Open-domain verification layer for AI-generated content | "
        "Hybrid Retrieval (Local + External Web), Evidence Quality Ranking, NLI Verification & Provenance"
    )

    st.info(
        "Open-Domain Verification Pipeline: Modules 1–2 extract atomic factual claims, "
        "Module 3 retrieves local evidence and automatically falls back to iterative external "
        "web search when local evidence is insufficient, Module 4 evaluates claim-evidence pairs "
        "via pretrained NLI, and Module 6 records provenance in SQLite."
    )

    with st.form(key="verification_input_form"):
        raw_text = st.text_area(
            "Paste AI-Generated Text or Open-Domain Claims",
            value=sample_text,
            height=220,
            placeholder="Paste one or more factual claims from any subject area...",
        )
        submitted = st.form_submit_button(
            "Preprocess, Extract Claims, Retrieve Evidence & Verify (NLI)",
            type="primary",
        )

    evidence_params = (
        top_k,
        min_similarity,
        enable_web_search,
        web_provider_name,
        max_search_iterations,
    )
    current_nli_params = (nli_model_name, min_nli_score, evidence_params)

    if submitted:
        try:
            preprocessed = preprocess_text(raw_text, source_platform=source_platform)
            extraction = extract_claims(preprocessed)
            evidence_batch = retrieve_evidence_for_claims(
                extraction.claims,
                top_k=top_k,
                min_similarity=min_similarity,
                enable_web_search=enable_web_search,
                web_provider_name=web_provider_name,
                max_search_iterations=max_search_iterations,
            )
            verification_batch, verification_error = _run_nli_for_current_state(
                extraction,
                evidence_batch,
                nli_model_name,
                min_nli_score,
            )
            if persist_history:
                persist_verification_run(
                    preprocessed,
                    extraction,
                    evidence_batch,
                    verification_batch,
                )
            st.session_state["last_preprocessed"] = preprocessed
            st.session_state["last_extraction"] = extraction
            st.session_state["last_evidence"] = evidence_batch
            st.session_state["last_evidence_params"] = evidence_params
            st.session_state["last_verification"] = verification_batch
            st.session_state["last_verification_error"] = verification_error
            st.session_state["last_verification_params"] = current_nli_params
        except (PreprocessingError, ClaimExtractionError, EvidenceRetrievalError) as exc:
            st.error(f"Processing Error: {exc}")
            return
        except Exception as exc:  # pragma: no cover - defensive UI boundary
            st.error(f"Unexpected processing error: {exc}")
            return

    if (
        "last_preprocessed" in st.session_state
        and "last_extraction" in st.session_state
    ):
        preprocessed = st.session_state["last_preprocessed"]
        extraction = st.session_state["last_extraction"]
        evidence_batch = st.session_state.get("last_evidence")
        if (
            evidence_batch is None
            or st.session_state.get("last_evidence_params") != evidence_params
        ):
            evidence_batch = retrieve_evidence_for_claims(
                extraction.claims,
                top_k=top_k,
                min_similarity=min_similarity,
                enable_web_search=enable_web_search,
                web_provider_name=web_provider_name,
                max_search_iterations=max_search_iterations,
            )
            st.session_state["last_evidence"] = evidence_batch
            st.session_state["last_evidence_params"] = evidence_params

        if (
            "last_verification_params" not in st.session_state
            or st.session_state.get("last_verification_params") != current_nli_params
        ):
            verification_batch, verification_error = _run_nli_for_current_state(
                extraction,
                evidence_batch,
                nli_model_name,
                min_nli_score,
            )
            st.session_state["last_verification"] = verification_batch
            st.session_state["last_verification_error"] = verification_error
            st.session_state["last_verification_params"] = current_nli_params
        else:
            verification_batch = st.session_state.get("last_verification")
            verification_error = st.session_state.get("last_verification_error")

        st.divider()
        _render_metrics(preprocessed, extraction)

        tab_claims, tab_filtered, tab_trace = st.tabs(
            [
                f"Extracted Claims ({len(extraction.claims)})",
                f"Filtered Sentences ({len(extraction.filtered_sentences)})",
                "Original Input & Traceability",
            ]
        )
        with tab_claims:
            _render_claims_tab(extraction)
        with tab_filtered:
            _render_filtered_tab(extraction)
        with tab_trace:
            _render_traceability_tab(preprocessed, extraction)

        _render_evidence_retrieval_section(extraction, evidence_batch)
        _render_nli_verification_section(
            extraction,
            verification_batch,
            verification_error,
            nli_model_name,
        )

    _render_provenance_history_section()


if __name__ == "__main__":
    main()
