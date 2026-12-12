# Research & Architecture Notes

**Project:** Provenance-Aware Dynamic AI Verification System for AI-Generated Content  
**Stage:** Open-Domain Hybrid Verification System (Modules 1–6 Active: Preprocessing, Atomic Extraction, Hybrid & Iterative Web Retrieval, NLI Verification, Source Quality/Independence, and SQLite Provenance)

> **Disclaimer on Novelty and Patentability:**  
> Nothing in this document claims that existing algorithms (such as cryptographic hashing, sentence segmentation, dense passage retrieval, or Natural Language Inference) are original inventions, nor does this document assert novelty or patentability of any proposed system mechanism. Formal prior-art searching and legal patentability analysis are required before making any inventiveness claims.

---

## 1. Existing Technologies Used

### Active in Open-Domain System (Modules 1–6)
- **Python 3.11:** Core runtime and typed dataclass-based module contracts.
- **Streamlit & Pandas:** Interactive research dashboard with clickable source URLs, Local vs. External Web origin indicators, and SQLite history inspection.
- **NLTK (`punkt` / `punkt_tab`) + Deterministic Regex Fallback:** Sentence segmentation with abbreviation/decimal protection.
- **SHA-256 (`hashlib`) & `uuid`:** Input, claim, passage, and full-document content hashing for lineage tracking.
- **Modular Web Search & HTML Extraction (`requests` + `html.parser`):** `BaseWebSearchProvider` abstraction supporting `TavilySearchProvider`, `SerperSearchProvider`, `BraveSearchProvider` (via environment variables), and `WikimediaSearchProvider`, plus full-webpage passage extraction and iterative query reformulation.
- **Sentence Transformers + TF-IDF Cosine Fallback (`numpy`):** Semantic/lexical scoring combined with entity-anchor gating, domain credibility tiering, freshness scoring, and 4-gram Jaccard syndication detection (`modules/source_analysis.py`).
- **Hugging Face Transformers & PyTorch (Pretrained NLI):** Configurable sequence-classification NLI backend (`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` default) with process-level caching.
- **SQLite (`sqlite3`):** Append-only historical verification provenance and evidence snapshot storage (`database/database.py` & `modules/provenance.py`).
- **Pytest:** Automated unit and integration verification across all modules.

### Planned for Milestone 7
- **Dynamic Evidence-Change Revalidation (`modules/revalidation.py`):** Hash-drift detection and selective re-verification over stored provenance graphs.
- **Plotly:** Interactive visualizations of claim statuses, source conflicts, and timeline histories.

---

## 2. Existing Techniques and Their Limitations

1. **Static One-Shot Fact-Checking Pipelines:**  
   Standard fact-checking tools verify a claim against a snapshot of knowledge at inference time and output a static label. Once published, they do not track whether the underlying evidence document later changed, was retracted, or was superseded by newer data.
2. **Naive Majority Voting Over Retrieved Sources:**  
   Counting how many URLs agree vs. disagree fails when multiple pages syndicate or mirror the same upstream press release or encyclopedia entry (the source-independence problem), or when older pages disagree with updated primary records.
3. **Opaque NLI Confidence Presentation:**  
   Presenting raw NLI softmax probabilities as "probability the claim is true" misleads users: an NLI score only measures model compatibility between a *specific premise* and a *hypothesis*, not real-world truth.
4. **Full-Corpus Re-Verification Costs:**  
   Re-running large embedding and NLI models over every historical claim whenever any source changes is computationally wasteful and obscures which specific evidence change invalidated a prior result.

---

## 3. Proposed Technical Mechanisms (Research Directions)

The architecture is being developed incrementally around five primary research directions:

### 3.1 Claim-Level Evidence Lineage
- Each extracted claim receives a persistent `claim_id` and normalized `claim_hash` linked back to the verbatim input (`input_hash`), paragraph/sentence coordinates, and original sentence text.
- In subsequent milestones, every verification verdict will bind to explicit `(evidence_id, evidence_version_id, passage, model_name, model_version)` tuples rather than storing only a final aggregate label.

### 3.2 Source Dependency Analysis
- Rather than unweighted source counting, Module 5 (`modules/source_analysis.py`) is structured to separate *support*, *contradiction*, and *insufficient* evidence while reserving fields for source independence checks (e.g., detecting near-duplicate syndicated text), source reliability tiers, and publication timestamps.

### 3.3 Version-Aware Evidence Tracking
- Evidence documents in `data/sample_evidence/` (and future external sources) will be tracked by cryptographic content hash (`SHA-256`) and monotonic `evidence_version_id` identifiers so each stored verification references the exact document state observed at `retrieval_timestamp_utc`.

### 3.4 Evidence-Change-Triggered Selective Re-Verification
- Module 7 (`modules/revalidation.py`) will compare current evidence document hashes against stored versions.
- When a document hash changes, lineage queries will identify *only* the subset of claims linked to that document and trigger selective re-verification for those claims, leaving unaffected claims untouched.

### 3.5 Tamper-Evident Verification History
- Re-verification will append new verification events rather than overwriting past records, preserving chronological audit trails.
- Future Milestone 5/6 work will evaluate hash-chaining verification records (linking each new provenance row to the previous row's digest) so retroactive alterations to historical verification logs are detectable.

---

## 4. Implementation Decisions (Open-Domain Upgrade)

1. **Strict Separation of UI and Processing Logic:**  
   `app.py` contains no NLP heuristics or database logic; all preprocessing and claim extraction reside in `modules/preprocessing.py` and `modules/claim_extraction.py` so modules can be unit-tested and reused by batch/CLI pipelines in later milestones.
2. **Offline-Safe Sentence Segmentation:**  
   `split_sentences` checks for locally cached NLTK `punkt_tab`/`punkt` data without triggering implicit runtime downloads, and falls back to an abbreviation- and decimal-protected regex splitter (`_regex_split_sentences`) so the app runs deterministically offline.
3. **Explainable Exclusion Audit Log:**  
   Instead of silently dropping questions, opinions, and AI assistant filler ("Sure, here is...", "Hope this helps!"), Module 2 outputs `FilteredSentence` records with explicit `exclusion_reason` and `explanation` fields for researcher inspection.
4. **Honest `Unverified` Default:**  
   In Milestone 1, every extracted claim defaults to `Unverified` (`DEFAULT_UNVERIFIED_STATUS`) rather than stubbing or mocking "Supported" outcomes.
5. **Conservative Atomic Clause Extraction (Module 2 Upgrade):**  
   Module 2 (`modules/claim_extraction.py`) was upgraded from single-sentence emission to conservative, rule-based atomic clause decomposition (`atomic_clause_heuristic_v2`). Before splitting on semicolons, coordinating conjunctions (`and`, `but`, `while`, `whereas`, `yet`, `so`), or serial independent clause commas, the extractor masks quotes, parentheticals, decimal/grouped numbers, and abbreviations (`Dr.`, `Prof.`, `U.S.`, etc.). Splits occur **only** when every resulting segment begins as an independent clause with an explicit subject preceding a finite verb (`_is_independent_clause` + `_has_subject_before_verb`). Compound subjects (`A and B did X`), compound predicates (`A did X and did Y`), compound objects, and ambiguous or dependent structures are intentionally preserved unsplit, and every atomic claim retains `original_sentence`, `source_sentence_id`, `clause_index`, and a unique `claim_id`.
6. **Modular Evidence Retrieval, Relevance Filtering & Thresholding (Module 3 — Milestone 3):**  
   - **Retrieval Method Selected:** `modules/evidence_retrieval.py` defines a pluggable `BaseEvidenceRetriever` abstraction. Its primary semantic implementation, `SentenceTransformerRetriever`, computes L2-normalized cosine similarity using Sentence Transformers (`all-MiniLM-L6-v2` by default, with `local_files_only=True` to prevent unexpected network calls). When `sentence-transformers` or local cached weights are not installed, `create_retriever("auto")` falls back deterministically to `TfidfCosineRetriever` (stopword-filtered unigram + bigram TF-IDF cosine similarity via `numpy`).
   - **Two-Stage Relevance Filtering & Configurable Threshold:** Because cosine similarity alone can surface topically adjacent passages that miss key claim entities (e.g., matching `"The Moon revolves around the Earth..."` for `"The Earth revolves around the Sun."`), `assess_claim_relevance` applies explicit relevance gates before accepting any candidate:
     1. *Focal Entity-Anchor Coverage (`min_anchor_coverage`, default `0.75`):* Extracts capitalized domain/entity anchors from the claim and requires sufficient presence in the candidate passage.
     2. *Content-Term Coverage (`min_content_coverage`, default `0.35`):* Requires normalized non-stopword stem overlap across the claim.
     3. *Configurable Minimum Relevance Threshold (`min_similarity`, default `0.35`):* Combines base retriever similarity (`0.55` weight for TF-IDF fallback, `0.70` weight for dense embeddings) with weighted anchor/content coverage (`0.45` / `0.30` weight) into the reported `similarity_score`. Passages below `min_similarity` are rejected, and `min_similarity` is configurable both programmatically and via the Streamlit sidebar slider.
   - **Per-Claim-ID Independence & No Verdict Fabrication:** `retrieve_evidence_for_claims` evaluates every extracted `Claim ID` independently against the curated local JSON dataset under `data/sample_evidence/`. Each `EvidenceRecord` keeps **Claim** (`claim_id`), **Evidence** (`evidence_id`, `evidence_text`, `evidence_version`, `evidence_hash`), **Source** (`source_name`, `source_reference`), and **Retrieval Timestamp** (`retrieval_timestamp_utc`) strictly separated. When no passage passes relevance filtering and `min_similarity`, Module 3 returns an explicit `"No Evidence Found"` outcome without fabricating URLs, citations, or `Supported`/`Contradicted` verdicts.
   - **Cryptographic Hashing & Version Preservation:** Every loaded evidence passage receives a deterministic SHA-256 `evidence_hash` over its UTF-8 `evidence_text` alongside the parent file's `document_hash` and explicit `evidence_version` metadata. Standard cryptographic hashing, TF-IDF vectorization, and dense embedding similarity are established techniques applied here solely as building blocks for traceable lineage.
7. **Pretrained NLI-Based Claim Verification & Conflict Handling (Module 4 — Milestone 4):**
   - **Pretrained Model Selection & Caching:** `modules/hallucination_detection.py` uses a configurable Hugging Face sequence-classification NLI backend (`HuggingFaceNLIBackend`, defaulting to `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`) compatible with Python 3.11 and dynamic `id2label` resolution (`Entailment`, `Contradiction`, `Neutral`). Loaded tokenizers and models are cached at process scope under a thread lock (`_MODEL_CACHE`) to prevent repeated downloads or reloads across claims and Streamlit reruns.
   - **No Keyword Fallback or Truth Claims:** If `transformers`, `torch`, or `sentencepiece` are absent or model weights cannot be loaded, `HuggingFaceNLIBackend` raises `NLIModelUnavailableError`, and `app.py` displays an explicit unavailable error while leaving claims `Unverified`. Module 4 never substitutes lexical similarity or keyword matching for NLI, and NLI softmax scores are documented strictly as premise-hypothesis compatibility relative to retrieved passages rather than factual truth guarantees.
   - **Conflict Detection & Syndicated Duplicate Exclusion:** Each `(evidence_text, claim_text)` pair is scored independently and mapped (`Entailment -> Supported`, `Contradiction -> Contradicted`, `Neutral -> Unverified`). Before counting independent support or contradiction, `detect_syndicated_or_duplicate_sources` flags identical `evidence_hash`, normalized text equality, and high 4-gram Jaccard overlap (`>= 0.75`) so mirrored/syndicated articles across different URLs are preserved in the audit table without inflating confirmation counts. When independent passages produce both decisive `Entailment` and decisive `Contradiction` (`>= min_label_score`, default `0.50`), the overall claim status is set to `Conflicting` with explicit `conflicting_evidence_ids` rather than breaking the tie by retrieval similarity score.
8. **Hybrid & Iterative Open-Domain Retrieval (`modules/web_search.py`, `modules/evidence_retrieval.py`, `modules/source_analysis.py`, `modules/provenance.py`):**
   - **Local-First Hybrid Fallback:** Local curated evidence (`data/sample_evidence/`) is evaluated first (`retrieval_origin="Local"`). Only when local evidence is absent or insufficient does the engine trigger external web search (`retrieval_origin="External Web"`), preserving full backward compatibility with local-only tests.
   - **Iterative Query Reformulation & Full-Page Extraction:** `generate_search_queries` produces up to `max_search_iterations` (default `3`) queries per claim. `fetch_and_extract_page` retrieves target webpages, parses clean body passages via stdlib `html.parser` (preferring full webpage text over search snippets), handles HTTP `429` rate limits and unavailable pages cleanly, and stops once sufficient independent evidence is collected or the iteration limit is reached.
   - **Primary-Subject Alignment for Contradiction Retrieval:** `assess_claim_relevance` aligns the claim's primary subject entity with passage titles/opening subjects so relevant reference pages for false claims (e.g., a page about `Chennai` for `"Chennai is located in Australia"`) are retrieved for NLI contradiction detection, while topic-only overlap on unrelated entities remains rejected.
   - **Append-Only SQLite Provenance:** `database/database.py` and `modules/provenance.py` store claims, evidence snapshots (URL, source name, SHA-256 hash, version, `Local` vs. `External Web` origin), and append-only historical verification events across runs.

---

## 5. Experimental Observations

- *Milestone 1–4 Baseline:* Preprocessing (`modules/preprocessing.py`), atomic claim extraction (`modules/claim_extraction.py`), local evidence retrieval (`modules/evidence_retrieval.py`), and NLI-based claim verification (`modules/hallucination_detection.py`) are implemented and verified with unit tests in `tests/test_preprocessing.py`, `tests/test_claim_extraction.py`, `tests/test_evidence_retrieval.py`, and `tests/test_hallucination_detection.py` (using deterministic mocked NLI outputs for offline CI repeatability).
- *Known Limitations of Milestone 4 NLI Verification:*
  1. **Runtime Package & Weight Dependency:** Live pretrained NLI inference requires installing `transformers`, `torch`, `sentencepiece`, and `safetensors` and caching/downloading the Hugging Face model weights; environments without these packages report `NLIModelUnavailableError` cleanly and leave claims `Unverified`.
  2. **Premise-Hypothesis Locality (Not World Truth):** Pretrained MNLI/FEVER/ANLI models evaluate logical compatibility between a *retrieved passage* and a *claim*, not whether the source passage itself is authoritative or current.
  3. **Token Length & Single-Passage Context:** Standard transformer NLI models truncate inputs (e.g., `max_length=512`), and each passage is evaluated independently without cross-document multi-hop synthesis.
  4. **Outdated or Adversarial Sources:** Conflicting or outdated retrieved sources yield `Conflicting` or misinformed `Supported` labels relative to those passages until source reliability weighting (Module 5), SQLite lineage persistence (Module 6), and hash-drift revalidation (Module 7) are integrated.
- *Known Limitations of Milestone 3 Evidence Retrieval:*
  1. **Small Curated Local Corpus:** Retrieval currently queries a compact curated JSON corpus in `data/sample_evidence/`. Claims outside those domains accurately return `"No Evidence Found"` until external search connectors or larger local collections are added.
  2. **Lexical Fallback Generalization Gap:** When `sentence-transformers` and cached embedding weights are absent from the environment, `TfidfCosineRetriever` relies on surface token/bigram overlap and cannot match pure paraphrases or synonyms that share no lexical stems.
  3. **No Relevance Reranking or NLI Verification Yet:** Cosine similarity scores only measure lexical or embedding proximity, not factual entailment or contradiction; claims therefore remain `Unverified` until Module 4 (NLI) is implemented.
  4. **Static Passage Granularity:** Passages are scored as pre-chunked curated entries without dynamic sliding-window passage chunking over long documents.
- *Potential Future Improvements for Module 3:*
  1. Enable cached local `sentence-transformers` bi-encoder weights and add hybrid sparse (BM25/TF-IDF) + dense reciprocal-rank fusion with optional cross-encoder reranking.
  2. Add pluggable external retrieval adapters (e.g., Wikipedia/encyclopedic or academic APIs) that capture canonical URLs, HTTP retrieval timestamps, and content hashes without fabricating citations.
  3. Integrate Module 4 (NLI verification), Module 5 (source disagreement analysis), Module 6 (`database/database.py` SQLite persistence), and Module 7 (`modules/revalidation.py` hash-drift monitoring).
- *Known Limitations of Rule-Based Atomic Extraction:*
  1. **Unresolved Pronoun Coreference:** When two independent clauses are split (e.g., `"The Eiffel Tower opened in 1889, and it stands in Paris."`), the second clause retains `"it"` without anaphora resolution back to `"The Eiffel Tower"`, reducing standalone clarity for downstream evidence retrieval.
  2. **Shared-Subject Compound Predicates:** Sentences with a single subject and multiple verb phrases (e.g., `"Marie Curie discovered polonium and won two Nobel Prizes."`) are intentionally kept unsplit because safe subject-reattachment and semantic separability (versus coupled actions like `"mixed X and heated Y"`) cannot be guaranteed without syntactic dependency parsing.
  3. **Closed-Vocabulary / Heuristic Verb Detection:** Finite verb recognition relies on closed-class auxiliaries, a curated factual verb lexicon, and morphological `-ed`/suffix cues; uncommon irregular verbs or ambiguous noun/verb homographs outside those patterns may cause the extractor to preserve a compound sentence unsplit rather than risk over-splitting.
  4. **Implicit Opinions & Rhetorical Questions:** Heuristic opinion/question filtering may miss subtle implicit value judgments lacking explicit markers (`"I think"`, `"in my opinion"`) until syntactic or transformer-based classifiers are added.

---

## 6. Potential Technical Contributions (Subject to Prior-Art Review)

Pending formal prior-art analysis, the engineering contributions targeted by this project focus on the *integration* of:
1. Bidirectional claim-to-evidence-version lineage graphs linking AI response fragments to exact cryptographic snapshots of retrieved passages.
2. Selective, dependency-scoped re-verification triggered by evidence hash drift rather than periodic full re-evaluation.
3. Append-only chronological verification histories distinguishing prior valid assessments from updated assessments after source mutation.
