# Provenance-Aware Dynamic AI Verification System

An independent, modular **open-domain** verification layer for AI-generated content. It ingests multi-paragraph AI responses, decomposes them into atomic factual claims, retrieves evidence using a **hybrid local + iterative external web search** pipeline, scores evidence quality and source independence, classifies claim-evidence pairs via a **pretrained Hugging Face NLI** model, and records append-only lineage in **SQLite**.

> **Current Stage:** Open-Domain Verification System (Modules 1–6 Active: Preprocessing, Atomic Claim Extraction, Hybrid & Iterative Evidence Retrieval, Pretrained NLI Verification, Evidence Quality & Source Independence, and SQLite Provenance Persistence).
> NLI outputs measure premise-hypothesis model probabilities relative to retrieved passages and **do not** guarantee real-world factual truth. When reliable evidence is unavailable, claims remain `Unverified`.

---

## Project Folder Structure

```text
AI_Verification_Project/
│
├── app.py                        # Streamlit verification dashboard (Open-domain UI)
├── requirements.txt              # Python dependencies
├── README.md                     # Architecture, module guide, and run instructions
├── RESEARCH_NOTES.md             # Engineering, model selection & research documentation
│
├── modules/
│   ├── __init__.py
│   ├── preprocessing.py          # Module 1: Input validation, cleaning, paragraph/sentence split
│   ├── claim_extraction.py       # Module 2: Atomic clause-level claim extraction & filtering
│   ├── web_search.py             # Modular search providers (Tavily/Serper/Brave/Wikipedia) & HTML extraction
│   ├── evidence_retrieval.py     # Module 3: Hybrid (Local + Iterative External Web) evidence retrieval
│   ├── hallucination_detection.py# Module 4: Pretrained Hugging Face NLI verification
│   ├── source_analysis.py        # Module 5: Credibility, freshness, quality ranking & syndication checks
│   ├── provenance.py             # Module 6: Claim-level SQLite provenance & historical log
│   └── revalidation.py           # Module 7 (Scaffold): Dynamic evidence-change monitoring
│
├── database/
│   ├── __init__.py
│   └── database.py               # SQLite schema & append-only provenance persistence
│
├── data/
│   ├── sample_evidence/          # Curated local evidence corpus (JSON + schema README)
│   └── provenance.db             # SQLite provenance database (created at runtime)
│
├── reports/                      # Exported audit/verification reports
│
└── tests/
    ├── __init__.py
    ├── test_preprocessing.py         # Unit tests for Module 1
    ├── test_claim_extraction.py      # Unit tests for Module 2
    ├── test_evidence_retrieval.py    # Unit tests for Module 3
    ├── test_hallucination_detection.py # Deterministic unit tests for Module 4
    └── test_open_domain_pipeline.py  # Open-domain hybrid, web, quality & SQLite tests
```

---

## External Web Search Configuration (Environment Variables)

`modules/web_search.py` exposes `BaseWebSearchProvider` so providers can be swapped without modifying verification logic. API keys are read **only** from environment variables:

- `TAVILY_API_KEY`: Enables `TavilySearchProvider` (`https://api.tavily.com/search`).
- `SERPER_API_KEY`: Enables `SerperSearchProvider` (`https://google.serper.dev/search`).
- `BRAVE_API_KEY`: Enables `BraveSearchProvider` (`https://api.search.brave.com/res/v1/web/search`).
- `WEB_SEARCH_PROVIDER`: Optional override (`auto`, `wikipedia`, `tavily`, `serper`, `brave`).
- **Default Fallback (`auto` with no API keys set):** Uses `WikimediaSearchProvider` (Wikipedia/MediaWiki API, no key required).

---

## Pretrained NLI Verification (Module 4)

- **Default Pretrained Model:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (configurable in code and the Streamlit sidebar).
- **Inference & Aggregation:**
  - `Entailment` -> `Supported`
  - `Contradiction` -> `Contradicted`
  - `Neutral` (or below `min_label_score`, or no reliable evidence) -> `Unverified`
  - Independent passages producing both decisive `Entailment` and decisive `Contradiction` -> `Conflicting`
- Syndicated or copied passages across different URLs are detected via SHA-256 hashes and 4-gram Jaccard similarity (`modules/source_analysis.py`) and excluded from independent confirmation counts.

---

## Setup & Running Instructions (Windows PowerShell)

```powershell
cd C:\Users\Varsha\.gemini\antigravity\scratch\AI_Verification_Project
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m py_compile app.py modules\*.py database\*.py
python -m pytest -v
streamlit run app.py
```
