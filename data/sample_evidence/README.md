# Sample Evidence Directory

This directory stores the small, curated local reference dataset used by
Module 3 (`modules/evidence_retrieval.py`) in Milestone 3 and planned for
version/hash monitoring in Module 7 (`modules/revalidation.py`).

## Dataset Schema (`*.json`)

Each JSON file represents a curated local reference document with:
- `source_name`: Human-readable name of the reference source.
- `source_reference`: Local document path or canonical reference string (no fabricated URLs).
- `evidence_version`: Explicit semantic version string for the curated document (e.g., `"1.0.0"`).
- `last_updated`: ISO date string (`YYYY-MM-DD`).
- `passages`: List of passage objects, each containing:
  - `evidence_id`: Unique passage identifier (e.g., `"EVD-ASTRO-001"`).
  - `evidence_text`: Verbatim reference passage text.
  - Optional overrides: `evidence_version`, `source_name`, `source_reference`.
