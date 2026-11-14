# Audit of `app1.py` (prototype v2)
| # | Finding | Severity | Resolution |
|---|---|---|---|
| 1 | Models trained on ~100 hand-written + 300 templated reviews; comment claims "~90% accuracy" | Critical | Removed as research data; real-data pipeline; fixture flagged `synthetic_fixture` everywhere |
| 2 | Batch tab logged every row to `analysis_log` on **every Streamlit rerun** (filters re-triggered inference + logging) | Critical | Explicit buttons; persisted idempotent datasets/runs; tested |
| 3 | Low-confidence binary predictions labelled "Neutral" | High | `Uncertain` vs `Neutral` vs `Unsupported` separated; binary models never emit Neutral |
| 4 | `str.contains(keyword)` defaulted to regex: `(`, `[`, `*` crash or mis-match | High | Literal default; validated optional regex |
| 5 | `preprocess_text` strips every non-`a-z` char (drops Unicode, emoji, negation cues, digits) | High | Unicode-aware cleaning, negation marking |
| 6 | Empty/symbol-only/unknown-vocab text could receive a prediction (batch path had no guard) | High | Status codes; no prediction when unsupported |
| 7 | Dashboard mixed products/models/sources into one KPI; "CSAT" was just % positive | High | KPIs per run; "Positive share"; CIs |
| 8 | "Trend" plotted analysis order, not review time | High | Real timestamps; disabled when absent |
| 9 | Steam: retired `/appreviews` endpoint, single page, no pagination/rate-limit/auth handling, `except Exception` | High | `GetAppReviews/v1` client (mock-tested), retries, bounded fetch |
| 10 | Fixed 15%/30% risk thresholds drive "PR/emergency" advice | High | Evidence-gated, CI-based, configurable, aspect-linked, caveated |
| 11 | Vectorizer + models retrained on every process start; no persistence | Medium | Saved model registry with metadata |
| 12 | Metrics: single split, single-class precision/recall, no CIs/calibration; fitted tf-idf separately from pipeline | Medium | Full metric set, pipelines, CIs, ECE |
| 13 | RF "explanation" used global importances as local | Medium | Occlusion; global importances not shown |
| 14 | ABSA used substring matching (`"ui"`-style false hits), no contrast/negation handling, aspects merged ("Gameplay/Story") | Medium | Word-boundary matching, clause splitting, finer profiles; still heuristic and labelled so |
| 15 | WordCloud: crash on empty/stop-word-only text, figures never closed | Medium | Removed (little analytical value vs aspect tables) |
| 16 | PDF: one page, Latin-only font, no metadata | Medium | Multi-page, DejaVu, metadata/limitations |
| 17 | Unused imports/constants; "enterprise-grade" claims | Low | Removed; wording corrected |
**Retained:** single-review evaluator, Steam retrieval, CSV batch, model comparison, PDF, VADER-style aspect scoring (now optional), sidebar model selection.
