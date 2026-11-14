# Changelog
## 3.1.0 (2026-11-12)
- Aspect dictionary v2 with exclusion rules and keyword evidence (v1 kept for comparison); review-level aspect statistics.
- VADER extended with game-domain terms; the engine actually used is shown and stored.
- Explicit KPI denominators; Steam recommendations shown separately from classifier output.
- Steam: link input, pseudonymised ids, query summary, caching; live API check documented.
- New experiments module and scripts (corpus collection, E1/E2/E3, results report, one-command runner).
- New pages: Start (demo tour), Game comparison, Experiments, Annotation; demo model bundle; error guard.
- Deployment configuration for Streamlit Community Cloud; real-Streamlit AppTest checks. See docs/AUDIT_V3_1.md.
## 3.0.0
- Rewrote the single-file prototype as a package with SQLite persistence and an 8-page UI (original kept in `reference/`).
- Replaced training on templated synthetic text with a real-data import → split → benchmark pipeline; synthetic data now only a labelled dev fixture.
- Fixed: CSV re-processing/duplicate logging on rerun, regex-breaking keyword search, WordCloud crashes (WordCloud removed), misleading Neutral label,
  misleading CSAT metric, analysis-order "trend", mixed-product KPIs, deprecated Steam endpoint, one-page PDF, broad exception handlers.
- Added: calibrated SVM, abstention thresholds, full metrics + CIs, local explanations per model family, aspect profiles/analytics, Steam v1 client,
  evidence-gated risk assessment, real-time trends, anomaly flags (library), PDF/CSV/JSON export, CLI scripts, 138 tests, docs.
- Removed: plotly, wordcloud (dependencies), NLTK-style VADER hard dependency (now optional), session-state analysis log.
