# Architecture
```
app.py                    Streamlit UI (12 pages, sidebar navigation); no business logic beyond wiring
media_sentiment/
  config.py               env-driven settings, logger (never logs review text)
  preprocessing.py        clean_text, assess_text (validity status), duplicate key, language heuristic
  datasets.py             read_table (encodings/limits), column mapping, label normalisation, prepare_dataset, fingerprint, make_splits, leakage check
  devfixture.py           synthetic corpus - development/testing only
  models.py               pipelines, metrics, calibration, abstention threshold, train_and_evaluate, registry (save/load/list), Predictor
  explain.py              local explanations (coefficients / NB log-ratio / occlusion)
  lexicon.py              VADER if installed, else built-in heuristic lexicon scorer
  aspects.py              keyword aspect baseline, profiles, enable/merge
  steam.py                GetAppReviews client (pagination, retries, rate limits), parser
  storage.py              SQLite store + migrations
  analysis.py             run_analysis: predictions + aspects -> persisted run (idempotent)
  analytics.py            KPIs, trends, aspect stats, anomaly flags, risk assessment
  filtering.py            literal/regex search, pagination, run filters
  report.py               PDF / JSON / CSV export
  experiments.py          corpus preparation, E1 (random vs leave-one-game-out), E2 (aspect benchmark), E3 (game comparison)
  annotation.py           manual validation sample + agreement metrics
  plots.py                matplotlib figures shared by scripts and UI
scripts/collect_steam_corpus.py  scripts/run_experiments.py  scripts/make_report.py  scripts/run_all.py (one command)
scripts/train.py          reproducible CLI benchmark;  scripts/prepare_imdb.py  offline IMDb folder -> CSV
results/, demo_models/    committed research outputs (aggregates + models, no review text); read by the UI
tests/                    pytest suite (+ fake Streamlit stub for page smoke tests)
```
## Data flow
file/Steam → `prepare_dataset` (validate, dedupe, normalise) → `Store.add_dataset` (idempotent via content fingerprint; Steam re-fetch appends with
`INSERT OR IGNORE` on review id) → `run_analysis` (Predictor.predict + aspects) → `analysis_runs/predictions/aspect_predictions` →
analytics/report read **one run** at a time. Source reviews are never modified by analysis; deleting a run keeps the dataset.
## Model lifecycle
`make_splits` (stratified, seeded; exact-dup guard; near-dup count reported) → fit on train → threshold on validation → single test evaluation →
save `model.joblib` + `meta.json` (params, seed, dataset fingerprint/split report, metrics, sklearn/app versions) → `load_model` (id whitelist, version warning).
## Storage (SQLite, `PRAGMA user_version` migrations)
`datasets`, `reviews` (PK dataset_id+review_id) · `analysis_runs`, `predictions`, `aspect_predictions` (+`matched` keyword, v2) (cascade on delete) · `experiments` · `annotations` (v2).
No secrets are stored.
