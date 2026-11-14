# Media Sentiment Analytics (v3.1)

Research prototype for a master's thesis (KhNURE, F3 Computer Science): sentiment and aspect analysis of user reviews of
video games, with Steam as the main data source.

* **Classifiers:** TF-IDF + Logistic Regression / Multinomial NB / Random Forest / calibrated linear SVM, with an
  abstention threshold (`Uncertain`) and explicit `Unsupported` inputs.
* **Aspects:** transparent dictionary + rule method (10 game aspects, phrase and exclusion rules, keyword evidence) with
  VADER sentiment extended by game-domain terms. Evaluated on a public annotated benchmark (E2).
* **Data:** Steam reviews via the official `IUserReviewsService/GetAppReviews/v1` API (paste a store link), CSV/JSON import.
* **Research pages:** Experiments (E1-E3), Game comparison (game × aspect heat maps, Wilson CIs, chi-square tests),
  Annotation (small manual validation sample).
* **Exports:** PDF / CSV / JSON; every experiment table and figure as CSV / PNG.

What is implemented, partly implemented or future work is listed honestly in [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md).

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```
Python 3.10–3.12. Open http://localhost:8501. The interface is in Ukrainian; the home page offers a one-step Steam analysis and demo results.

## Reproduce the research results (one command)

Windows: double-click `run_all.bat`. Any OS:
```bash
python scripts/run_all.py            # install deps, run tests, collect Steam corpus, run E1-E3, write docs/RESULTS.md
python scripts/run_all.py --quick    # E1 with one seed instead of three
```
Individual steps: `scripts/collect_steam_corpus.py` → `scripts/run_experiments.py [--only e1 e2 e3]` → `scripts/make_report.py`.
Outputs: `results/` (tables, figures, `manifest.json` with versions/seeds/split checks), `demo_models/` (models evaluated in E1),
`docs/RESULTS.md` (Ukrainian results tables generated from `results/`).

## Deploy (Streamlit Community Cloud, free)

1. Push this folder to a GitHub repository (`results/` and `demo_models/` included; `data/` and `data_store/` are git-ignored).
2. On https://share.streamlit.io → **Create app** → choose the repo, branch `main`, main file `app.py`.
3. **Advanced settings:** Python **3.12** (Community Cloud ignores `runtime.txt`; the version can only be changed by redeploying);
   **Secrets:** paste the contents of `.streamlit/secrets.toml.example`.
4. Deploy. The app opens with the bundled results; visitors can also fetch live Steam reviews (cached for 1 hour).

Storage on Community Cloud is temporary: imported datasets and runs can disappear when the app restarts (the UI says so).
The research results shown on the public site come from the committed `results/` and `demo_models/`, so the demo does not
depend on Steam being reachable.

## Data, licences and privacy

* Steam reviews are collected with the official Web API (100,000 calls/day limit; the corpus needs ~110 calls). Author SteamIDs
  are never read; review ids are pseudonymised (salted SHA-1). **Raw review texts stay in `data/` and are not published.**
  Only aggregated statistics and trained models are committed.
* E2 uses [ilos-vigil/steam-review-aspect-dataset](https://huggingface.co/datasets/ilos-vigil/steam-review-aspect-dataset)
  (CC BY 4.0), downloaded at run time; short excerpts appear in the error analysis with attribution.

## Project layout

```
app.py                       Streamlit UI (9 pages, Ukrainian)
media_sentiment/             package: preprocessing, datasets, models, aspects, lexicon, steam, storage, analysis,
                             analytics, experiments, annotation, plots, report, explain, filtering, config
media_sentiment/ui/          UI layer: i18n (Ukrainian vocabulary), theme (colours/CSS), charts (Vega-Lite), components
scripts/                     collect_steam_corpus.py, run_experiments.py, make_report.py, run_all.py, train.py, prepare_imdb.py
config/corpus_games.json     games of the research corpus
results/  demo_models/       committed research outputs (no review texts)
docs/                        PROJECT_STATUS.md, THESIS_MATERIALS.md, RESULTS.md (generated), AUDIT_V3_1.md
tests/                       pytest suite (fake-Streamlit smoke tests + real-Streamlit AppTest checks)
```

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```
`tests/test_real_streamlit.py` runs every page in real Streamlit (`streamlit.testing.v1.AppTest`); it is skipped where
Streamlit is not installed.
