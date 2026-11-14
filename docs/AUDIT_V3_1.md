# Audit of v3.0 and changes in v3.1

Audit date 2026-11-12. Method: full read of the source, the 138-test suite (all passing on receipt), the author's SQLite
database and model registry, plus live checks of the Steam API and the E2 benchmark from a normal browser.

## State found
| Area | Finding |
|---|---|
| Data | The only stored dataset was `online_review.csv` (1,320 consumer-electronics reviews), not games. The only model was trained on the synthetic fixture (accuracy 1.0 – meaningless). |
| Steam | Client targeted `GetAppReviews/v1` but was tested only against mocks. Live check: v1 works without a key; the legacy `/appreviews` URL redirects to the store page. Raw `recommendationid` stored; no link input; no caching. |
| Aspects | Dictionary false positives: `mod*` → modern/model, `online` → online purchase, `look*` → "looking forward", `worth`/`value` → generic praise, `cost*` → costume, `score`, `patch*`, `error*` → "trial and error", `ending*` → "never-ending", `performance` → "voice performance", singular `control`, `sound*` → "sounds like". 1,320 non-game reviews produced 525 "Price" and 311 "Controls & UI" mentions. |
| Aspect statistics | Counted text segments, so a review that mentioned an aspect three times weighed three times. |
| VADER | Engine name was stored, but VADER has no entries for many game terms (crash/laggy/unplayable…). |
| Denominators | Positive/Negative shares used classified reviews as the denominator while labels said "Positive share"; a thesis formula used all reviews. |
| Evaluation | Only a random stratified split; no evaluation on unseen games. |
| UI | No page-level error guard; DB open failure unhandled; no game comparison, experiment, annotation or demo pages. |
| Deployment | No secrets template, no pin for the scikit-learn version needed to unpickle models, no real-Streamlit check. |

## Changes (v3.1)
| # | Change | Verified by |
|---|---|---|
| 1 | Aspect dictionary v2: phrases, regex patterns, exclusion rules (`!pattern`), keyword evidence per mention; v1 kept for E2 | 34 new tests (false/true positives), E2 |
| 2 | Review-level aspect statistics (`mentions` = reviews, `segment_mentions` kept), mixed-opinion share | tests |
| 3 | VADER + game-domain terms (added only where VADER has no entry); honest engine name in UI and run params | tests (VADER test runs where installed) |
| 4 | KPIs: `<class>_share` (of classified) and `<class>_share_of_all`, denominators documented, Steam recommendations reported separately | tests (shares sum to 1) |
| 5 | Steam: store/community links, pseudonymised ids, extra fields (no steamid), query summary, 1-hour cache, deployment-dependent limit | tests + live check |
| 6 | Experiments module: corpus preparation with per-step exclusion counts, E1 (random vs leave-one-game-out, majority baseline, integrity checks), E2, E3 (Wilson CIs, chi-square + Holm) | tests on synthetic data (code paths only) |
| 7 | Scripts: corpus collection (resumable), experiments, Ukrainian results report, one-command orchestrator | tests with mocked Steam / benchmark |
| 8 | UI: Start tour, Game comparison, Experiments (incl. in-app re-run), Annotation; demo model bundle; page error guard; DB error handling | fake-Streamlit smoke tests + real-Streamlit AppTest |
| 9 | Storage migration v2: `aspect_predictions.matched`, `annotations` table | migration applied to the author's real DB copy |
| 10 | Deployment: pinned scikit-learn, Cloud secrets template, `showErrorDetails=false`, `.gitignore` for data and secrets | config review |

The 138 original tests are kept unchanged except: page list extended in the smoke test, fake Streamlit extended
(spinner, image, keyed widgets), and isolation of the new demo/results directories in `conftest.py`.
