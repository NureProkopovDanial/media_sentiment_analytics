# Research methodology
> v3.1: the full, current methodology (in Ukrainian) is in `docs/THESIS_MATERIALS.md`; generated results in `docs/RESULTS.md`.

**Data.** Real labelled corpora only for reported results. Steam recommend flags are proxy labels (noisy: sarcasm, mixed reviews, playtime effects).
Record provenance, licence and acquisition date (`--source-note`); dataset versions are identified by an order-independent SHA-256 fingerprint of text+label.
**Preparation.** Missing/empty text dropped; exact duplicates (normalised key) dropped; symbol-only and too-short rows kept but excluded from training/evaluation;
heuristic language guess reported; labels normalised to Positive/Negative/Neutral, unknown values treated as unlabeled and counted.
**Splitting.** Stratified train/val/test (default 70/15/15), seed recorded. For the multi-game Steam corpus (E1) also leave-one-game-out,
so that generalisation to games unseen in training is measured; group overlap is checked and recorded. Exact duplicates between train and val/test are removed; near-duplicate leakage
(word 1-2-gram TF-IDF cosine ≥ 0.9) is counted and reported. Shared-author/source leakage is not detectable without such metadata - a stated limitation.
**Models.** TF-IDF fitted inside each Pipeline on train only. Hyper-parameters are fixed defaults in code (`models.build_pipeline`); no tuning is performed by the UI,
so no test leakage can come from tuning. Tune on the validation split if you extend this.
**Metrics.** accuracy, balanced accuracy, macro/weighted F1, per-class P/R/F1, confusion matrix, ROC-AUC, average precision, Brier, ECE (10 bins), bootstrap 95% CI
(500 resamples) for accuracy and macro-F1, stratified k-fold macro-F1 on train only, wall-clock train/inference time, pickle size.
**Confidence & abstention.** Probabilities are reported as confidence only when ECE ≤ 0.10. The abstention threshold is the lowest grid value (0.55-0.95) that
improves covered accuracy by >0.5 pt while keeping ≥80% validation coverage (else 0.5). Abstained items are `Uncertain` - never `Neutral`.
**Aspects.** Dictionary + rule baseline (v2) with VADER (+ game-domain terms) for segment sentiment. Aspect DETECTION is evaluated
in E2 on ilos-vigil/steam-review-aspect-dataset (presence labels only); aspect SENTIMENT only on the small manual sample (Annotation page).
**Decision support.** Heuristic thresholds on the Wilson lower bound of the negative share; sample-size gate; recommendations tied to reliable aspects.
It is a sentiment indicator, not a business-risk model.
**Reproducibility.** Seeds, params, dataset fingerprint and library versions are in each `meta.json`; `scripts/train.py` re-creates results from the same file.
**Implemented vs experimental vs future.** Implemented+tested: pipeline above. Experimental: `analytics.detect_anomalies` (not in UI). Future: transformer
classifiers (CPU-friendly distilled models, lazy-loaded), contextual ABSA, multilingual validation, hyper-parameter search on validation, SHAP/LIME if justified.
