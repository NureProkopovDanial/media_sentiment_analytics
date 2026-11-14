"""Orchestration: run a model (+ optional aspect baseline) over a stored dataset and persist the results as an analysis run."""
from __future__ import annotations

from typing import Callable

import pandas as pd

from .aspects import DICTIONARY_VERSION, PROFILES, analyse_aspects
from .config import get_logger, get_settings
from .lexicon import get_scorer, scorer_status
from .models import Predictor
from .preprocessing import OK
from .storage import Store

log = get_logger("analysis")


def run_analysis(store: Store, dataset_id: str, predictor: Predictor, *, profile_name: str | None = "Video games",
                 profile: dict[str, list[str]] | None = None, force: bool = False,
                 progress: Callable[[float, str], None] | None = None, batch_size: int = 2000) -> tuple[str, bool]:
    """Returns (run_id, created). If an identical run (dataset, model, profile, threshold) exists and `force` is False,
    the existing run is returned and NO new rows are written (prevents duplicate analysis on Streamlit reruns)."""
    thr = float(predictor.threshold if predictor.threshold is not None else predictor.meta.get("abstain_threshold", 0.5))
    profile_label = profile_name if profile_name else "none"
    if not force:
        existing = store.find_run(dataset_id, predictor.version, profile_label, thr)
        if existing:
            return existing, False
    reviews = store.get_reviews(dataset_id)
    if reviews.empty:
        raise ValueError("Dataset has no reviews.")
    max_chars = get_settings().max_text_chars
    texts = [str(t)[:max_chars] for t in reviews["text"]]
    parts = []
    for i in range(0, len(texts), batch_size):
        parts.append(predictor.predict(texts[i:i + batch_size]))
        if progress:
            progress(min(1.0, (i + batch_size) / len(texts)) * 0.8, "Classifying reviews")
    preds = pd.concat(parts, ignore_index=True)
    preds.insert(0, "review_id", reviews["review_id"].to_numpy())

    aspect_rows: list[tuple] = []
    scorer_name = "n/a"
    if profile_name and (profile or profile_name in PROFILES):
        prof = profile or PROFILES[profile_name]
        scorer = get_scorer()
        scorer_name = scorer.name
        for n, (rid, txt, st) in enumerate(zip(reviews["review_id"], texts, reviews["status"])):
            if st != OK:
                continue
            for m in analyse_aspects(txt, prof, scorer).mentions:
                aspect_rows.append((str(rid), m.aspect, m.label, float(m.compound), m.snippet, m.matched))
            if progress and n % 500 == 0:
                progress(0.8 + 0.2 * n / len(texts), "Aspect analysis")
    params = {"aspect_dictionary": DICTIONARY_VERSION if profile_name else None,
              "scorer": scorer_status() if profile_name else None,
              "custom_profile": profile if profile else None}
    run_id = store.save_run(dataset_id=dataset_id, model_meta=predictor.meta, threshold=thr, aspect_profile=profile_label,
                            scorer=scorer_name, predictions=preds, aspect_rows=aspect_rows, params=params)
    if progress:
        progress(1.0, "Done")
    log.info("run %s saved: %d reviews, %d aspect mentions", run_id, len(preds), len(aspect_rows))
    return run_id, True
