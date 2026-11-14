"""Small manual validation sample (single annotator) and its evaluation.

Purpose: (RQ5) how well does Steam's `voted_up` agree with the sentiment actually expressed in the text, and how well
do the classifier and the aspect baseline agree with a human on a small sample. These are INDEPENDENT labels only in
the sense that the annotator does not see the system output while labelling; with one annotator, inter-annotator
agreement cannot be measured and the results are indicative (stated as a limitation).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .analytics import review_level_aspects, wilson

OVERALL = ["Positive", "Negative", "Mixed", "Neutral", "Unclear"]
ASPECT_SENTIMENTS = ["Positive", "Negative", "Mixed / neutral"]
LIMITATION = ("Single annotator: no inter-annotator agreement can be computed; labels reflect one person's reading. "
              "The sample is small, so intervals are wide. System output was hidden during annotation.")
LIMITATION_UK = ("Обмеження: один анотатор (міжанотаторську згоду обчислити неможливо), невелика вибірка — широкі довірчі інтервали.")


def draw_sample(reviews: pd.DataFrame, n: int = 120, seed: int = 42) -> list[str]:
    """Reproducible sample of processable reviews, balanced across the supplied label (e.g. Steam recommendation)
    when possible, so that both recommended and not-recommended reviews are examined."""
    d = reviews[reviews["status"] == "ok"] if "status" in reviews else reviews
    rng = np.random.default_rng(seed)
    labels = [x for x in d["label"].dropna().unique()] if "label" in d else []
    if len(labels) >= 2:
        per = n // len(labels)
        ids = []
        for lab in sorted(labels):
            pool = d[d["label"] == lab]["review_id"].astype(str).to_numpy()
            ids += list(rng.choice(pool, min(per, len(pool)), replace=False))
        rest = d[~d["review_id"].astype(str).isin(ids)]["review_id"].astype(str).to_numpy()
        if len(ids) < n and len(rest):
            ids += list(rng.choice(rest, min(n - len(ids), len(rest)), replace=False))
    else:
        pool = d["review_id"].astype(str).to_numpy()
        ids = list(rng.choice(pool, min(n, len(pool)), replace=False))
    rng.shuffle(ids)
    return [str(i) for i in ids]


def _binary_agreement(a: pd.Series, b: pd.Series) -> dict | None:
    m = a.isin(["Positive", "Negative"]) & b.isin(["Positive", "Negative"])
    if m.sum() == 0:
        return None
    x, y = a[m], b[m]
    k = int((x == y).sum())
    lo, hi = wilson(k, int(m.sum()))
    kappa = cohen_kappa_score(x, y) if x.nunique() > 1 or y.nunique() > 1 else float("nan")
    return {"n": int(m.sum()), "agreement": k / int(m.sum()), "ci95": (lo, hi), "cohen_kappa": float(kappa),
            "confusion": pd.crosstab(x.rename("system/label"), y.rename("manual")).to_dict()}


def evaluate(ann: pd.DataFrame, reviews: pd.DataFrame, run_frame: pd.DataFrame | None = None,
             run_aspects: pd.DataFrame | None = None, aspect_names: list[str] | None = None) -> dict:
    """ann: rows of Store.get_annotations (one annotator). reviews: dataset reviews (label = supplied label)."""
    if ann.empty:
        return {"n": 0}
    a = ann.drop_duplicates("review_id", keep="last").set_index("review_id")
    rv = reviews.assign(review_id=reviews["review_id"].astype(str)).set_index("review_id").reindex(a.index)
    out: dict = {"n": len(a), "overall_distribution": a["overall"].value_counts().to_dict(), "limitation": LIMITATION}
    out["manual_by_supplied_label"] = pd.crosstab(rv["label"].fillna("none"), a["overall"]).to_dict()
    out["supplied_vs_manual"] = _binary_agreement(rv["label"], a["overall"])
    if run_frame is not None and len(run_frame):
        pf = run_frame.assign(review_id=run_frame["review_id"].astype(str)).set_index("review_id").reindex(a.index)
        out["model_vs_manual"] = _binary_agreement(pf["predicted"], a["overall"])
        out["model_coverage_on_sample"] = float(pf["predicted"].isin(["Positive", "Negative"]).mean())
    if run_aspects is not None and aspect_names:
        sys_rl = review_level_aspects(run_aspects[run_aspects["review_id"].astype(str).isin(a.index)])
        sys_set = {(str(r), asp): lab for r, asp, lab in zip(sys_rl["review_id"], sys_rl["aspect"], sys_rl["label"])}
        man_set = {(rid, asp): lab for rid, d in a["aspects"].items() for asp, lab in (d or {}).items()}
        rows = []
        for asp in aspect_names:
            s = {k for k in sys_set if k[1] == asp}
            m = {k for k in man_set if k[1] == asp}
            tp = len(s & m)
            p = tp / len(s) if s else float("nan")
            r = tp / len(m) if m else float("nan")
            f = 2 * p * r / (p + r) if s and m and (p + r) else float("nan")
            both = [k for k in s & m if man_set[k] in ("Positive", "Negative")]
            acc = float(np.mean([sys_set[k] == man_set[k] for k in both])) if both else float("nan")
            rows.append({"aspect": asp, "manual_mentions": len(m), "system_mentions": len(s), "tp": tp, "precision": p,
                         "recall": r, "f1": f, "sentiment_pairs": len(both), "sentiment_accuracy": acc})
        out["aspects"] = pd.DataFrame(rows)
    return out
