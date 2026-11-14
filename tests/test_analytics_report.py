import json
import numpy as np
import pandas as pd
import pytest
from media_sentiment import analytics as A
from media_sentiment.report import build_pdf, export_csv, export_json


def frame(preds, labels=None, start="2024-01-01", step_hours=24):
    n = len(preds)
    return pd.DataFrame({"review_id": [str(i) for i in range(n)], "text": ["t"] * n,
                         "original_label": labels or [None] * n, "predicted": preds,
                         "confidence": [0.9 if p in ("Positive", "Negative") else np.nan for p in preds],
                         "published_at": pd.date_range(start, periods=n, freq=f"{step_hours}h", tz="UTC")})


def test_kpis_separate_uncertain_unsupported():
    df = frame(["Positive"] * 6 + ["Negative"] * 2 + ["Uncertain"] * 1 + ["Unsupported"] * 1)
    k = A.compute_kpis(df, ["Negative", "Positive"], ece=0.05)
    assert k["n_reviews"] == 10 and k["n_classified"] == 8
    assert k["positive_share"] == 0.75 and k["negative_share"] == 0.25
    assert k["uncertain_share"] == 0.1 and k["unsupported_share"] == 0.1
    assert k["has_neutral_class"] is False and "neutral_share" not in k and k["confidence_interpretable"] is True


def test_confidence_not_interpretable_when_ece_high_or_unknown():
    df = frame(["Positive"] * 3)
    assert A.compute_kpis(df, ["Negative", "Positive"], ece=0.3)["confidence_interpretable"] is False
    assert A.compute_kpis(df, ["Negative", "Positive"])["confidence_interpretable"] is False


def test_label_agreement_excludes_uncertain():
    df = frame(["Positive", "Negative", "Positive", "Uncertain"], ["Positive", "Positive", "Positive", "Positive"])
    la = A.compute_kpis(df, ["Negative", "Positive"])["label_agreement"]
    assert la["n"] == 3 and abs(la["accuracy"] - 2 / 3) < 1e-9 and abs(la["coverage_of_labeled"] - 0.75) < 1e-9


def test_wilson_interval():
    lo, hi = A.wilson(50, 100)
    assert 0.40 < lo < 0.41 and 0.59 < hi < 0.60 and np.isnan(A.wilson(0, 0)[0])


def test_trends_use_timestamps_and_disable_without():
    df = frame(["Positive", "Negative"] * 30)
    t = A.trends(df, "W")
    assert t is not None and t["n"].sum() == 60 and t["period"].is_monotonic_increasing
    assert A.trends(df.assign(published_at=pd.NaT), "W") is None
    assert A.trends(frame(["Positive"] * 3, step_hours=1), "D") is None      # a single period -> no timeline


def test_aspect_stats_reliability_and_missing():
    asp = pd.DataFrame({"review_id": [str(i) for i in range(40)] + ["a", "b"], "aspect": ["Graphics"] * 40 + ["Audio"] * 2,
                        "label": ["Negative"] * 30 + ["Positive"] * 10 + ["Negative", "Negative"], "compound": -0.5, "snippet": "s"})
    st = A.aspect_stats(asp, n_reviews=100)
    g = st.set_index("aspect")
    assert g.loc["Graphics", "reliable"] and not g.loc["Audio", "reliable"]
    assert g.loc["Graphics", "coverage"] == 0.4 and g.loc["Graphics", "negative_share"] == 0.75
    assert list(A.top_aspects(st, "criticized")["aspect"]) == ["Graphics"]       # unreliable Audio not ranked


def test_assessment_insufficient_evidence():
    k = A.compute_kpis(frame(["Negative"] * 10), ["Negative", "Positive"])
    a = A.assess(k, A.aspect_stats(pd.DataFrame(columns=["review_id", "aspect", "label", "compound", "snippet"]), 10))
    assert a.level == "insufficient_evidence" and "emergency" not in " ".join(a.recommendations).lower()


def test_assessment_uses_lower_bound_and_aspects():
    df = frame(["Negative"] * 80 + ["Positive"] * 120)           # 40% negative, Wilson lower bound ~33% > 30%
    k = A.compute_kpis(df, ["Negative", "Positive"])
    asp = pd.DataFrame({"review_id": [str(i) for i in range(60)], "aspect": "Bugs & Stability", "label": "Negative", "compound": -0.6, "snippet": "crashes"})
    a = A.assess(k, A.aspect_stats(asp, 200))
    assert a.level == "elevated"
    # 35% negative has lower bound ~29% -> only 'watch': the CI, not the point estimate, drives the level
    k35 = A.compute_kpis(frame(["Negative"] * 70 + ["Positive"] * 130), ["Negative", "Positive"])
    assert A.assess(k35, A.aspect_stats(asp.head(0), 200)).level == "watch"
    assert any("crash" in r.lower() or "bug" in r.lower() for r in a.recommendations)
    assert any("not a measure of business risk" in w for w in a.warnings)


def test_assessment_thresholds_configurable():
    df = frame(["Negative"] * 70 + ["Positive"] * 130)
    k = A.compute_kpis(df, ["Negative", "Positive"])
    a = A.assess(k, A.aspect_stats(pd.DataFrame(columns=["review_id", "aspect", "label", "compound", "snippet"]), 200),
                 A.RiskConfig(elevated_negative=0.6, watch_negative=0.5))
    assert a.level == "no_elevated_indicator"


def test_anomaly_requires_history_and_flags_spike():
    short = frame(["Positive"] * 5)
    assert A.detect_anomalies(short)["enabled"] is False
    rng = np.random.default_rng(0)
    days = pd.date_range("2024-01-01", periods=30, tz="UTC")
    rows = []
    for i, d in enumerate(days):
        n = 80 if i == 20 else int(rng.integers(8, 12))
        neg = 0.9 if i == 20 else 0.15
        rows += [(d + pd.Timedelta(hours=h % 24), "Negative" if rng.random() < neg else "Positive") for h in range(n)]
    df = pd.DataFrame(rows, columns=["published_at", "predicted"]).assign(review_id=lambda x: x.index.astype(str))
    res = A.detect_anomalies(df)
    assert res["enabled"] and any(v["date"] == "2024-01-21" for v in res["volume_spikes"])
    assert any(s["date"] == "2024-01-21" for s in res["sentiment_anomalies"])
    assert all("requires further investigation" in x["label"] for x in res["volume_spikes"] + res["sentiment_anomalies"])


def test_anomaly_disabled_without_timestamps():
    assert A.detect_anomalies(frame(["Positive"] * 20).assign(published_at=pd.NaT))["enabled"] is False


def _pdf_inputs():
    df = frame(["Positive"] * 120 + ["Negative"] * 60 + ["Uncertain"] * 10)
    k = A.compute_kpis(df, ["Negative", "Positive"])
    asp = pd.DataFrame({"review_id": [str(i) for i in range(60)], "aspect": "Bugs & Stability", "label": "Negative", "compound": -0.6, "snippet": "constant crashes"})
    st = A.aspect_stats(asp, 190)
    meta = {"model_id": "m1", "name": "Logistic Regression (TF-IDF)", "classes": ["Negative", "Positive"], "dataset": {"kind": "real", "name": "X", "fingerprint": "ab"},
            "metrics": {"accuracy": 0.9, "accuracy_ci95": [0.88, 0.92], "macro_f1": 0.89, "n_eval": 500}}
    ds = {"dataset_id": "ds_1", "name": "Ünicode Спробa", "source": "csv", "product_name": "Game", "product_id": "1", "media_category": "Video games"}
    run = {"run_id": "run_1", "threshold": 0.6, "aspect_profile": "Video games", "scorer": "builtin"}
    return df, k, st, meta, ds, run


def test_pdf_generation_multi_section_unicode():
    df, k, st, meta, ds, run = _pdf_inputs()
    pdf = build_pdf(title="Отчёт / Report", dataset=ds, run=run, model_meta=meta, filters={"model": "m1"}, kpis=k,
                    classes=["Negative", "Positive"], stats=st, assessment=A.assess(k, st),
                    excerpts={"Bugs & Stability": ["constant crashes"]}, trend_df=A.trends(df, "W"))
    assert pdf[:5] == b"%PDF-" and len(pdf) > 10_000
    import re
    assert len(re.findall(rb"/Type\s*/Page[^s]", pdf)) >= 2


def test_pdf_with_no_aspects_and_tiny_dataset():
    df, k, st, meta, ds, run = _pdf_inputs()
    k2 = A.compute_kpis(df.head(3), ["Negative", "Positive"])
    pdf = build_pdf(title="t", dataset=ds, run=run, model_meta=meta, filters={}, kpis=k2, classes=["Negative", "Positive"],
                    stats=st.head(0), assessment=A.assess(k2, st.head(0)))
    assert pdf[:5] == b"%PDF-"


def test_json_and_csv_export_metadata():
    df, k, st, meta, ds, run = _pdf_inputs()
    j = json.loads(export_json(dataset=ds, run=run, model_meta=meta, kpis=k, stats=st, assessment=A.assess(k, st), filters={}))
    assert j["model"]["model_id"] == "m1" and j["dataset"]["dataset_id"] == "ds_1" and j["kpis"]["n_reviews"] == 190
    c = export_csv(df.assign(probs_json="{}"), run, meta).decode("utf-8-sig")
    assert c.splitlines()[0].startswith("run_id,model_name,model_version") and "probs_json" not in c.splitlines()[0]


def test_shares_have_explicit_denominators_and_sum_to_one():
    df = frame(["Positive"] * 6 + ["Negative"] * 2 + ["Uncertain"] * 1 + ["Unsupported"] * 1)
    k = A.compute_kpis(df, ["Negative", "Positive"])
    assert k["positive_share"] == 0.75 and k["positive_share_of_all"] == 0.6
    total = k["positive_share_of_all"] + k["negative_share_of_all"] + k["uncertain_share"] + k["unsupported_share"]
    assert abs(total - 1.0) < 1e-12
    assert k["denominators"]["<class>_share"] == "n_classified"


def test_aspect_stats_count_reviews_not_segments():
    asp = pd.DataFrame({"review_id": ["1", "1", "1", "2"], "aspect": "Bugs & Stability",
                        "label": ["Negative", "Negative", "Positive", "Positive"], "compound": [-0.6, -0.6, 0.3, 0.5],
                        "snippet": "s"})
    st = A.aspect_stats(asp, 10, min_mentions=1).set_index("aspect")
    assert st.loc["Bugs & Stability", "mentions"] == 2 and st.loc["Bugs & Stability", "segment_mentions"] == 4
    assert st.loc["Bugs & Stability", "negative_share"] == 0.5 and st.loc["Bugs & Stability", "mixed_share"] == 0.5
    assert st.loc["Bugs & Stability", "coverage"] == 0.2


def test_supplied_labels_reported_separately_from_predictions():
    df = frame(["Negative"] * 4, labels=["Positive"] * 3 + ["Negative"])
    k = A.compute_kpis(df, ["Negative", "Positive"])
    assert k["supplied_labels"]["positive_share"] == 0.75 and k["negative_share"] == 1.0


def test_game_comparison_tables_mask_unreliable():
    asp = pd.DataFrame({"review_id": [str(i) for i in range(40)], "aspect": "Graphics & Visuals", "label": "Negative",
                        "compound": -0.5, "snippet": "s"})
    a = A.game_summary(frame(["Negative"] * 50), asp, ["Negative", "Positive"], name="A")
    b = A.game_summary(frame(["Positive"] * 50), asp.head(5), ["Negative", "Positive"], name="B")
    over, neg, men = A.comparison_tables([a, b])
    assert list(over["game"]) == ["A", "B"] and neg.loc["A", "Graphics & Visuals"] == 1.0
    assert pd.isna(neg.loc["B", "Graphics & Visuals"]) and men.loc["B", "Graphics & Visuals"] == 5
