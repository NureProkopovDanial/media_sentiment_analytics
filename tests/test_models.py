import numpy as np
import pandas as pd
import pytest
from media_sentiment import models as M
from media_sentiment.explain import explain_local
from media_sentiment.preprocessing import EMPTY, NO_LETTERS, UNKNOWN_VOCAB, TOO_SHORT


def test_all_kinds_train_and_report_full_metrics(trained):
    required = {"accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "confusion_matrix", "classification_report",
                "roc_auc", "avg_precision", "brier", "ece", "accuracy_ci95", "train_seconds", "inference_ms_per_1000", "model_size_bytes"}
    for kind, meta in trained.items():
        assert required <= set(meta["metrics"]), kind
        assert 0.0 <= meta["metrics"]["ece"] <= 1.0
        lo, hi = meta["metrics"]["accuracy_ci95"]
        assert lo <= meta["metrics"]["accuracy"] <= hi + 1e-9


def test_training_is_reproducible(splits):
    tr, va, te, _ = splits
    a = M.train_and_evaluate("logreg", tr, va, te, dataset_info={}, cv_folds=0, save=False)
    b = M.train_and_evaluate("logreg", tr, va, te, dataset_info={}, cv_folds=0, save=False)
    assert a["metrics"]["accuracy"] == b["metrics"]["accuracy"] and a["metrics"]["confusion_matrix"] == b["metrics"]["confusion_matrix"]


def test_vectorizer_fit_on_train_only(splits):
    tr, va, te, _ = splits
    pipe = M.build_pipeline("logreg").fit(tr["text"].tolist(), tr["label"].to_numpy())
    vocab = set(pipe.named_steps["tfidf"].vocabulary_)
    assert vocab  # fitted
    # a word only present in test must not be in the vocabulary
    assert "zzzunseen" not in vocab


def test_metrics_values_known_case():
    y = ["Positive", "Positive", "Negative", "Negative"]
    p = ["Positive", "Negative", "Negative", "Negative"]
    proba = np.array([[0.2, 0.8], [0.6, 0.4], [0.9, 0.1], [0.7, 0.3]])
    m = M.compute_metrics(y, p, proba, ["Negative", "Positive"])
    assert m["accuracy"] == 0.75 and m["recall_pos"] == 0.5 and m["precision_pos"] == 1.0
    assert m["confusion_matrix"] == [[2, 0], [1, 1]] and m["balanced_accuracy"] == 0.75


def test_ece_perfect_and_bad():
    assert M.expected_calibration_error(np.array([1, 0]), np.array([1.0, 0.0])) == 0.0
    assert M.expected_calibration_error(np.array([0, 0]), np.array([1.0, 1.0])) == 1.0


def test_persistence_roundtrip_and_registry(predictor):
    ids = [m["model_id"] for m in M.list_models()]
    assert predictor.version in ids
    out = predictor.predict(["The graphics were amazing and polished"])
    assert out.loc[0, "label"] in ("Positive", "Uncertain")


def test_load_rejects_path_traversal_and_missing():
    with pytest.raises(M.ModelLoadError):
        M.load_model("../../etc/passwd")
    with pytest.raises(M.ModelLoadError):
        M.load_model("does-not-exist")


def test_predict_unsupported_inputs_never_get_a_sentiment(predictor):
    out = predictor.predict(["", "   ", "!!!", "12345", "a", "qwxz vbnm flurp"])
    assert out["label"].tolist() == [M.UNSUPPORTED] * 6
    assert out["status"].tolist() == [EMPTY, EMPTY, NO_LETTERS, NO_LETTERS, TOO_SHORT, UNKNOWN_VOCAB]
    assert out["confidence"].isna().all()


def test_binary_model_never_emits_neutral(predictor):
    texts = ["amazing superb brilliant", "terrible awful broken", "the game exists", "graphics story controls"]
    labels = set(predictor.predict(texts)["label"])
    assert "Neutral" not in labels and labels <= {"Positive", "Negative", M.UNCERTAIN}
    assert predictor.meta["has_neutral_class"] is False


def test_uncertain_when_below_threshold(predictor):
    predictor.threshold = 0.999
    out = predictor.predict(["good and bad graphics"])
    assert out.loc[0, "label"] == M.UNCERTAIN and out.loc[0, "confidence"] < 0.999
    predictor.threshold = 0.5
    assert predictor.predict(["good and bad graphics"]).loc[0, "label"] in ("Positive", "Negative")


def test_batch_matches_single(predictor):
    texts = ["amazing polished graphics", "awful buggy broken mess", "", "solid gameplay"]
    batch = predictor.predict(texts)
    for i, t in enumerate(texts):
        single = predictor.predict([t])
        assert single.loc[0, "label"] == batch.loc[i, "label"]


def test_negation_changes_prediction(predictor):
    a = predictor.predict(["The graphics were amazing"]).loc[0, "p_positive"]
    b = predictor.predict(["The graphics were not amazing"]).loc[0, "p_positive"]
    assert b < a


@pytest.mark.parametrize("kind", ["logreg", "nb", "rf", "svm_cal"])
def test_explanations_for_every_model(splits, kind):
    tr, _, _, _ = splits
    pipe = M.build_pipeline(kind).fit(tr["text"].tolist(), tr["label"].to_numpy())
    e = explain_local(pipe, "The graphics were amazing but the servers are terrible")
    assert e["method"] and (e["supporting"] or e["opposing"])
    if kind == "rf":
        assert "occlusion" in e["method"]
    assert any("причинно" in n for n in e["notes"])


def test_logreg_explanation_signs(splits):
    tr, _, _, _ = splits
    pipe = M.build_pipeline("logreg").fit(tr["text"].tolist(), tr["label"].to_numpy())
    e = explain_local(pipe, "amazing graphics")
    assert e["predicted_class"] == "Positive" and "amazing" in dict(e["supporting"])


def test_abstention_threshold_choice():
    proba = np.array([[0.9, 0.1]] * 50 + [[0.55, 0.45]] * 50)
    y = ["Negative"] * 50 + ["Negative"] * 25 + ["Positive"] * 25
    t = M.choose_abstention_threshold(proba, y, ["Negative", "Positive"], min_coverage=0.4)
    assert 0.5 < t <= 0.9
