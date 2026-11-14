"""Local explanations for single predictions.

* Logistic regression / calibrated linear SVM: coefficient x TF-IDF value (exact for the linear score; for the calibrated
  SVM the coefficients of the calibrated sub-models are averaged, which approximates the sigmoid-calibrated score).
* Naive Bayes: difference of class log-likelihoods x TF-IDF value (the class log-odds contribution of each feature).
* Any other model (Random Forest): occlusion - drop one token at a time and measure the change in the predicted-class
  probability. Global feature importance is NOT used as a local explanation.
All outputs describe model behaviour, not causal effects of words.
"""
from __future__ import annotations

import numpy as np

from .preprocessing import clean_text


def _linear_coef(clf) -> np.ndarray | None:
    if hasattr(clf, "coef_"):
        return np.asarray(clf.coef_)
    cc = getattr(clf, "calibrated_classifiers_", None)
    if cc:
        coefs = []
        for c in cc:
            est = getattr(c, "estimator", None) or getattr(c, "base_estimator", None)
            if est is not None and hasattr(est, "coef_"):
                coefs.append(est.coef_)
        if coefs:
            return np.mean(coefs, axis=0)
    return None


def explain_local(pipe, text: str, top_k: int = 8) -> dict:
    tfidf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    classes = list(clf.classes_)
    vec = tfidf.transform([text])
    if vec.nnz == 0:
        return {"method": None, "supporting": [], "opposing": [], "notes": ["No known vocabulary."]}
    proba = clf.predict_proba(vec)[0]
    pred_i = int(proba.argmax())
    names = tfidf.get_feature_names_out()
    idx = vec.nonzero()[1]
    notes = ["Explanations describe how the model scores features; they are not evidence of causality."]
    scores = None
    method = scope = None
    if len(classes) == 2:
        sign = 1.0 if pred_i == 1 else -1.0   # score oriented towards the predicted class
        coef = _linear_coef(clf)
        if coef is not None and coef.shape[0] == 1:
            scores = {names[i]: float(vec[0, i] * coef[0, i]) * sign for i in idx}
            method = "linear coefficient x TF-IDF" + (" (averaged over calibration folds)" if not hasattr(clf, "coef_") else "")
            scope = "local (exact for the linear score)"
        elif hasattr(clf, "feature_log_prob_"):
            d = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
            scores = {names[i]: float(vec[0, i] * d[i]) * sign for i in idx}
            method = "Naive Bayes log-likelihood ratio x TF-IDF"
            scope = "local (log-odds contribution; ignores class prior)"
    if scores is None:
        base = proba[pred_i]
        scores = {}
        for i in idx:
            v = vec.copy().tolil()
            v[0, i] = 0
            scores[names[i]] = float(base - clf.predict_proba(v.tocsr())[0][pred_i])
        method = "occlusion (drop one feature, measure change in predicted-class probability)"
        scope = "local, model-agnostic"
        notes.append("Random Forest global feature importances are intentionally not shown as a local explanation.")
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    sup = [(w, s) for w, s in ranked if s > 1e-9][:top_k]
    opp = [(w, s) for w, s in reversed(ranked) if s < -1e-9][:top_k]
    return {"method": method, "scope": scope, "predicted_class": classes[pred_i], "probability": float(proba[pred_i]),
            "supporting": sup, "opposing": opp, "notes": notes,
            "cleaned_text": clean_text(text)}
